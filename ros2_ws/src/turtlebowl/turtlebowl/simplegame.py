"""Simple bat shot (ROS-free): look once, fix a 2-D map, then execute it on odometry alone.

  1 LOCATE     turn in steps, stopping to look. Sightings taken while standing still go into one
               odometry frame, so ball and pins may be seen in different directions. Ready when the
               ball has `fix_frames` steady sightings and >= min_pins pins were each seen 3+ times.
     SEEK      (part of 1) ball located but the pins are too far to measure one by one: drive toward
               the coarse RED BLOCK (perception's red_blocks, a looser threshold) until `seek_stop`
               from it, around the ball, face it, and look again. The ball stays on the map
  2 FIX        freeze the map: ball, pins, target (the pin nearest the ball), robot. Plan the
               stance (shot.py): the ball ends up rho_nominal from the robot centre, i.e. it meets
               the bat near its tip, and the throw goes through the target. From here on the
               camera is ignored.
  3 GO         drive around ball and pins to the start of the straight run-in
  4 ALIGN      face along the run-in, drive straight in: the bat arrives broadside, behind the ball
  5 BACKSWING  rotate back (clockwise) until the bat is `backswing_deg` behind the ball
  6 SWING      spin counter-clockwise through the ball and `follow_deg` past it
    WATCH      wait for the ball and pins to settle
    SCORE      face the rack, look, count the pins still standing; strike / spare / open frame
  7 DONE       wait for /bowl/next (fallen pins cleared, ball put back), then the next ball

Ball 2 is the SPARE: it needs just 1 steady pin, and instead of "the pin nearest the ball" it aims
along the line that runs the ball through the most standing pins (spare_shot), e.g. both pins of a
pair. In view start, ball 2 first looks without moving and turns to search if the ball is not in view.

Spare only (spare_only=True, bat.launch.py spare:=true): every ball is a spare. Set up 1-3 pins
(or any leftover pins), put the ball down: it needs 1 steady pin and uses spare_shot. After the
score it waits for /bowl/next for the next spare.

Start modes (start_mode):
  search  as above: turn, seek, fix.
  view    the robot was put down with the ball and the whole rack in view: it looks without
          moving (step 1 is "LOOK"), fixes the map, and the first ball uses the ten-pin rack fit
          (rack.py) so the front pin is the rack's real corner even if hidden pins exist.

  explore as search, but when a full turn shows the ball and no pins at all, drive to vantage
          points beside the ball (left, then right: from there the robot looks past the ball, where
          the pins usually are, without driving into pins it has not seen) and scan (EXPLORE). After the long drive, the ball is looked at once more from the start
          of the run-in (RECHECK) and the stance re-planned for the same aim point if it moved.

Every step prints a clear line ("[3/6 GO] ...") and the fixed map is printed as text. With
save_dir set, every fixed map is saved there as map_<time>.png / .txt / .json (the JSON gets the
pose at the swing added when the swing ends).
Reuses BatGame for odometry, detections, turning helpers and the launch-table model.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .batgame import BatGame, BatParams
from .game import PinMap, _closest_on_segment, wrap
from .rack import fit_rack
from .shot import Shot, address_heading, plan_shot, stance_clear, stance_for, unit

STEPS = {"LOCATE": 1, "SEEK": 1, "EXPLORE": 1, "FIX": 2, "GO": 3, "ALIGN": 4, "BACKSWING": 5, "SWING": 6, "WATCH": 6, "SCORE": 6,
         "DONE": 7, "FAILED": 0}


def spare_shot(B, pins, sm, cl, ball_r, pin_r, obstacles=None, start=None):
    """Spare aim: the straight line from the ball that runs it through the most standing pins
    (a hit = pin centre within ball_r + pin_r of the line), preferring fuller hits, whose stance
    keeps the bat clear of every pin. Returns (Shot, pins_hit) or (None, 0)."""
    B = np.asarray(B, float)
    P = np.asarray(pins, float).reshape(-1, 2)
    if not len(P):
        return None, 0
    reach = ball_r + pin_r - 0.003
    dirs = []
    for i, q in enumerate(P):
        d = q - B
        a, L = math.atan2(d[1], d[0]), float(np.linalg.norm(d))
        dirs += [a, a + 0.5 * reach / L, a - 0.5 * reach / L]
        for q2 in P[i + 1:]:
            m = (q + q2) / 2 - B
            dirs.append(math.atan2(m[1], m[0]))
    scored = []
    for a in dirs:
        u, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        al, la = (P - B) @ u, (P - B) @ n
        hit = (al > 0.05) & (np.abs(la) < reach)
        if hit.any():
            scored.append((int(hit.sum()), -float(np.abs(la[hit]).mean()), a, float(al[hit].min())))
    scored.sort(reverse=True)
    for k, _, a, d1 in scored:
        T = B + d1 * np.array([math.cos(a), math.sin(a)])
        C, tg = stance_for(B, T, sm)
        psi = address_heading(C, B, cl.x_ball)
        if stance_clear(C, psi, P, cl, obstacles, start):
            S = C - cl.run_in * unit(psi)
            return Shot(tangent=float(tg), theta=float(a), aim=(float(T[0]), float(T[1])), centre=(float(C[0]), float(C[1])),
                        heading=float(psi), stage=(float(S[0]), float(S[1])), expected=float(k), first_pin_dist=d1), k
    return None, 0


def render_map(origin, ball, pins, target, robot, stage=None, centre=None, heading=None, path=(),
               cell=0.05, width=27, height=None):
    """Text map in the frame of `origin` = (x, y, yaw) (up = where the robot faced when the map
    was fixed). Two characters per cell so it looks square in a terminal."""
    ox, oy, oyaw = origin
    c, s = math.cos(oyaw), math.sin(oyaw)

    def to_map(q):          # odom -> (forward, left) in the origin frame
        dx, dy = q[0] - ox, q[1] - oy
        return c * dx + s * dy, -s * dx + c * dy

    pts = [to_map(q) for q in [ball, robot[:2], *pins] + ([stage] if stage else []) + ([centre] if centre else [])]
    f_lo = min(p[0] for p in pts) - 0.12
    f_hi = max(p[0] for p in pts) + 0.12
    l_lo = min(p[1] for p in pts) - 0.12
    l_hi = max(p[1] for p in pts) + 0.12
    cols = max(width, int((l_hi - l_lo) / cell) + 1)
    rows = height or int((f_hi - f_lo) / cell) + 1
    l_mid = (l_hi + l_lo) / 2
    grid = [[" ."] * cols for _ in range(rows)]

    def put(q, ch, odom=True):
        f, l = to_map(q) if odom else q
        r = rows - 1 - int(round((f - f_lo) / cell))
        k = int(round((l_mid - l) / cell)) + cols // 2     # left is left on screen
        if 0 <= r < rows and 0 <= k < cols:
            grid[r][k] = ch

    for a, b in zip(path[:-1], path[1:]):                 # planned path
        n = int(math.dist(a, b) / cell) + 1
        for i in range(n + 1):
            put((a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n), " *")
    for q in pins:
        put(q, " p")
    put(target, " T")
    if stage:
        put(stage, " S")
    if centre:
        put(centre, " C")
    put(ball, " B")
    arrows = {0: " ^", 1: " <", 2: " v", 3: " >"}           # robot heading in the map frame
    put(robot[:2], arrows[int(round(wrap(robot[2] - oyaw) / (math.pi / 2))) % 4])
    lines = ["".join(row) for row in grid]
    legend = ("  ^<v> robot (and its heading)   B ball   p pin   T target pin   S start of run-in\n"
              "  C where the robot centre stops for the swing   * path   . = %.0f cm   up = robot's heading at FIX" % (cell * 100))
    return "\n".join("  |" + ln + "|" for ln in lines) + "\n" + legend


class SimpleBat(BatGame):
    def __init__(self, p: BatParams, log=print, fix_frames: int = 5, fix_dwell: float = 2.0, save_dir: str = "",
                 start_mode: str = "search", view_timeout: float = 8.0, pin_sightings: int = 3,
                 spare_only: bool = False):
        super().__init__(p, log)
        self.spare_only = bool(spare_only)
        self.pin_sightings = max(1, int(pin_sightings))    # a pin is "steady" once seen this many times
        self.frame_no, self.standing, self.downs = 1, 10, []   # pins standing before this ball; pins down per ball
        self.score_obs = []
        self.spare_note = ""
        self.start_mode = start_mode if start_mode in ("search", "view", "explore") else "search"
        self.vantages_done, self.max_vantages, self.vantage_r = 0, 2, 0.65
        self.recheck_obs, self.rechecked = [], False
        self.view_timeout = view_timeout
        self.rack_note = ""
        self.save_dir = os.path.expanduser(save_dir) if save_dir else ""
        self.map_file = None
        self.ball_obs, self.pin_obs = [], []      # still sightings in odom: (stamp, xy)
        self.block_obs = []                         # still coarse red blocks in odom: (stamp, xy, area)
        self.keep_obs = False                       # LOCATE after SEEK keeps what was seen
        self.seeks, self.max_seeks, self.seek_stop = 0, 3, 0.7   # stop 0.7 m from the block's middle (~0.6 m from
                                                                   # the nearest pin: outside the bat's 35 cm sweep)
        self.block = None
        self.state = "LOCATE"
        self.fix_frames = fix_frames
        self.fix_dwell = fix_dwell
        self.map = None              # the fixed observation
        self.seen_ball = self.seen_pins = False
        self.t_said = -1e9
        self.dwell_from = None
        if self.spare_only:
            self.ball_count = 1          # start on the spare ball

    # ------------------------------------------------------------------ inputs
    def on_detections(self, stamp, det):
        if self.state == "ALIGN" and self.sub == 2 and stamp > self.recheck_from + self.p.settle:
            b = det.get("ball")
            pose = self.pose_at(stamp)
            if b is not None and pose is not None:
                x, y, yaw = pose
                c, s = math.cos(yaw), math.sin(yaw)
                self.recheck_obs.append((x + c * b["x"] - s * b["y"], y + s * b["x"] + c * b["y"]))
            return
        if self.state == "SCORE" and self.dwell_from is not None and stamp > self.dwell_from + self.p.settle:
            pose = self.pose_at(stamp)
            if pose is not None:
                x, y, yaw = pose
                c, s = math.cos(yaw), math.sin(yaw)
                for q in det.get("pins", []):
                    if q["range"] < 2.5:
                        self.score_obs.append((stamp, (x + c * q["x"] - s * q["y"], y + s * q["x"] + c * q["y"])))
            return
        if self.map is not None or self.state != "LOCATE":
            return                   # the map is fixed: the camera is not used any more
        if stamp < self.t_next_req + 0.2:
            return
        pose = self.pose_at(stamp)
        if pose is None:
            return
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        to_odom = lambda q: (x + c * q["x"] - s * q["y"], y + s * q["x"] + c * q["y"])
        b = det.get("ball")
        pins = [to_odom(q) for q in det.get("pins", []) if q["range"] < 2.5]
        if b is not None and not self.seen_ball:
            self.seen_ball = True
            self.say(f"[1/6 LOCATE] ball seen, {b['range']:.2f} m away")
        if pins and not self.seen_pins:
            self.seen_pins = True
            self.say(f"[1/6 LOCATE] pins seen: {len(pins)} in view")
        # only sightings taken while standing still (in a dwell, after settling) count for the fix;
        # they are all in the odometry frame, so the ball and the pins may come from different views
        if self.dwell_from is not None and stamp > self.dwell_from + self.p.settle:
            if b is not None:
                self.ball_obs.append((stamp, to_odom(b)))
            for q in pins:
                self.pin_obs.append((stamp, q))
            for bk in det.get("red_blocks", []):
                if bk["range"] < 4.0:
                    self.block_obs.append((stamp, to_odom(bk), bk["area"]))

    def _steady_pins(self):
        pm = PinMap(merge=0.03)
        for st, q in self.pin_obs:
            pm.add(st, q)
        return pm.confirmed(min_n=self.pin_sightings)

    def _red_target(self, since):
        """The red block to drive to, from still sightings since `since`: blobs within 15 cm are one
        block; prefer blocks within 1.5 m of the ball (the rack is near it), then the biggest."""
        obs = [o for o in self.block_obs if o[0] >= since]
        if len(obs) < 2:
            return None
        groups = []
        for st, q, a in obs:
            for g in groups:
                if math.dist(g["c"], q) < 0.15:
                    g["pts"].append((q, a))
                    w = sum(aa for _, aa in g["pts"])
                    g["c"] = (sum(qq[0] * aa for qq, aa in g["pts"]) / w, sum(qq[1] * aa for qq, aa in g["pts"]) / w)
                    break
            else:
                groups.append(dict(c=q, pts=[(q, a)]))
        groups = [g for g in groups if len(g["pts"]) >= 2]
        if not groups:
            return None
        B = tuple(np.median(np.array([q for _, q in self.ball_obs]), 0))
        near = [g for g in groups if math.dist(g["c"], B) < 1.5] or groups
        return max(near, key=lambda g: sum(a for _, a in g["pts"]))["c"]

    def _need_pins(self):
        return 1 if self.ball_count > 0 else self.p.min_pins          # a spare may be a single pin

    def _ready(self):
        return len(self.ball_obs) >= self.fix_frames and len(self._steady_pins()) >= self._need_pins()

    # ------------------------------------------------------------------ helpers
    def say(self, msg):
        self.log(msg)

    def progress(self, t, msg, every=1.0):
        if t - self.t_said >= every:
            self.t_said = t
            self.log(msg)

    def _step(self, st, msg=None):
        if msg:
            self.say(msg)
        self._go(st)

    def _fix(self, t):
        """Freeze the map from the collected frames. Returns a reason string on failure."""
        p = self.p
        B = tuple(float(v) for v in np.median(np.array([q for _, q in self.ball_obs]), 0))
        pins = [tuple(float(v) for v in q) for q in self._steady_pins()]
        if len(pins) < self._need_pins():
            return f"only {len(pins)} pins seen steadily"
        self.rack_note = ""
        if self.start_mode == "view" and self.ball_count == 0 and len(pins) >= 3:
            x0, y0, _ = self._pose()
            fit = fit_rack(pins, p.rack_spacing, toward=(x0, y0))
            if fit is not None and fit.n_inliers >= 3 and fit.n_inliers >= 0.7 * len(pins):
                self.rack_note = (f"  rack     ten-pin triangle ({p.rack_spacing*1000:.0f} mm spacing) fitted to {fit.n_inliers} of "
                                  f"{len(pins)} seen pins (fit error {fit.rms:.2f} of the measurement tolerance): hidden pins filled in")
                pins = [tuple(float(v) for v in q) for q in fit.spots]
            else:
                self.rack_note = f"  rack     triangle fit not trusted ({len(pins)} pins): using the pins as seen"
        obst = self.scan_pts if self.t - self.t_scan < 3.0 else None
        x, y, yaw = self._pose()
        spare = self.ball_count > 0
        if spare and self.spare_only:
            self.standing = len(pins)    # the pins set up for this spare
        if spare:
            shot, k = spare_shot(B, pins, self.sm, self.cl, p.ball_radius, p.pin_radius, obst, (x, y))
            if shot is not None:
                u = np.array([math.cos(shot.theta), math.sin(shot.theta)])
                target = min((q for q in pins if (np.asarray(q) - B) @ u > 0.05),
                             key=lambda q: abs((np.asarray(q) - B) @ np.array([-u[1], u[0]])))
                self.spare_note = (f"  SPARE    {len(pins)} pin(s) standing; the line through the most of them hits {k} "
                                   f"({'all' if k == len(pins) else 'not all: a split'})")
        else:
            shot = plan_shot(B, pins, self.sm, self.tm, self.cl, strategy="nearest", obstacles=obst, start=(x, y))
            target = min(pins, key=lambda q: math.dist(q, B)) if shot is not None else None
            self.spare_note = ""
        if shot is None:
            return "no stance keeps the bat clear of the pins and of what the LiDAR sees: move the ball further from the pins"
        self.B, self.shot = B, shot
        path = [(x, y)] + self._path_to((x, y), shot.stage, B, pins)
        self.map = dict(ball=B, pins=pins, target=target, origin=(x, y, yaw), robot=(x, y, yaw),
                        stage=shot.stage, centre=shot.centre, heading=shot.heading, path=path)
        self.waypoints = path[1:]
        rf = lambda q: (math.cos(yaw) * (q[0] - x) + math.sin(yaw) * (q[1] - y),
                        -math.sin(yaw) * (q[0] - x) + math.cos(yaw) * (q[1] - y))
        bf, tf = rf(B), rf(target)
        txt = [f"[2/6 FIX] frame {self.frame_no}, ball {self.ball_count + 1}{' (SPARE)' if spare else ''}: map fixed from "
               f"still sightings: ball {len(self.ball_obs)}x, pins {len(self.pin_obs)}x -> {len(pins)} pins on the map. "
               f"The camera is not used from here on.",
               f"  ball     {bf[0]:+.2f} m ahead, {bf[1]:+.2f} m left of the robot",
               f"  target   {tf[0]:+.2f} m ahead, {tf[1]:+.2f} m left (the pin nearest the ball); "
               f"ball -> target {math.dist(B, target):.2f} m",
               f"  plan     robot centre stops {p.rho_nominal*100:.1f} cm from the ball (ball meets the bat "
               f"{(p.bat_tip_r - p.rho_nominal)*100:.1f} cm from its tip), run-in {p.run_in:.2f} m, "
               f"path {sum(math.dist(a, b) for a, b in zip(path[:-1], path[1:])):.2f} m",
               self._angles_text(B, target, shot)] + ([self.rack_note] if self.rack_note else []) + \
              ([self.spare_note] if self.spare_note else []) + [
               render_map(self.map["origin"], B, pins, target, (x, y, yaw), shot.stage, shot.centre, shot.heading, path)]
        self.say("\n".join(txt))
        self._save_map(txt)
        return None

    # ------------------------------------------------------------------ saving
    def _save_map(self, txt, swing=None):
        if not self.save_dir or self.map is None:
            return
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            if self.map_file is None:
                self.map_file = os.path.join(self.save_dir, time.strftime("map_%Y%m%d_%H%M%S"))
            m = self.map
            ox, oy, oyaw = m["origin"]
            c, s = math.cos(oyaw), math.sin(oyaw)
            rel = lambda q: [round(c * (q[0] - ox) + s * (q[1] - oy), 4), round(-s * (q[0] - ox) + c * (q[1] - oy), 4)]
            data = dict(
                note="positions in the robot frame at FIX (x forward, y left, m, from the wheel-axle midpoint, "
                     "object centres); *_odom = the same in the odometry frame",
                ball=rel(m["ball"]), target=rel(m["target"]), pins=[rel(q) for q in m["pins"]],
                run_in_start=rel(m["stage"]), swing_centre=rel(m["centre"]),
                run_in_heading_deg=round(math.degrees(wrap(m["heading"] - oyaw)), 2), path=[rel(q) for q in m["path"]],
                ball_odom=list(m["ball"]), pins_odom=[list(q) for q in m["pins"]], robot_at_fix_odom=list(m["origin"]),
                params=dict(rho_nominal=self.p.rho_nominal, address_gap=self.p.address_gap, run_in=self.p.run_in,
                            hook_correction=self.p.hook_correction, strike_trim_deg=self.p.strike_trim_deg))
            if swing is not None:
                data["at_swing"] = dict(robot=rel(swing[:2]) + [round(math.degrees(wrap(swing[2] - oyaw)), 2)],
                                        ball_to_centre_cm=round(100 * math.dist(swing[:2], m["ball"]), 1))
            with open(self.map_file + ".json", "w") as f:
                json.dump(data, f, indent=1)
            if txt is not None:
                with open(self.map_file + ".txt", "w") as f:
                    f.write("\n".join(txt) + "\n")
                self._save_png(self.map_file + ".png")
                self.say(f"[2/6 FIX] map saved: {self.map_file}.png / .txt / .json")
        except Exception as e:          # saving must never stop the robot
            self.say(f"(could not save the map: {e})")

    def _save_png(self, path):
        import cv2
        m, p = self.map, self.p
        ox, oy, oyaw = m["origin"]
        c, s = math.cos(oyaw), math.sin(oyaw)
        rel = lambda q: (c * (q[0] - ox) + s * (q[1] - oy), -s * (q[0] - ox) + c * (q[1] - oy))
        pts = [rel(q) for q in [m["ball"], m["stage"], m["centre"], (ox, oy), *m["pins"]]]
        f_lo, f_hi = min(q[0] for q in pts) - 0.45, max(q[0] for q in pts) + 0.25
        l_lo, l_hi = min(q[1] for q in pts) - 0.45, max(q[1] for q in pts) + 0.45
        S = 700 / max(f_hi - f_lo, l_hi - l_lo)           # px per metre
        W, H = int((l_hi - l_lo) * S) + 1, int((f_hi - f_lo) * S) + 1
        img = np.full((H, W, 3), 255, np.uint8)
        px = lambda q: (int(round((l_hi - q[1]) * S)), int(round((f_hi - q[0]) * S)))
        for g in np.arange(math.floor(f_lo * 10) / 10, f_hi, 0.1):
            cv2.line(img, px((g, l_lo)), px((g, l_hi)), (235, 235, 235), 1)
        for g in np.arange(math.floor(l_lo * 10) / 10, l_hi, 0.1):
            cv2.line(img, px((f_lo, g)), px((f_hi, g)), (235, 235, 235), 1)
        route = [rel(q) for q in m["path"]]
        for a, b in zip(route[:-1], route[1:]):
            cv2.line(img, px(a), px(b), (150, 150, 150), 1, cv2.LINE_AA)
        Cc, St, B, T = rel(m["centre"]), rel(m["stage"]), rel(m["ball"]), rel(m["target"])
        cv2.line(img, px(St), px(Cc), (120, 120, 120), 2, cv2.LINE_AA)
        cv2.circle(img, px(Cc), int(p.bat_tip_r * S), (230, 200, 150), 1, cv2.LINE_AA)      # bat sweep
        h = m["heading"] - oyaw                                                                # bat at the end of the run-in
        u, r = np.array([math.cos(h), math.sin(h)]), np.array([math.sin(h), -math.cos(h)])
        a0, a1 = np.array(Cc) + u * p.bat_face_x + r * 0.094, np.array(Cc) + u * p.bat_face_x + r * p.bat_tip_r
        cv2.line(img, px(a0), px(a1), (200, 110, 40), 4, cv2.LINE_AA)
        far = np.array(B) + (np.array(T) - np.array(B)) * 1.15
        cv2.line(img, px(B), px(far), (0, 180, 255), 1, cv2.LINE_AA)                          # ball -> target
        for q in m["pins"]:
            cv2.circle(img, px(rel(q)), max(3, int(p.pin_radius * S)), (40, 40, 220), -1, cv2.LINE_AA)
        cv2.circle(img, px(T), max(7, int(p.pin_radius * S) + 5), (0, 200, 255), 2, cv2.LINE_AA)
        cv2.circle(img, px(B), max(4, int(p.ball_radius * S)), (220, 120, 30), -1, cv2.LINE_AA)
        cv2.circle(img, px((0, 0)), int(0.09 * S), (60, 60, 60), 2, cv2.LINE_AA)              # robot at FIX
        cv2.arrowedLine(img, px((0, 0)), px((0.15, 0)), (60, 60, 60), 2, cv2.LINE_AA, tipLength=0.3)
        for q, lab in ((St, "S run-in start"), (Cc, "C swing centre"), (B, "ball"), (T, "target"), ((0, 0), "robot at FIX")):
            cv2.putText(img, lab, (px(q)[0] + 8, px(q)[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
        for k, line in enumerate(("up = robot heading at FIX, grid 10 cm", "blue bar = bat at the end of the run-in",
                                  "orange = ball -> target, light circle = bat sweep")):
            cv2.putText(img, line, (8, H - 50 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
        cv2.imwrite(path, img)

    def _angles_text(self, B, target, shot):
        """The bat's angle to the ball -> target line at impact and at the end of the run-in."""
        bt = math.atan2(target[1] - B[1], target[0] - B[0])
        rho = math.dist(B, shot.centre)
        # at first touch the bat is short of the centre -> ball line by the first-touch angle
        imp = math.atan2(B[1] - shot.centre[1], B[0] - shot.centre[0]) - self.first_touch(rho, self.p)
        run = shot.heading - math.pi / 2                                         # bat sticks out to the right
        ang = lambda a: abs(math.degrees(wrap(a - bt)) % 180.0)
        return (f"  bat vs ball->target line: {ang(imp):.0f} deg when it first touches the ball (90 = perpendicular"
                f"{'' if self.p.hook_correction else ', straight-roll aim'}), "
                f"{ang(run):.0f} deg at the end of the run-in (angled back to sit {self.p.address_gap*100:.0f} cm behind the ball)")

    def _start_explore(self, t):
        """Next vantage point beside the ball (left, then right, as seen from where the robot
        started): it looks past the ball without going near pins it has not seen yet."""
        p = self.p
        x, y, yaw = self._pose()
        B = np.asarray(np.median(np.array([q for _, q in self.ball_obs]), 0))
        if self.vantages_done == 0:
            self.explore_from = np.array([x, y])
        away = B - self.explore_from
        base = math.atan2(away[1], away[0])
        a = base + (math.pi / 2, -math.pi / 2)[self.vantages_done % 2]
        goal = B + self.vantage_r * np.array([math.cos(a), math.sin(a)])
        self.vantages_done += 1
        self.waypoints = self._path_to((x, y), tuple(goal), tuple(B), [])
        side = ("left of the ball", "right of the ball")[(self.vantages_done - 1) % 2]
        self._step("EXPLORE", f"[1/6 EXPLORE] ball located, no pins anywhere in a full turn: driving to the {side} "
                              f"(vantage {self.vantages_done}/{self.max_vantages}, {self.vantage_r:.2f} m from the ball) to look for them")

    def _start_seek(self, t, blk):
        p = self.p
        x, y, yaw = self._pose()
        B = np.asarray(np.median(np.array([q for _, q in self.ball_obs]), 0))
        K, R0 = np.asarray(blk, float), np.array([x, y])
        d = K - R0
        # stop seek_stop from the block where (1) the bat cannot reach the ball and (2) the line of
        # sight to the block passes beside the ball (the ball can hide a short leave); nearest to the robot
        best = None
        for a in np.linspace(0, 2 * math.pi, 36, endpoint=False):
            g = K + self.seek_stop * np.array([math.cos(a), math.sin(a)])
            if np.linalg.norm(g - B) < p.avoid_ball + 0.05:
                continue
            if np.linalg.norm(_closest_on_segment(g, K, B) - B) < p.ball_radius + 0.06:
                continue
            c = np.linalg.norm(g - R0)
            if best is None or c < best[0]:
                best = (c, g)
        goal = best[1] if best is not None else K - d / np.linalg.norm(d) * self.seek_stop
        self.block, self.seeks = blk, self.seeks + 1
        self.waypoints = self._path_to((x, y), tuple(goal), tuple(B), [tuple(K)])
        rel = math.degrees(wrap(math.atan2(d[1], d[0]) - yaw))
        self._step("SEEK", f"[1/6 LOCATE] ball located ({len(self.ball_obs)} still sightings), pins not clear yet: a red block is "
                           f"{abs(rel):.0f} deg to the {'left' if rel > 0 else 'right'}, {np.linalg.norm(d):.2f} m away. "
                           f"Going closer (stop {self.seek_stop:.1f} m short, around the ball)")

    def _path_to(self, start, goal, ball, pins):
        """Shortest route from start to goal that keeps every leg out of the keep-out discs around
        the ball (avoid_ball: the bat sticks out 35 cm) and the rack (avoid_rack): the straight line,
        or via one or two detour points on circles around them. Uses the fixed map only."""
        p = self.p
        obstacles = [(np.asarray(ball, float), p.avoid_ball)]
        if pins:
            obstacles.append((np.mean(np.asarray(pins, float), 0), p.avoid_rack))
        A, G = np.asarray(start, float), np.asarray(goal, float)

        def clear(a, b, first):
            for o, r in obstacles:
                q = _closest_on_segment(a, b, o)
                need = min(r, np.linalg.norm(a - o) - 1e-3) if first else r     # may start inside: only move out
                if np.linalg.norm(q - o) < need - 1e-6:
                    return False
            return True

        if clear(A, G, True):
            return [tuple(float(v) for v in G)]
        cands = [o + (r + 0.08) * np.array([math.cos(a), math.sin(a)])
                 for o, r in obstacles for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
        cands = [c for c in cands if all(np.linalg.norm(c - o) >= r - 1e-6 for o, r in obstacles)]
        best = None
        for i, c1 in enumerate(cands):
            if not clear(A, c1, True):
                continue
            d1 = np.linalg.norm(c1 - A)
            if clear(c1, G, False):
                L = d1 + np.linalg.norm(G - c1)
                if best is None or L < best[0]:
                    best = (L, [c1])
            for c2 in cands:
                L = d1 + np.linalg.norm(c2 - c1) + np.linalg.norm(G - c2)
                if (best is None or L < best[0]) and clear(c1, c2, False) and clear(c2, G, False):
                    best = (L, [c1, c2])
        if best is None:
            self.say("(no clear route found: driving straight)")
            return [tuple(float(v) for v in G)]
        return [tuple(float(v) for v in q) for q in best[1] + [G]]

    # ------------------------------------------------------------------ main tick
    def tick(self, t):
        self.t = t
        p = self.p
        x, y, yaw = self._pose()
        st = self.state

        if st == "LOCATE" and self.start_mode == "view" and getattr(self, "start_mode_ball", "view") == "view":
            # placed with ball and rack in view: look without moving, then fix
            if self.scan_start_yaw is None:
                self.scan_start_yaw, self.scan_phase, self.scan_t, self.dwell_from = yaw, "dwell", t, t
                self.ball_obs, self.pin_obs, self.block_obs = [], [], []
                self.say("[1/6 LOOK] standing still: looking at the ball and the rack from the start pose")
            waited = t - self.scan_t
            if waited > self.fix_dwell and self._ready():
                why = self._fix(t)
                if why is None:
                    self._step("GO", f"[3/6 GO] driving to the start of the run-in ({len(self.waypoints)} leg(s))")
                    return 0.0, 0.0
                self.say(f"[2/6 FIX] not yet: {why}. Looking on")
                self.ball_obs, self.pin_obs = [], []
            if waited > self.view_timeout and self.ball_count > 0:
                self.say("[1/6 LOOK] the ball is not in view from here: searching (turning) for the spare")
                self.start_mode_ball = "search"
                self.scan_start_yaw = None
                self._go("LOCATE")
                return 0.0, 0.0
            if waited > self.view_timeout:
                self._step("FAILED", f"[FAILED] from the start pose in {self.view_timeout:.0f} s: ball seen "
                                     f"{len(self.ball_obs)}x (need {self.fix_frames}), {len(self._steady_pins())} steady pins "
                                     f"(need {p.min_pins}). Put the robot where the camera sees the ball and the whole rack "
                                     "(check the camera panel), then publish /bowl/next")
                return 0.0, 0.0
            self.progress(t, f"[1/6 LOOK] ball seen {len(self.ball_obs)}x, {len(self._steady_pins())} steady pins", 1.0)
            return 0.0, 0.0

        if st == "LOCATE":
            if self.scan_start_yaw is None:
                self.scan_start_yaw, self.scan_phase, self.scan_t = yaw, "dwell", t
                self.scan_turned, self.dwell_from = 0.0, t
                if not self.keep_obs:
                    self.ball_obs, self.pin_obs, self.block_obs, self.seeks = [], [], [], 0
                    self.say("[1/6 LOCATE] looking for the ball and the pins (turning 30 deg at a time)")
                self.keep_obs = False
            if self.scan_phase == "dwell":
                if t - self.scan_t <= self.fix_dwell:
                    return 0.0, 0.0              # standing still and looking: let every pin in view be seen
                if self._ready() and self.ball_count > 0 and self.seeks < self.max_seeks:
                    pc = np.mean(np.asarray(self._steady_pins(), float), 0)
                    if math.dist((x, y), pc) > 1.3:              # a spare is a narrow target: map it from close by
                        self.say(f"[1/6 LOCATE] spare pins are {math.dist((x, y), pc):.2f} m away: going closer to map them precisely")
                        self._start_seek(t, tuple(pc))
                        return 0.0, 0.0
                if self._ready():
                    why = self._fix(t)
                    if why is None:
                        self._step("GO", f"[3/6 GO] driving to the start of the run-in ({len(self.waypoints)} leg(s))")
                        return 0.0, 0.0
                    self.say(f"[2/6 FIX] not yet: {why}. Looking on")
                    self.ball_obs, self.pin_obs = [], []
                if len(self.ball_obs) >= self.fix_frames and len(self._steady_pins()) < p.min_pins \
                        and self.seeks < self.max_seeks:
                    blk = self._red_target(self.dwell_from or self.scan_t)
                    if blk is not None and math.dist((x, y), blk) > self.seek_stop + 0.1:
                        self._start_seek(t, blk)
                        return 0.0, 0.0
                if True:
                    if self.start_mode == "explore" and self.scan_turned >= 2 * math.pi - 0.2 \
                            and len(self.ball_obs) >= self.fix_frames and not self._steady_pins() \
                            and self._red_target(-1e18) is None:
                        if self.vantages_done < self.max_vantages:
                            self._start_explore(t)
                            return 0.0, 0.0
                    if self.scan_turned >= 2 * math.pi * 3:
                        self._step("FAILED", "[FAILED] three full turns without steady sightings of the ball and of "
                                             f"{self._need_pins()}+ pin(s). Move the robot closer to them, then publish /bowl/next")
                        return 0.0, 0.0
                    self.scan_phase, self.scan_ref, self.dwell_from = "turn", yaw, None
                    self.progress(t, f"[1/6 LOCATE] turned {math.degrees(self.scan_turned):.0f} deg: ball "
                                     f"{'seen' if self.seen_ball else 'not seen'}, pins {'seen' if self.seen_pins else 'not seen'}"
                                     f" ({len(self.ball_obs)} still ball sightings, {len(self._steady_pins())} steady pins). Turning on", 0.0)
                return 0.0, 0.0
            turned = abs(wrap(yaw - self.scan_ref))
            if turned >= math.radians(p.scan_step_deg) - 0.03:
                self.scan_turned += turned
                self.scan_phase, self.scan_t, self.dwell_from = "dwell", t, t
                return 0.0, 0.0
            return 0.0, p.w_turn

        if st == "EXPLORE":
            if self.waypoints:
                v, w, arrived = self._goto(self.waypoints[0], p.v_travel)
                self.progress(t, f"[1/6 EXPLORE] {math.dist((x, y), self.waypoints[-1]):.2f} m to vantage point "
                                 f"{self.vantages_done}")
                if arrived:
                    self.waypoints.pop(0)
                if t - self.t_state > 40:
                    self.waypoints = []
                return v, w
            self.say(f"[1/6 EXPLORE] at vantage point {self.vantages_done}: scanning for the pins")
            self.keep_obs = True
            self._step("LOCATE")
            self.scan_start_yaw = None
            return 0.0, 0.0

        if st == "SEEK":
            if self.waypoints:
                v, w, arrived = self._goto(self.waypoints[0], p.v_travel)
                self.progress(t, f"[1/6 SEEK] {math.dist((x, y), self.block) - self.seek_stop:.2f} m more toward the red block")
                if arrived:
                    self.waypoints.pop(0)
                if t - self.t_state > 30:
                    self.waypoints = []
                return v, w
            if self.turn_goal is None:
                self.turn_goal = self.yaw_cum + wrap(math.atan2(self.block[1] - y, self.block[0] - x) - yaw)
            w, done = self._turn(self.turn_goal, p.w_turn)
            if not done:
                return 0.0, w
            self.say(f"[1/6 SEEK] {math.dist((x, y), self.block):.2f} m from the red block, facing it: looking for single pins")
            self.keep_obs = True
            self._step("LOCATE")
            self.scan_start_yaw = None
            return 0.0, 0.0

        if st == "GO":
            if self.waypoints:
                v, w, arrived = self._goto(self.waypoints[0], p.v_travel)
                left_m = math.dist((x, y), self.waypoints[0]) + sum(
                    math.dist(a, b) for a, b in zip(self.waypoints[:-1], self.waypoints[1:]))
                self.progress(t, f"[3/6 GO] {left_m:.2f} m to the start of the run-in")
                if arrived:
                    self.waypoints.pop(0)
                return v, w
            self._step("ALIGN", f"[4/6 ALIGN] at the start of the run-in; turning to face along it")
            return 0.0, 0.0

        if st == "ALIGN":
            sh = self.shot
            if self.sub == 0:                    # face along the run-in
                if self.turn_goal is None:
                    self.turn_goal = self.yaw_cum + wrap(sh.heading - yaw)
                w, done = self._turn(self.turn_goal, p.w_turn)
                if not done:
                    self.progress(t, f"[4/6 ALIGN] turning: {math.degrees(self.turn_goal - self.yaw_cum):+.0f} deg to go")
                    return 0.0, w
                if self.start_mode == "explore" and not self.rechecked:
                    self.sub, self.recheck_from, self.recheck_obs = 2, t, []
                    self.say("[4/6 RECHECK] after the long drive: looking at the ball again from the start of the run-in")
                    return 0.0, 0.0
                self.sub = 1
                self.say(f"[4/6 ALIGN] driving straight in {p.run_in:.2f} m: the bat arrives broadside behind the ball")
            if self.sub == 2:
                if t - self.recheck_from < 1.8:
                    return 0.0, 0.0
                self.rechecked = True
                if len(self.recheck_obs) >= 3:
                    Bn = tuple(float(v) for v in np.median(np.array(self.recheck_obs), 0))
                    moved = math.dist(Bn, self.B)
                    if 0.01 < moved < 0.25:
                        # odometry drift moves the ball and the pins alike in the map: shift the aim with the ball
                        aim = (sh.aim[0] + Bn[0] - self.B[0], sh.aim[1] + Bn[1] - self.B[1])
                        C, tg = stance_for(Bn, aim, self.sm)
                        psi = address_heading(C, Bn, self.cl.x_ball)
                        S = np.asarray(C) - self.cl.run_in * unit(psi)
                        self.B = Bn
                        self.shot = Shot(tangent=float(tg), theta=sh.theta, aim=aim, centre=(float(C[0]), float(C[1])),
                                         heading=float(psi), stage=(float(S[0]), float(S[1])), expected=sh.expected,
                                         first_pin_dist=sh.first_pin_dist)
                        self.waypoints = [self.shot.stage]
                        self._step("GO", f"[4/6 RECHECK] the ball is {moved*100:.1f} cm from where the map had it "
                                         f"(odometry drift): stance re-planned, aim shifted with it")
                        return 0.0, 0.0
                    self.say(f"[4/6 RECHECK] ball within {moved*100:.1f} cm of the map: keeping the plan")
                else:
                    self.say("[4/6 RECHECK] ball not in view from here: keeping the plan")
                self.sub = 1
                self.say(f"[4/6 ALIGN] driving straight in {p.run_in:.2f} m: the bat arrives broadside behind the ball")
                return 0.0, 0.0
            v, w, done = self._drive_line(sh.stage, sh.heading, p.run_in, p.v_run_in)
            d = np.array([x, y]) - np.asarray(sh.stage)
            self.progress(t, f"[4/6 ALIGN] run-in: {p.run_in - float(d @ unit(sh.heading)):.2f} m to go")
            if done or t - self.t_state > 40:
                rho = math.dist((x, y), self.B)
                self._step("BACKSWING", f"[5/6 BACKSWING] in position (by odometry): ball {rho*100:.1f} cm from the robot "
                                        f"centre (planned {p.rho_nominal*100:.1f}); rotating back {p.backswing_deg:.0f} deg")
            return (v, w) if not done else (0.0, 0.0)

        if st == "BACKSWING":
            if self.sub == 0:
                if self.turn_goal is None:
                    phi = math.atan2(self.B[1] - y, self.B[0] - x)
                    self.turn_goal = self._turn_cw_to(phi - math.radians(p.backswing_deg - 90.0))
                w, done = self._turn(self.turn_goal, p.w_backswing, tol_deg=3.0)
                if not done:
                    self.progress(t, f"[5/6 BACKSWING] {math.degrees(self.turn_goal - self.yaw_cum):+.0f} deg to go")
                    return 0.0, w
                self.sub = 1
                return 0.0, 0.0
            if t - self.t_state < 0.3 or self._in_tol is None or t - self._in_tol < 0.5:
                return 0.0, 0.0
            self.swing_from = self.yaw_cum
            self.release_info = dict(t=t, pose=[x, y, yaw], ball=list(self.B), aim=list(self.shot.aim))
            self._step("SWING", f"[6/6 SWING] spinning counter-clockwise at {p.w_swing} rad/s")
            return 0.0, p.w_swing

        if st == "SWING":
            if self.yaw_cum - self.swing_from >= math.radians(p.backswing_deg - 11.0 + p.follow_deg) or t - self.t_state > 3.0:
                self._save_map(None, swing=self.release_info["pose"])
                self._step("WATCH", f"[6/6 SWING] done ({math.degrees(self.yaw_cum - self.swing_from):.0f} deg). "
                                    f"Waiting {p.watch_s:.0f} s for the pins to settle")
                return 0.0, 0.0
            return 0.0, p.w_swing

        if st == "WATCH":
            if t - self.t_state > p.watch_s:
                self._step("SCORE", "[SCORE] facing the rack to count the pins still standing")
                self.score_obs, self.dwell_from = [], None
            return 0.0, 0.0

        if st == "SCORE":
            rack = np.mean(np.asarray(self.map["pins"], float), 0)
            if self.sub == 0:
                if self.turn_goal is None:
                    self.turn_goal = self.yaw_cum + wrap(math.atan2(rack[1] - y, rack[0] - x) - yaw)
                w, done = self._turn(self.turn_goal, p.w_turn)
                if not done:
                    return 0.0, w
                self.sub, self.dwell_from, self.t_look = 1, t, t
                return 0.0, 0.0
            if t - self.t_look < self.fix_dwell:
                return 0.0, 0.0
            pm = PinMap(merge=0.03)
            for stp, q in self.score_obs:
                if math.dist(q, rack) < 0.5:
                    pm.add(stp, q)
            up = len(pm.confirmed(min_n=2))
            down = max(0, self.standing - up)
            self.downs.append(down)
            self.ball_count += 1
            first = self.ball_count == 1
            if first and up == 0:
                verdict = "STRIKE!"
            elif not first and up == 0:
                verdict = "SPARE!"
            elif first:
                verdict = f"{up} left standing: next ball is the spare"
            else:
                verdict = "open frame"
            self.say(f"[SCORE] frame {self.frame_no}, ball {self.ball_count}: {up} standing, {down} down -> {verdict}   "
                     f"(frame so far: {' + '.join(str(d) for d in self.downs)} = {sum(self.downs)})")
            self.standing = up
            frame_over = up == 0 or self.ball_count >= p.max_balls
            if frame_over:
                self.say(f"[SCORE] frame {self.frame_no} total: {sum(self.downs)}. Set up a new rack and put the ball down, "
                         "then: ros2 topic pub --once /bowl/next std_msgs/msg/Empty")
                self.frame_no, self.ball_count, self.standing, self.downs = \
                    self.frame_no + 1, (1 if self.spare_only else 0), 10, []
            else:
                self.say("[DONE] clear the fallen pins, put the ball back for the spare, then: "
                         "ros2 topic pub --once /bowl/next std_msgs/msg/Empty")
            self._go("DONE")
            return 0.0, 0.0

        if st in ("DONE", "FAILED"):
            if self.next_requested:
                self.next_requested = False
                self.map, self.waypoints, self.map_file, self.start_mode_ball = None, [], None, self.start_mode
                self.vantages_done, self.rechecked = 0, False
                self.ball_obs, self.pin_obs, self.block_obs, self.seeks, self.keep_obs = [], [], [], 0, False
                self.seen_ball = self.seen_pins = False
                self.scan_start_yaw = None
                self._step("LOCATE")
            return 0.0, 0.0
        return 0.0, 0.0
