"""Game logic for the bat (ROS-free): odometry + detections -> (v, w), like game.py.

One ball goes like this:
  SEARCH     turn in steps, stopping to look, until the ball and the pins have been seen.
  PLAN       fit the rack (rack.py), choose the launch direction and the stance (shot.py).
  STAGE      drive to the start of the run-in, around the ball and the rack. The bat sticks
             out 35 cm to the right, so wherever the robot may turn on the spot it is
             planned as a 37 cm disc.
  OBSERVE    stopped, facing down the run-in: fresh look at ball and pins, plan again.
  APPROACH   straight run-in to the stance. The bat arrives broadside, just behind the ball.
  LOOK       turn clockwise (the bat moves away from the ball) to face the ball from 22 cm
             and measure it. Its bearing is the one number the aim is sensitive to.
  RANGE      facing the ball: drive straight toward / away from it until it is rho_nominal from
             the centre (the far look misjudges range by several cm; this does not change the aim),
             then LOOK again.
  CORRECT    if the predicted path misses: turn back, creep forward or back, a few cm.
  BACKSWING  turn clockwise until the bat is 150 deg behind the ball.
  SWING      spin counter-clockwise at the rate limit, through the ball and 50 deg past it.
  WATCH      wait for ball and pins to settle.
  SCORE      face the rack and count the pins still up.
  WAIT_NEXT  a person clears the fallen pins, puts the next ball down and sends /bowl/next.

Turns near the ball are always asked for by signed angle on an unwrapped yaw, never "the
short way": the short way may be through the ball.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .game import Game, PinMap, Track, wrap
from .rack import fit_rack
from .shot import (Clearances, StrikeModel, ThrowModel, address_heading, left, miss_distance, path_line,
                   plan_shot, unit)


@dataclass
class BatParams:
    # --- geometry (MEASURE on the robot / pins / ball)
    ball_radius: float = 0.0325
    ball_mass: float = 0.050
    ball_hollow: bool = True
    pin_radius: float = 0.015           # at the top
    pin_height: float = 0.095
    pin_mass: float = 0.0105
    rack_spacing: float = 0.076
    bat_tip_r: float = 0.350
    bat_face_x: float = 0.010
    bat_half_thick: float = 0.010
    # --- launch table: CALIBRATE with practice swings (config/strike_*.json is the sim's)
    #     the ball's path in the tangent frame (see shot.py): lateral offset strike_y at each
    #     distance strike_x, one row per strike_rho, flattened
    strike_rho: list = field(default_factory=lambda: list(StrikeModel().rho))
    strike_x: list = field(default_factory=lambda: list(StrikeModel().x))
    strike_y: list = field(default_factory=lambda: list(StrikeModel().y))
    strike_v: list = field(default_factory=lambda: list(StrikeModel().v_release))
    strike_d_release: float = 0.17
    strike_dir_sd_deg: float = 1.2
    strike_trim_deg: float = 0.0        # CALIBRATE: turns the whole curve. Throws pass LEFT of where they
                                        # were aimed -> raise it by atan(miss / distance)
    hook_correction: bool = True        # False: no sim hook (strike_y ignored); the ball leaves along the bat face's
                                        # direction at FIRST TOUCH and rolls straight. The flat face (bat_face_x ahead
                                        # of the centre line) touches the ball asin((bat_face_x + ball_radius) / rho)
                                        # before the bat points at it, so the ball leaves that much to the right of the
                                        # tangent; the planner aims for it, which puts the bat perpendicular to
                                        # ball -> target at first touch
    rho_nominal: float = 0.265          # robot centre -> ball at the stance
    crr: float = 0.05                   # carpet rolling resistance, for the reach estimate
    # --- behaviour
    strategy: str = "expected"          # expected | nearest | centroid (shot.plan_shot)
    address_gap: float = 0.020          # bat face to ball surface at the end of the run-in
    run_in: float = 0.75
    use_look: bool = True
    aim_tol: float = 0.012              # accepted predicted miss at the aim point
    rho_tol: float = 0.015              # accepted ball distance at the look: rho_nominal - rho_tol ...
    rho_tol_out: float = 0.015          # ... rho_nominal + rho_tol_out (further out = closer to the bat tip)
    w_look: float = 0.8                 # turn rate near the ball (LOOK, CORRECT): slower = less coasting into it
    settle_s: float = 0.5               # stand still after the run-in before turning to look
    range_tries: int = 3                # RANGE moves per ball before giving up on the distance
    keep_close_look: float = 0.15       # after a retreat keep the close-look ball position unless the far look
                                        # disagrees by more than this (m): the ball was moved
    backswing_deg: float = 150.0
    follow_deg: float = 50.0
    w_swing: float = 2.6                # apple's motors ignore faster spins (tools/spin_probe.py)
    w_backswing: float = 1.5
    v_travel: float = 0.20
    v_run_in: float = 0.12
    w_turn: float = 1.2
    scan_step_deg: float = 30.0
    dwell: float = 0.7
    settle: float = 0.45                # after stopping, before frames are trusted
    observe_s: float = 1.2
    watch_s: float = 4.0
    avoid_ball: float = 0.42            # keep-out radii for the path (robot + bat as a disc)
    avoid_rack: float = 0.54
    min_pins: int = 3
    max_balls: int = 2


class BatGame(Game):
    QUIET = ("BACKSWING", "SWING", "WATCH", "SCORE")       # the ball is (about to be) moving

    def __init__(self, p: BatParams, log=print):
        super().__init__(p, log)
        nx, trim = len(p.strike_x), math.tan(math.radians(p.strike_trim_deg))
        if p.hook_correction:
            ys = list(p.strike_y)
        else:                       # straight path, turned right by the first-touch angle of each strike_rho row
            ys = [-p.strike_x[k % nx] * math.tan(self.first_touch(p.strike_rho[k // nx], p)) for k in range(len(p.strike_y))]
        self.sm = StrikeModel(rho=list(p.strike_rho), x=list(p.strike_x),
                              y=[y + p.strike_x[k % nx] * trim for k, y in enumerate(ys)],
                              v_release=list(p.strike_v), d_release=p.strike_d_release, rho_nominal=p.rho_nominal,
                              dir_sd_deg=p.strike_dir_sd_deg)
        self.notes = []             # (t, text): why a ball was given up, for the logs
        self.tm = ThrowModel(ball_radius=p.ball_radius, ball_mass=p.ball_mass, ball_k=2 / 3 if p.ball_hollow else 0.4,
                             pin_mass=p.pin_mass, pin_height=p.pin_height, pin_top_radius=p.pin_radius, crr=p.crr)
        self.x_ball = p.bat_face_x + p.ball_radius + p.address_gap
        self.cl = Clearances(sweep_r=math.hypot(p.bat_tip_r, p.bat_half_thick) + 0.001, run_in=p.run_in, x_ball=self.x_ball)
        self.yaw_cum = 0.0
        self._last_yaw = None
        self.fresh_ball, self.fresh_pins, self.t_fresh = Track(), PinMap(merge=0.03), 1e18
        self.rack = None            # RackFit in odom, for the first ball (the full rack)
        self.n_up = 10              # pins believed standing
        self.shot = None
        self.sub = 0
        self.turn_goal = None
        self.line = None
        self.restage = 0
        self.B_close, self.range_moves = None, 0
        self.scan_turns = 0
        self.swing_from = 0.0
        self.B = None               # ball position the current plan uses
        self.scan_pts, self.t_scan = None, -1e9      # latest LiDAR returns in odom, and when
        self.score_est = []
        self._in_tol = None
        self.B_close = None         # ball position from the close look (LOOK), trusted over far looks
        self.range_moves = 0

    @staticmethod
    def first_touch(rho, p):
        """Angle (rad) by which the flat bat face meets the ball before the bat points at its centre."""
        return math.asin(min(1.0, (p.bat_face_x + p.ball_radius) / max(rho, 1e-6)))

    # ------------------------------------------------------------------ inputs
    def on_odom(self, t, x, y, yaw):
        if self._last_yaw is not None:
            self.yaw_cum += wrap(yaw - self._last_yaw)
        self._last_yaw = yaw
        super().on_odom(t, x, y, yaw)

    def on_detections(self, stamp, det):
        if stamp < self.t_next_req + 0.2:
            return      # captured before the ball was put down for this throw (late frames)
        pose = self.pose_at(stamp)
        if pose is None:
            return
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        to_odom = lambda bx, by: (x + c * bx - s * by, y + s * bx + c * by)
        fresh = stamp >= self.t_fresh
        b = det.get("ball")
        if b is not None and self.state not in self.QUIET:
            w = 1.0 / (0.15 + b["range"]) ** 2
            q = to_odom(b["x"], b["y"])
            self.ball.add(stamp, q, w, b["range"])
            if fresh:
                self.fresh_ball.add(stamp, q, w, b["range"])
        for pdet in det.get("pins", []):
            if pdet["range"] < 2.8:
                w = 1.0 / (0.2 + pdet["range"]) ** 2
                q = to_odom(pdet["x"], pdet["y"])
                self.pins.add(stamp, q, w, pdet["range"])
                if fresh:
                    self.fresh_pins.add(stamp, q, w, pdet["range"])

    def on_scan(self, stamp, ranges, angle_min, angle_increment, scan_x=-0.032):
        """LiDAR returns -> points in odom. The scan plane is 18 cm up: it sees walls, furniture
        and legs, not the ball or the pins. Used to keep stance and run-in out of their reach."""
        pose = self.pose_at(stamp)
        if pose is None:
            return
        x, y, yaw = pose
        r = np.asarray(ranges, float)
        a = yaw + angle_min + angle_increment * np.arange(len(r))
        ok = (r > 0.15) & (r < 3.0) & np.isfinite(r)
        ox, oy = x + scan_x * math.cos(yaw), y + scan_x * math.sin(yaw)
        self.scan_pts = np.stack([ox + r[ok] * np.cos(a[ok]), oy + r[ok] * np.sin(a[ok])], 1)
        self.t_scan = stamp

    # ------------------------------------------------------------------ helpers
    def _go(self, st, why=None):
        if why:
            self.log(f"[{self.t:7.2f}] {why}")
            self.notes.append((round(self.t, 1), why))
        self._set(st)
        self.sub, self.turn_goal, self.line, self._in_tol = 0, None, None, None

    @staticmethod
    def _fmt(q):
        return tuple(round(float(v), 3) for v in q)

    def _observe_from_now(self):
        self.fresh_ball, self.fresh_pins = Track(), PinMap(merge=0.03)
        self.t_fresh = self.t + self.p.settle

    def _turn(self, goal_cum, w_max, tol_deg=1.0):
        """Turn to an unwrapped yaw. Returns (w, done); done once inside tol for 0.2 s."""
        e = goal_cum - self.yaw_cum
        if abs(e) < math.radians(tol_deg):
            if self._in_tol is None:
                self._in_tol = self.t
            return 0.0, self.t - self._in_tol > 0.2
        self._in_tol = None
        w = 2.5 * e
        if abs(w) < 0.25:
            w = math.copysign(0.25, w)
        return float(np.clip(w, -w_max, w_max)), False

    def _turn_cw_to(self, heading):
        """Unwrapped goal reached by turning clockwise only."""
        return self.yaw_cum - ((self._pose()[2] - heading) % (2 * math.pi))

    def _turn_ccw_to(self, heading):
        return self.yaw_cum + ((heading - self._pose()[2]) % (2 * math.pi))

    def _drive_line(self, p0, hdg, s_goal, v_max, tol=0.004):
        """Follow the line through p0 along hdg to the point s_goal along it (forward or back)."""
        x, y, yaw = self._pose()
        d = np.array([x, y]) - np.asarray(p0)
        s, c = float(d @ unit(hdg)), float(d @ left(hdg))
        rem = s_goal - s
        if abs(rem) < tol:
            return 0.0, 0.0, True
        sgn = 1.0 if rem > 0 else -1.0
        v = sgn * min(v_max, max(0.03, 1.2 * abs(rem)))
        steer = float(np.clip(3.0 * c, -0.3, 0.3)) if abs(rem) > 0.10 else 0.0
        w = float(np.clip(2.5 * wrap(hdg - sgn * steer - yaw), -0.8, 0.8))
        return v, w, False

    def _rack_centroid(self):
        pts = self._pins_now()
        return tuple(np.mean(pts, 0)) if pts else None

    def _pins_now(self):
        """Standing pins the plan should use. First ball: the fitted rack, which includes
        the pins hidden behind others. Later balls: every pin seen since the search for
        this ball began, from wherever (searching, driving up, the look from the run-in),
        so that a pin hidden from one place is still planned around. Sightings from more
        than 1.6 m are left out when nearer ones exist: they scatter by several cm and
        would stand in as extra pins. Nothing from before the last swing is kept: a swing
        shifts the robot by several cm that odometry does not see."""
        if self.rack is not None:
            return list(self.rack.spots)
        return self.pins.confirmed(max_range=1.6) or self.pins.confirmed()

    def _try_fit(self, pinmap, min_n):
        x, y, _ = self._pose()
        pts = pinmap.confirmed(min_n=min_n)
        fit = fit_rack(pts, self.p.rack_spacing, toward=(x, y)) if len(pts) >= 3 else None
        if fit is not None and fit.n_inliers >= 4 and fit.n_inliers >= 0.7 * len(pts):
            return fit
        return None

    def _ready(self):
        need = self.p.min_pins if self.ball_count == 0 else 1
        return self.ball.n >= 3 and len(self.pins.confirmed()) >= need

    def _plan(self, pins=None):
        pins = self._pins_now() if pins is None else pins
        if not pins or self.B is None:
            return None
        obst = self.scan_pts if self.t - self.t_scan < 3.0 else None
        return plan_shot(self.B, pins, self.sm, self.tm, self.cl, strategy=self.p.strategy,
                         obstacles=obst, start=self._pose()[:2])

    # ------------------------------------------------------------------ main tick
    def tick(self, t):
        self.t = t
        p = self.p
        x, y, yaw = self._pose()
        st = self.state

        if st == "SEARCH":
            if self._ready():
                self._go("PLAN")
                return 0.0, 0.0
            if self.scan_start_yaw is None:
                self.scan_start_yaw, self.scan_phase, self.scan_t = yaw, "dwell", t
                self.scan_turned = 0.0
            if self.scan_phase == "dwell":
                if t - self.scan_t > p.dwell:
                    if self.scan_turned >= 2 * math.pi + 0.1:
                        self.scan_turns += 1
                        self.scan_start_yaw = None
                        if self.scan_turns >= 3 or self.ball.n < 3:
                            self._go("FAILED", f"{self.scan_turns} full turns without seeing ball ({self.ball.n} sightings) "
                                               f"and pins ({len(self.pins.confirmed())} confirmed)")
                        else:
                            self._go("EXPLORE")      # ball seen, pins not: they are small, go closer
                        return 0.0, 0.0
                    self.scan_phase, self.scan_ref = "turn", yaw
                return 0.0, 0.0
            turned = abs(wrap(yaw - self.scan_ref))
            if turned >= math.radians(p.scan_step_deg) - 0.03:
                self.scan_turned += turned
                self.scan_phase, self.scan_t = "dwell", t
                return 0.0, 0.0
            return 0.0, p.w_turn

        if st == "EXPLORE":
            # toward the ball, stopping 1 m short: the pins are within 0.6 m of it. The robot looks
            # where it drives, so pins on the way come into view long before the bat could reach them.
            if self._ready():
                self._go("PLAN")
                return 0.0, 0.0
            B = np.asarray(self.ball.mean())
            d = B - np.array([x, y])
            dist = float(np.linalg.norm(d))
            if self.line is None:
                self.line = tuple(np.array([x, y]) + d / dist * max(0.0, dist - 1.0))
            v, w, arrived = self._goto(self.line, p.v_travel)
            if arrived or dist < 1.0 or t - self.t_state > 30:
                self._go("SEARCH")
                return 0.0, 0.0
            return v, w

        if st == "PLAN":
            self.B = self.ball.mean()
            pins = None
            if self.rack is None and self.ball_count == 0:
                # from this far the fit is only good enough to get going: use it, do not keep it
                fit = self._try_fit(self.pins, 2)
                pins = list(fit.spots) if fit is not None else None
            self.shot = self._plan(pins)
            if self.shot is None:
                self._go("FAILED", f"no stance keeps the bat clear of the pins and of what the LiDAR sees "
                                   f"(ball {self._fmt(self.B)}, {len(pins or self._pins_now())} pins)")
                return 0.0, 0.0
            self.waypoints = self._plan_path((x, y), self.shot.stage)
            self._go("STAGE")
            return 0.0, 0.0

        if st == "STAGE":
            if self.waypoints:
                v, w, arrived = self._goto(self.waypoints[0], p.v_travel)
                if arrived:
                    self.waypoints.pop(0)
                return v, w
            if t - self.t_state > 90:
                self._go("FAILED", "could not reach the run-in start in 90 s")
                return 0.0, 0.0
            if self.turn_goal is None:
                # look between the ball and the aim point, so that both are well inside the image
                mid = (np.asarray(self.B) + np.asarray(self.shot.aim)) / 2
                self.turn_goal = self.yaw_cum + wrap(math.atan2(mid[1] - y, mid[0] - x) - yaw)
            w, done = self._turn(self.turn_goal, p.w_turn)
            if done:
                self._go("OBSERVE")
                self._observe_from_now()
            return 0.0, w

        if st == "OBSERVE":
            waited = t - self.t_fresh
            if waited < p.observe_s or (self.fresh_ball.n < 2 and waited < p.observe_s + 2.0):
                return 0.0, 0.0
            if self.fresh_ball.n < 2:
                self.log(f"[{t:7.2f}] ball not seen from the run-in: searching again")
                self.ball.clear()
                self.scan_start_yaw = None
                self._go("SEARCH")
                return 0.0, 0.0
            self.B = self.fresh_ball.mean()
            if self.B_close is not None and math.dist(self.B, self.B_close) < p.keep_close_look:
                self.log(f"[{t:7.2f}] using the close look's ball {self._fmt(self.B_close)} "
                         f"(far look says {self._fmt(self.B)})")
                self.B = self.B_close
            if self.ball_count == 0:
                self.rack = self._try_fit(self.fresh_pins, 2) or self.rack
            shot = self._plan()
            if shot is None:
                self._go("FAILED", f"no clear stance after the close look: ball {self._fmt(self.B)}, "
                                   f"pins {[self._fmt(q) for q in self._pins_now()]}")
                return 0.0, 0.0
            off = np.array([x, y]) - np.asarray(shot.centre)
            lat, along = float(off @ left(shot.heading)), float(-off @ unit(shot.heading))
            self.shot = shot
            if (abs(lat) > 0.04 or along < 0.45) and self.restage < 2:
                self.restage += 1
                self.waypoints = self._plan_path((x, y), shot.stage)
                self._go("STAGE")
                return 0.0, 0.0
            self.restage = 0
            self.B_close, self.range_moves = None, 0
            self._go("APPROACH")
            return 0.0, 0.0

        if st == "APPROACH":
            sh = self.shot
            if self.sub == 0:                    # square up to the run-in heading first
                if self.turn_goal is None:
                    self.turn_goal = self.yaw_cum + wrap(sh.heading - yaw)
                w, done = self._turn(self.turn_goal, p.w_turn)
                if not done:
                    return 0.0, w
                self.sub = 1
            v, w, done = self._drive_line(sh.stage, sh.heading, p.run_in, p.v_run_in)
            if done:
                self._go("LOOK" if p.use_look else "BACKSWING")
                return 0.0, 0.0
            if t - self.t_state > 40:
                self._go("FAILED", "run-in took more than 40 s")
                return 0.0, 0.0
            return v, w

        if st == "LOOK":
            if self.sub == 0:
                if t - self.t_state < p.settle_s:
                    return 0.0, 0.0                  # let the robot stop coasting before it turns
                if self.turn_goal is None:
                    self.turn_goal = self._turn_cw_to(math.atan2(self.B[1] - y, self.B[0] - x))
                w, done = self._turn(self.turn_goal, p.w_look)
                if not done:
                    return 0.0, w
                self.sub = 1
                self._observe_from_now()
                return 0.0, 0.0
            waited = t - self.t_fresh
            if waited < 0.6 or (self.fresh_ball.n < 2 and waited < 2.0):
                return 0.0, 0.0
            if self.fresh_ball.n >= 2:
                self.B = self.fresh_ball.mean()
                self.B_close = self.B
            C = np.array([x, y])
            rho = float(np.linalg.norm(np.asarray(self.B) - C))
            miss = miss_distance(C, self.B, self.shot.aim, self.sm)
            lo, hi = p.rho_nominal - p.rho_tol, p.rho_nominal + p.rho_tol_out
            self.log(f"[{t:7.2f}] look: ball {rho*100:.1f} cm from centre (accept {lo*100:.1f}-{hi*100:.1f}), "
                     f"predicted miss {miss*100:+.1f} cm (accept +-{p.aim_tol*100:.1f})")
            if abs(miss) <= p.aim_tol and lo <= rho <= hi:
                self.range_moves = 0
                self._go("BACKSWING")
                return 0.0, 0.0
            if not (lo <= rho <= hi) and self.range_moves < p.range_tries:
                # facing the ball: moving straight along this line fixes the distance, not the aim
                self.range_moves += 1
                self.range_goal = (rho - p.rho_nominal, (x, y), yaw)
                self.log(f"[{t:7.2f}] range: ball is {rho*100:.1f} cm away, driving "
                         f"{(rho - p.rho_nominal)*100:+.1f} cm toward it")
                self._go("RANGE")
                return 0.0, 0.0
            # find the creep along the (safe) address heading that puts the path on the aim point
            hc = address_heading(C, self.B, self.x_ball) - math.radians(8.0)
            best = None
            for s in np.linspace(-0.07, max(0.0, p.address_gap - 0.01), 116):   # forward: bat stays >= 1 cm behind the ball
                C2 = C + s * unit(hc)
                r2 = float(np.linalg.norm(np.asarray(self.B) - C2))
                if lo <= r2 <= hi:
                    m = abs(miss_distance(C2, self.B, self.shot.aim, self.sm))
                    if best is None or m < best[0]:
                        best = (m, float(s))
            self.creep = (hc, best[1] if best else 0.0, (x, y))
            if best is None or best[0] > 2 * p.aim_tol:
                self.retries += 1
                self._go("RETREAT" if self.retries <= 2 else "CORRECT")
            else:
                self._go("CORRECT")
            return 0.0, 0.0

        if st == "RANGE":
            s_goal, p0, hdg = self.range_goal
            v, w, done = self._drive_line(p0, hdg, s_goal, 0.05, tol=0.003)
            if done or t - self.t_state > 10:
                self._go("LOOK")
                self.sub = 1                      # already facing the ball: just look again
                self._observe_from_now()
                return 0.0, 0.0
            return v, w

        if st in ("CORRECT", "RETREAT"):
            hc, s, p0 = self.creep
            if self.sub == 0:
                if self.turn_goal is None:
                    self.turn_goal = self._turn_ccw_to(hc)
                w, done = self._turn(self.turn_goal, p.w_look)
                if not done:
                    return 0.0, w
                self.sub = 1
            goal = s if st == "CORRECT" else -0.32
            v, w, done = self._drive_line(p0, hc, goal, 0.05 if st == "CORRECT" else 0.12, tol=0.002 if st == "CORRECT" else 0.01)
            if done or t - self.t_state > 15:
                if st == "CORRECT":
                    self._go("BACKSWING")
                else:
                    self.shot = self._plan()     # same ball estimate (from the close look), new stance
                    if self.shot is None:
                        self._go("FAILED", "no clear stance after backing off")
                        return 0.0, 0.0
                    self.waypoints = self._plan_path((x, y), self.shot.stage)
                    self._go("STAGE")
                return 0.0, 0.0
            return v, w

        if st == "BACKSWING":
            if self.sub == 0:
                if self.turn_goal is None:
                    phi = math.atan2(self.B[1] - y, self.B[0] - x)
                    self.turn_goal = self._turn_cw_to(phi - math.radians(p.backswing_deg - 90.0))
                w, done = self._turn(self.turn_goal, p.w_backswing, tol_deg=3.0)
                if not done:
                    return 0.0, w
                self.sub = 1
                return 0.0, 0.0
            if t - self.t_state < 0.3 or self._in_tol is None or t - self._in_tol < 0.5:
                return 0.0, 0.0
            C = (x, y)
            o, th, v = path_line(C, self.B, self.sm, self.shot.first_pin_dist)
            self.swing_from = self.yaw_cum
            self.release_info = dict(t=t, pose=[x, y, yaw], ball=[float(self.B[0]), float(self.B[1])],
                                     path_origin=[float(o[0]), float(o[1])], path_dir=float(th), v_expected=float(v),
                                     aim=list(self.shot.aim), expected_pins=self.shot.expected,
                                     first_pin_dist=self.shot.first_pin_dist,
                                     miss_pred=miss_distance(C, self.B, self.shot.aim, self.sm))
            self._go("SWING")
            return 0.0, p.w_swing

        if st == "SWING":
            # the bat meets the ball about 11 deg before it points at it, then pushes it for ~40 deg
            self.B_close, self.range_moves = None, 0
            if self.yaw_cum - self.swing_from >= math.radians(p.backswing_deg - 11.0 + p.follow_deg) or t - self.t_state > 3.0:
                self.pins.clear()                # positions from before the swing no longer hold
                self._go("WATCH")
                return 0.0, 0.0
            return 0.0, p.w_swing

        if st == "WATCH":
            if t - self.t_state < p.watch_s:
                return 0.0, 0.0
            self._go("SCORE")
            return 0.0, 0.0

        if st == "SCORE":
            # Face where the pins were and count the red knobs still up. A lower bound on what
            # is left (a pin hidden behind another is not counted), so an upper bound on the score.
            if self.sub == 0:
                if self.turn_goal is None:
                    c = np.asarray(self.shot.aim)
                    self.turn_goal = self.yaw_cum + wrap(math.atan2(c[1] - y, c[0] - x) - yaw)
                w, done = self._turn(self.turn_goal, p.w_turn)
                if not done:
                    return 0.0, w
                self.sub = 1
                self._observe_from_now()
                return 0.0, 0.0
            if t - self.t_fresh < p.observe_s:
                return 0.0, 0.0
            seen = len(self.fresh_pins.confirmed(min_n=2))
            self.score_est.append(max(0, self.n_up - seen))
            self.log(f"[{t:7.2f}] score: {seen} pins seen standing, so up to {self.n_up - seen} went down")
            self.n_up = min(self.n_up, seen) if seen else self.n_up
            self.rack = None
            self.ball_count += 1
            self._go("WAIT_NEXT" if self.ball_count < p.max_balls else "DONE")
            return 0.0, 0.0

        if st == "WAIT_NEXT":
            if self.next_requested:
                self.next_requested = False
                self.ball.clear()
                self.pins.clear()                # the fallen pins have been cleared away: map afresh
                self.scan_start_yaw = None
                self.scan_turns = 0
                self.retries = 0
                self.restage = 0
                self.B_close, self.range_moves = None, 0
                self._go("SEARCH")
            return 0.0, 0.0

        if st == "FAILED":
            if self.next_requested:
                self.next_requested = False
                self.ball_count += 1
                if self.ball_count >= p.max_balls:
                    self._go("DONE")
                else:
                    self.ball.clear()
                    self.pins.clear()
                    self.scan_start_yaw = None
                    self.scan_turns = 0
                    self.retries = 0
                    self.restage = 0
                    self.B_close, self.range_moves = None, 0
                    self._go("SEARCH")
            return 0.0, 0.0

        if st == "DONE":
            self.done = True
        return 0.0, 0.0
