"""Sim setups for the bat robot: layouts, the matching node parameters, and the referee.

The bat swings from where the ball lies, so (unlike the U pusher) the ball has to start
within reach of the pins: `sample_bat_layout` puts it 0.33-0.60 m in front of the rack.
The robot starts anywhere else in the 2 x 2 m patch, at least 0.6 m from ball and pins, so
that its first turn on the spot cannot sweep the bat through them.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import replace

import numpy as np

from .tb3_model import BatSpec
from .world import ARENA, BALLS, MOUNTS, PINS, Layout, WorldSpec, rack_positions

CURVE_X = [round(0.04 * k, 2) for k in range(1, 31)]     # as tools/bat_strike.py
PIN_FACE_TO_AXIS = 0.020      # the detector ranges to the pin's visible face: add this to reach its axis
                              # (fitted against ground truth, tools/bat_check_vision.py)
BALL_R_BIAS_PX = -0.6         # see VisionParams.ball_r_bias_px (fitted in sim; re-fit on real frames)
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), "config")


def _ball_spot(rng, pins_xy, toward, dist=(0.33, 0.60), spread=0.6):
    """A ball position `dist` from the pin nearest to `toward`, on the side facing it."""
    pins = np.asarray(pins_xy, float)
    c = pins.mean(0)
    for _ in range(400):
        ang = math.atan2(toward[1] - c[1], toward[0] - c[0]) + rng.uniform(-spread, spread)
        u = np.array([math.cos(ang), math.sin(ang)])
        front = pins[np.argmax(pins @ u)]                      # the pin furthest out in that direction
        b = front + u * rng.uniform(*dist) + np.array([-u[1], u[0]]) * rng.uniform(-0.05, 0.05)
        if (ARENA[0][0] + 0.1 < b[0] < ARENA[0][1] - 0.1 and ARENA[1][0] + 0.1 < b[1] < ARENA[1][1] - 0.1
                and np.min(np.linalg.norm(pins - b, axis=1)) > dist[0] - 0.02):
            return (float(b[0]), float(b[1]))
    return None


def sample_bat_layout(rng: np.random.Generator, spacing: float) -> Layout:
    for _ in range(2000):
        head = (rng.uniform(1.15, 1.55), rng.uniform(-0.45, 0.45))
        rack_yaw = rng.uniform(-0.5, 0.5)
        pins = rack_positions(head, rack_yaw, spacing)
        ball = _ball_spot(rng, pins, (head[0] - math.cos(rack_yaw), head[1] - math.sin(rack_yaw)))
        if ball is None:
            continue
        rob = (rng.uniform(0.1, 0.9), rng.uniform(-0.8, 0.8))
        if math.dist(rob, ball) < 0.6 or min(math.dist(rob, p) for p in pins) < 0.7:
            continue
        return Layout(rob, rng.uniform(-math.pi, math.pi), ball, head, rack_yaw)
    raise RuntimeError("bat layout sampling failed")


def next_ball_xy(rng, standing_xy, robot_xy):
    """Where the person puts the next ball: in front of what is left, on the robot's side,
    never within 0.45 m of the robot (its bat reaches 0.35 m)."""
    for _ in range(50):
        b = _ball_spot(rng, standing_xy, robot_xy, spread=1.0)
        if b is not None and math.dist(b, robot_xy) > 0.45:
            return b
    return None


def bat_world(ball="hockey65", pins="print95", seed=0, crr=-1.0, spacing=-1.0, slope_deg=0.0) -> WorldSpec:
    """Randomised per seed: layout, carpet rolling resistance, carpet look, lighting, and a
    floor slope of up to `slope_deg` in a random direction."""
    rng = np.random.default_rng(seed)
    b = BALLS[ball]
    pn = PINS[pins] if spacing <= 0 else replace(PINS[pins], spacing=float(spacing))
    lay = sample_bat_layout(rng, pn.spacing)
    crr_ = float(crr) if crr > 0 else float(rng.uniform(*b.crr_range))
    gain = float(rng.uniform(0.8, 1.25))
    sl, sd = math.radians(slope_deg) * rng.uniform(0, 1), rng.uniform(-math.pi, math.pi)
    return WorldSpec(ball=b, pins=pn, mount=MOUNTS["bat"], bat=BatSpec(), layout=lay, crr=crr_,
                     carpet_seed=int(seed % 8), light_gain=gain, slope=(sl * math.cos(sd), sl * math.sin(sd)))


def strike_table(ball_name: str):
    """Launch table for a ball (tools/bat_strike.py table): {"x": [...], "rows": [{hit_r, rho, y, v_release, ...}]}."""
    path = os.path.join(CONFIG_DIR, f"strike_{ball_name}.json")
    if not os.path.exists(path):             # installed without --symlink-install: look in the share directory
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory("turtlebowl"), "config", f"strike_{ball_name}.json")
    with open(path) as f:
        return json.load(f)


def pin_perception(pn) -> dict:
    """Detector settings for the pin type. The 68.5 % printed pins (65 mm) have a knob under 10 mm wide, a few
    pixels at 1 m: `pin_scaled` makes the size limits follow the knob's expected size, and for the all-red
    version `pin_solid` finds the whole pin. `pin_width` is the range offset from the visible face to the axis,
    fitted in sim (tools/bat_check_vision.py): recalibrate it on the robot."""
    if pn.height >= 0.08:
        return {}
    if pn.rgba[0] > 0.6 and pn.rgba[1] < 0.3:     # red body
        return dict(pin_solid=True, pin_width=0.055, pin_knob_h=0.004)    # no knob: the flat top of the pin is the 'knob'
    return dict(pin_scaled=True, pin_width=0.009)


def vision_params(perc: dict):
    """VisionParams from a flat node-parameter dict (the HSV ranges are flat lists of 6 numbers per range)."""
    from ..vision import VisionParams
    kw = dict(perc)
    for k in ("ball_hsv", "band_hsv"):
        if k in kw and kw[k] and not isinstance(kw[k][0], (list, tuple)):
            kw[k] = [list(kw[k][i:i + 6]) for i in range(0, len(kw[k]), 6)]
    return VisionParams(**kw)


def bat_node_params(ws: WorldSpec, errors: dict | None = None):
    """(perception params, bat-game params) as flat dicts, like presets.node_params.
    errors: added to the true camera mount values (a mis-measured mount)."""
    from .presets import band_width
    m, pn, b = ws.mount, ws.pins, ws.ball
    bat = ws.bat or BatSpec()
    perc = dict(cam_x=m.cam_x, cam_y=m.cam_y, cam_z=m.cam_z, cam_pitch_up_deg=m.cam_pitch_up_deg,
                cam_roll_deg=m.cam_roll_deg, ball_radius=b.radius, ball_offaxis=True, ball_r_bias_px=BALL_R_BIAS_PX, pin_height=pn.height,
                pin_width=PIN_FACE_TO_AXIS * 2, band_z=pn.band_z, band_width=band_width(pn))
    perc.update(pin_perception(pn))
    if b.rgba[2] > b.rgba[0]:                       # a blue ball (flat list: it goes to ROS parameters as is)
        perc["ball_hsv"] = [100, 120, 50, 130, 255, 255]
    for k, v in (errors or {}).items():
        if v:
            perc[k] = perc[k] + v
    tab = strike_table(b.name)
    rows = tab["rows"]
    row = min(rows, key=lambda r: abs(r["hit_r"] - bat.hit_r))
    game = dict(ball_radius=b.radius, ball_mass=b.mass, ball_hollow=bool(b.shell), pin_radius=pn.width / 2,
                pin_height=pn.height, pin_mass=pn.mass, rack_spacing=pn.spacing, bat_tip_r=bat.tip_r,
                bat_face_x=bat.face_x, bat_half_thick=bat.thick / 2,
                strike_rho=[r["rho"] for r in rows], strike_x=list(tab["x"]),
                strike_y=[v for r in rows for v in r["y"]], strike_v=[r["v_release"] for r in rows],
                strike_d_release=row["d_release"], rho_nominal=row["rho"])
    return perc, game


class BatReferee:
    """The person running the game, for the bat: scores each ball once everything has
    stopped, clears the fallen pins, puts the next ball down in front of what is left and
    presses "next". Also keeps the ground truth the robot never sees: where the ball
    really went, and whether the robot or its bat touched a pin that was still standing."""

    def __init__(self, sim, ball_timeout=240.0, max_balls=2, seed=0):
        self.sim = sim
        self.rng = np.random.default_rng(seed + 31)
        self.ball_timeout, self.max_balls = ball_timeout, max_balls
        self.ball_idx, self.t_ball = 0, 0.0
        self.standing = set(range(10))
        self.results, self.cur = [], {}
        self.robot_state = "SEARCH"
        self.t_end_req = None
        self.finished = False
        self.fouls0 = self.touch0 = 0
        self.ball0 = sim.ball_pos()[:2].copy()
        self.swing = None

    def on_state(self, t, state, info=None):
        if state == self.robot_state:
            return
        self.robot_state = state
        s = self.sim
        if state == "SWING":
            b = s.ball_pos()[:2].copy()
            self.swing = dict(t=t, b0=b, pa=None, pb=None, vmax=0.0, closest=None)
            self.cur.update(swung=True, t_swing=t - self.t_ball, ball_moved_before_swing=float(np.linalg.norm(b - self.ball0)),
                            bat_hit_standing_pin_before_swing=s.standing_fouls - self.fouls0 > 0)
            if info:
                x0, y0, th0 = s.ws.layout.robot_xy[0], s.ws.layout.robot_xy[1], s.ws.layout.robot_yaw
                c, sn = math.cos(th0), math.sin(th0)
                px, py, pth = s.true_pose()
                ox, oy, oth = info["pose"]
                self.cur["odom_err"] = float(math.dist((x0 + c * ox - sn * oy, y0 + sn * ox + c * oy), (px, py)))

                def w(q):
                    """A point the robot believes in (odom frame) -> where that is in the world,
                    going through the robot's own frame so that odometry drift drops out."""
                    dx, dy = q[0] - ox, q[1] - oy
                    rx, ry = math.cos(oth) * dx + math.sin(oth) * dy, -math.sin(oth) * dx + math.cos(oth) * dy
                    return (px + math.cos(pth) * rx - math.sin(pth) * ry, py + math.sin(pth) * rx + math.cos(pth) * ry)

                self.cur.update(ball_est_err=float(math.dist(w(info["ball"]), b)), aim_world=w(info["aim"]),
                                expected_pins=info.get("expected_pins"), miss_pred=info.get("miss_pred"),
                                first_pin_dist=info.get("first_pin_dist", 9.0))
                # how far the aim point is from the nearest pin that is really standing
                pins = [(x, y) for i, (x, y, _) in enumerate(s.pin_state()) if i in self.standing]
                self.cur["aim_to_pin"] = float(min(math.dist(self.cur["aim_world"], q) for q in pins))
                # the ball as the robot believes it and as it is, both in the robot's own frame
                # (so odometry drift drops out): this is what the throw depends on
                er = math.atan2(info["ball"][1] - oy, info["ball"][0] - ox) - oth
                tr = math.atan2(b[1] - py, b[0] - px) - pth
                self.cur.update(rho_est=float(math.dist(info["ball"], (ox, oy))), rho_true=float(math.dist(b, (px, py))),
                                ball_bearing_err_deg=math.degrees(math.atan2(math.sin(er - tr), math.cos(er - tr))))
                # to record where the ball really goes in the frame the robot aims in: its own
                # belief of ball and centre at the start of the swing
                bel = np.array(info["ball"])
                tg = math.atan2(bel[1] - oy, bel[0] - ox) + math.pi / 2

                def to_belief(q):
                    dx, dy = q[0] - px, q[1] - py           # world -> robot frame (true pose) -> odom (believed pose)
                    rx, ry = math.cos(pth) * dx + math.sin(pth) * dy, -math.sin(pth) * dx + math.cos(pth) * dy
                    o = np.array([ox + math.cos(oth) * rx - math.sin(oth) * ry, oy + math.sin(oth) * rx + math.cos(oth) * ry]) - bel
                    return float(o @ np.array([math.cos(tg), math.sin(tg)])), float(o @ np.array([-math.sin(tg), math.cos(tg)]))

                self.swing.update(to_belief=to_belief, trace=[(0.0, 0.0)])
        if state in ("WAIT_NEXT", "DONE", "FAILED") and self.t_end_req is None:
            self.t_end_req = t
            self.cur["end_state"] = state

    def update(self, t):
        """'next' when the next ball is down, 'end' when the frame is over, else None."""
        if self.finished:
            return None
        s = self.sim
        sw = self.swing
        if sw is not None:
            b = s.ball_pos()[:2]
            d = float(np.linalg.norm(b - sw["b0"]))
            sw["vmax"] = max(sw["vmax"], s.ball_speed())
            if "to_belief" in sw and d > 0.004 * len(sw["trace"]):
                sw["trace"].append(sw["to_belief"](b))
            if "aim_world" in self.cur:
                # true miss: how far the ball's centre passes from the point it was aimed through,
                # before it reaches that point's distance (after that the pins have deflected it)
                da = float(np.linalg.norm(b - np.array(self.cur["aim_world"])))
                if sw["closest"] is None or da < sw["closest"]:
                    sw["closest"] = da
                    self.cur["miss_true"] = da
        if self.t_end_req is None and t - self.t_ball > self.ball_timeout:
            self.t_end_req = t
            self.cur["end_state"] = "TIMEOUT:" + self.robot_state
        if self.t_end_req is None or t - self.t_end_req < 2.0 or s.ball_speed() > 0.005:
            return None
        down = s.pins_down(self.standing)
        if sw and len(sw.get("trace", [])) > 5:
            # the ball's true path in the believed tangent frame, up to the first pin (after
            # that it is no longer a free path): what the launch table should have said
            tr = np.array(sw["trace"])
            keep = np.concatenate([[True], np.diff(np.maximum.accumulate(tr[:, 0])) > 0])
            lim = min(tr[:, 0].max(), self.cur.get("first_pin_dist", 9.0) - 0.03)
            self.cur["curve_x"] = [x for x in CURVE_X if x <= lim]
            self.cur["curve_y"] = [float(np.interp(x, tr[keep, 0], tr[keep, 1])) for x in self.cur["curve_x"]]
        self.cur.update(ball=self.ball_idx, pins_down=len(down), t_used=t - self.t_ball,
                        v_release=sw["vmax"] if sw else 0.0, bat_hit_standing_pin=s.standing_fouls - self.fouls0 > 0,
                        robot_pin_contacts=s.fouls - self.touch0)
        self.cur.setdefault("swung", False)
        self.results.append(self.cur)
        self.cur, self.swing = {}, None
        self.standing -= set(down)
        self.ball_idx += 1
        self.fouls0, self.touch0 = s.standing_fouls, s.fouls
        timeout = self.results[-1]["end_state"].startswith("TIMEOUT")
        if self.ball_idx >= self.max_balls or timeout or not self.standing:
            self.finished = True
            return "end"
        s.remove_pins(down)
        pins = [(x, y) for i, (x, y, _) in enumerate(s.pin_state()) if i in self.standing]
        spot = next_ball_xy(self.rng, pins, s.true_pose()[:2])
        if spot is None:
            self.finished = True
            return "end"
        s.place_ball(spot)
        self.ball0 = np.array(spot)
        self.t_ball, self.t_end_req = t, None
        return "next"

    def summary(self):
        return dict(balls=self.results, total_pins=sum(r["pins_down"] for r in self.results))
