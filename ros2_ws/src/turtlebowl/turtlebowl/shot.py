"""Shot planning for the bat (ROS-free, numpy only): where to stand, and which way to hit.

How the bat throws (measured in sim with tools/bat_strike.py; re-measure on the robot):
the robot stands so the ball is beside it at the bat's hit radius, turns clockwise (the
backswing), then spins counter-clockwise at full rate. The bat does not so much hit the
ball as sling it: the ball rides along the strike face for about 17 cm and leaves near the
tip, skidding. While it skids it hooks to the left, like a bowling ball, then rolls
straight.

All of that is one curve, fixed in the TANGENT FRAME: origin at the ball's start, x along
the tangent (90 deg left of the line from the robot's centre to the ball), y to the left.
The curve depends a little on how far out on the bat the ball is, and not on the robot's
heading. So the throw is decided by WHERE THE ROBOT'S CENTRE IS relative to the ball:
aiming is positioning the centre.

The planner tries launch directions, predicts each one with a small 2-D model (ball as a
disc that slows down on the carpet and bounces off pins; a struck pin falls away from the
ball and takes down what lies under it), averages over the aim error, and keeps the best
direction whose stance keeps the bat clear of every standing pin.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def unit(a):
    return np.array([math.cos(a), math.sin(a)])


def left(a):
    return np.array([-math.sin(a), math.cos(a)])


@dataclass
class StrikeModel:
    """Launch table (config/strike_<ball>.json). rho = distance robot centre -> ball."""
    rho: list = field(default_factory=lambda: [0.226, 0.246, 0.265, 0.285])
    x: list = field(default_factory=lambda: [0.04, 0.2, 0.32, 0.6, 1.0])        # along the tangent (m)
    y: list = field(default_factory=lambda: [0.0, 0.006, 0.015, 0.041, 0.085,   # lateral offset at each x,
                                             0.0, 0.007, 0.019, 0.052, 0.105,   # one row per rho, flattened
                                             0.0, 0.009, 0.023, 0.062, 0.120,
                                             0.0, 0.010, 0.025, 0.067, 0.130])
    v_release: list = field(default_factory=lambda: [0.79, 0.85, 0.90, 0.95])
    d_release: float = 0.17        # how far the ball has travelled when it leaves the bat
    rho_nominal: float = 0.265     # where the planner puts the ball
    dir_sd_deg: float = 1.2        # swing-to-swing scatter of the path, as an angle

    def curve(self, rho):
        Y = np.asarray(self.y, float).reshape(len(self.rho), len(self.x))
        return np.array([np.interp(rho, self.rho, Y[:, k]) for k in range(len(self.x))])

    def lateral(self, rho, d):
        """How far left of the tangent the ball is after `d` along it (beyond the table: straight on)."""
        ys = self.curve(rho)
        if d <= self.x[-1]:
            return float(np.interp(d, [0.0] + list(self.x), [0.0] + list(ys)))
        return float(ys[-1] + (ys[-1] - ys[-2]) / (self.x[-1] - self.x[-2]) * (d - self.x[-1]))

    def slope(self, rho, d, h=0.03):
        return (self.lateral(rho, d + h) - self.lateral(rho, max(d - h, 0.0))) / (d + h - max(d - h, 0.0))

    def speed(self, rho):
        return float(np.interp(rho, self.rho, self.v_release))

    @property
    def rho_range(self):
        return self.rho[0], self.rho[-1]


def tangent_of(C, B):
    return math.atan2(B[1] - C[1], B[0] - C[0]) + math.pi / 2


def path_point(C, B, sm: StrikeModel, d):
    """Where the ball is predicted to be after `d` along the tangent."""
    C, B = np.asarray(C, float), np.asarray(B, float)
    tg = tangent_of(C, B)
    return B + d * unit(tg) + sm.lateral(float(np.linalg.norm(B - C)), d) * left(tg)


def path_line(C, B, sm: StrikeModel, d):
    """The predicted path near distance `d`, as a straight line: (origin, angle, release speed).
    The origin is `d` back along the line, so distances along it match distances travelled."""
    C, B = np.asarray(C, float), np.asarray(B, float)
    rho = float(np.linalg.norm(B - C))
    th = tangent_of(C, B) + math.atan(sm.slope(rho, d))
    return path_point(C, B, sm, d) - d * unit(th), th, sm.speed(rho)


def stance_for(B, A, sm: StrikeModel, rho=None):
    """Robot centre from which the ball at B is thrown through the point A: (centre, tangent)."""
    B, A = np.asarray(B, float), np.asarray(A, float)
    rho = rho or sm.rho_nominal
    L = float(np.linalg.norm(A - B))
    x = L
    for _ in range(4):                         # the point of the curve that is L from the start
        x = math.sqrt(max(L * L - sm.lateral(rho, x) ** 2, 1e-6))
    tg = math.atan2(A[1] - B[1], A[0] - B[0]) - math.atan2(sm.lateral(rho, x), x)
    return B - rho * unit(tg - math.pi / 2), tg


def address_heading(C, B, x_ball):
    """Heading that puts the ball `x_ball` ahead of the axle line on the robot's right:
    x_ball = strike face + ball radius + the gap to leave before the swing."""
    C, B = np.asarray(C, float), np.asarray(B, float)
    rho = float(np.linalg.norm(B - C))
    phi = math.atan2(B[1] - C[1], B[0] - C[0])
    return wrap(phi + math.pi / 2 - math.asin(min(1.0, x_ball / rho)))


def miss_distance(C, B, A, sm: StrikeModel):
    """How far to the left of A the predicted path passes (m)."""
    C, B, A = np.asarray(C, float), np.asarray(B, float), np.asarray(A, float)
    tg = tangent_of(C, B)
    ax, ay = float((A - B) @ unit(tg)), float((A - B) @ left(tg))
    return sm.lateral(float(np.linalg.norm(B - C)), ax) - ay


# ----------------------------------------------------------------------------- outcome model
@dataclass
class ThrowModel:
    ball_radius: float = 0.0325
    ball_mass: float = 0.050
    ball_k: float = 2 / 3          # moment of inertia factor: 2/5 solid, 2/3 hollow
    pin_radius: float = 0.012      # of the pin at the height of the ball's centre
    pin_mass: float = 0.0105
    pin_height: float = 0.095
    pin_top_radius: float = 0.015
    crr: float = 0.05              # carpet rolling resistance. UNMEASURED: fit from a few rolls
    restitution: float = 0.5
    v_min: float = 0.12            # slower than this the ball no longer tips a pin
    p_domino: float = 0.6          # chance that a falling pin takes down a pin it lands on


def roll_decel(tm: ThrowModel):
    return tm.crr * 9.81 / (1 + tm.ball_k)


def predict_throw(o, th, v0, d_release, pins, tm: ThrowModel):
    """Probability that each pin goes down for one throw: ball leaves `o` along `th`,
    reaching speed v0 after d_release. pins: (n, 2). Returns array (n,)."""
    P = np.asarray(pins, float).reshape(-1, 2)
    n = len(P)
    down = np.zeros(n)
    if n == 0:
        return down
    pos, u, v2 = np.asarray(o, float), unit(th), v0 * v0
    a = roll_decel(tm)
    R = tm.ball_radius + tm.pin_radius
    free = d_release                      # the ball is still being pushed over this distance
    hit = np.zeros(n, bool)
    falls = []                            # (pin, direction it falls in, probability)
    for _ in range(n):
        rel = P - pos
        along = rel @ u
        lat = rel[:, 0] * -u[1] + rel[:, 1] * u[0]
        cand = [(along[i] - math.sqrt(max(R * R - lat[i] ** 2, 0.0)), i) for i in range(n)
                if not hit[i] and abs(lat[i]) < R and along[i] > 0]
        if not cand:
            break
        d, i = min(cand)
        d = max(d, 0.0)
        v2 -= 2 * a * max(0.0, d - free)
        free = max(0.0, free - d)
        if v2 <= tm.v_min ** 2:
            break
        hit[i] = True
        pos = pos + u * d
        nrm = P[i] - pos
        nrm /= np.linalg.norm(nrm) + 1e-12
        vel = u * math.sqrt(v2)
        vn = float(vel @ nrm)
        down[i] = 1.0
        falls.append((i, nrm, 1.0))
        vel = vel - (1 + tm.restitution) * tm.pin_mass / (tm.ball_mass + tm.pin_mass) * vn * nrm
        v2 = float(vel @ vel)
        if v2 <= tm.v_min ** 2:
            break
        u = vel / math.sqrt(v2)
    # dominoes: a pin falling along `dirn` lands on pins within its length
    reach, half = tm.pin_height * 0.95, tm.pin_top_radius * 2 + 0.004
    for _ in range(3):
        nxt = []
        for i, dirn, p in falls:
            rel = P - P[i]
            along = rel @ dirn
            lat = np.abs(rel[:, 0] * -dirn[1] + rel[:, 1] * dirn[0])
            for j in range(n):
                if j != i and not hit[j] and 0.01 < along[j] < reach and lat[j] < half:
                    pj = p * tm.p_domino
                    if pj > 0.05:
                        new = 1 - (1 - down[j]) * (1 - pj)
                        if new > down[j] + 1e-9:
                            down[j] = new
                            nxt.append((j, rel[j] / (np.linalg.norm(rel[j]) + 1e-12), pj))
        falls = nxt
        if not falls:
            break
    return down


_GH = [(-2.02, 0.02), (-1.35, 0.11), (-0.68, 0.24), (0.0, 0.26), (0.68, 0.24), (1.35, 0.11), (2.02, 0.02)]


def expected_pins(o, th, v0, d_release, pins, tm: ThrowModel, sd_deg: float):
    """Expected pins down, averaged over the launch-direction scatter."""
    return float(sum(w * predict_throw(o, th + math.radians(sd_deg) * z, v0, d_release, pins, tm).sum()
                     for z, w in _GH))


# ----------------------------------------------------------------------------- the planner
@dataclass
class Shot:
    tangent: float        # direction of the tangent at the ball: fixes the stance
    theta: float          # direction of the ball's path where it reaches the first pin
    aim: tuple            # the point of the path at the first pin's distance
    centre: tuple         # where the robot's centre must be
    heading: float        # heading at the address (ball just ahead of the bat)
    stage: tuple          # where the straight run-in to the centre starts
    expected: float
    first_pin_dist: float


@dataclass
class Clearances:
    sweep_r: float = 0.351         # radius the bat tip sweeps
    pin_radius: float = 0.013
    margin: float = 0.015
    robot_half_width: float = 0.095
    run_in: float = 0.75           # length of the straight run-in to the stance
    bat_root_r: float = 0.094
    x_ball: float = 0.0625         # ball centre ahead of the axle line at the address
    obstacle_margin: float = 0.08  # extra room to walls and furniture (LiDAR points)


def _clear_of(P, C, S, heading, keep, pad, cl: Clearances):
    """Points P are outside the swing circle at C, the turning circle at S and the strip
    the robot and its bat sweep on the straight run-in from S to C."""
    if np.min(np.linalg.norm(P - C, axis=1)) < keep or np.min(np.linalg.norm(P - S, axis=1)) < keep:
        return False
    rel = P - S
    x, y = rel @ unit(heading), rel @ left(heading)
    in_strip = (x > -0.1) & (x < cl.run_in + 0.05) & (y < cl.robot_half_width + pad) & (y > -(cl.sweep_r + pad))
    return not bool(in_strip.any())


def stance_clear(C, heading, pins, cl: Clearances, obstacles=None, start=None):
    """True if the bat can swing at C, and the robot can run in to C along `heading`,
    without the bat or the robot touching a pin where it stands.
    obstacles: other things in the way (LiDAR returns: walls, furniture, legs), (n, 2).
    start: where the robot is now; the straight line from there to the run-in start must
    also be clear of obstacles (those right next to the robot are ignored: it is there)."""
    C = np.asarray(C, float)
    S = C - cl.run_in * unit(heading)
    P = np.asarray(pins, float).reshape(-1, 2)
    if len(P) and not _clear_of(P, C, S, heading, cl.sweep_r + cl.pin_radius + cl.margin, cl.pin_radius + cl.margin, cl):
        return False
    if obstacles is not None and len(obstacles):
        O = np.asarray(obstacles, float).reshape(-1, 2)
        keep = cl.sweep_r + cl.obstacle_margin
        if not _clear_of(O, C, S, heading, keep, cl.obstacle_margin, cl):
            return False
        if start is not None:
            A = np.asarray(start, float)
            O2 = O[np.linalg.norm(O - A, axis=1) > keep + 0.1]
            if len(O2):
                d = S - A
                t = np.clip(((O2 - A) @ d) / (d @ d + 1e-12), 0.0, 1.0)
                if np.min(np.linalg.norm(O2 - (A + t[:, None] * d), axis=1)) < keep:
                    return False
    return True


def plan_shot(ball, pins, sm: StrikeModel, tm: ThrowModel, cl: Clearances | None = None, weights=None,
              step_deg: float = 0.5, strategy: str = "expected", obstacles=None, start=None):
    """Best throw for the ball at `ball` against standing pins `pins`.
    weights: optional per-pin weight (e.g. 0.5 for a pin that may already be down).
    obstacles, start: see stance_clear.
    strategy: 'expected' (the model), or the two baselines 'nearest' (aim at the nearest
    pin) and 'centroid' (aim at the middle of what is left). Returns a Shot or None."""
    cl = cl or Clearances()
    B = np.asarray(ball, float)
    P = np.asarray(pins, float).reshape(-1, 2)
    if len(P) == 0:
        return None
    w = np.ones(len(P)) if weights is None else np.asarray(weights, float)
    rho = sm.rho_nominal
    if strategy in ("nearest", "centroid"):
        T = P[int(np.argmin(np.linalg.norm(P - B, axis=1)))] if strategy == "nearest" else P.mean(0)
        tangents = [stance_for(B, T, sm)[1]]
    else:
        ang = np.arctan2(P[:, 1] - B[1], P[:, 0] - B[0])
        mid = math.atan2(np.sin(ang).mean(), np.cos(ang).mean())
        rel = np.array([wrap(a - mid) for a in ang])
        pad = math.radians(8.0)
        tangents = list(mid + np.arange(rel.min() - 2 * pad, rel.max() + pad, math.radians(step_deg)))
    v0 = sm.speed(rho)
    a = roll_decel(tm)
    R = tm.ball_radius + tm.pin_radius
    best = None
    for tg in tangents:
        C = B - rho * unit(tg - math.pi / 2)
        px, py = (P - B) @ unit(tg), (P - B) @ left(tg)
        on = (px > 0.05) & (np.abs(py - np.array([sm.lateral(rho, max(x, 0.0)) for x in px])) < R + 0.02)
        if not on.any():
            if strategy == "expected":
                continue
            on = px > 0.05
            if not on.any():
                continue
        d1 = float(px[on].min())
        A = path_point(C, B, sm, d1)
        psi = address_heading(C, B, cl.x_ball)
        if not stance_clear(C, psi, P, cl, obstacles, start):
            continue
        o, th, _ = path_line(C, B, sm, d1)
        if strategy == "expected":
            score = float(sum(wk * predict_throw(o, th + math.radians(sm.dir_sd_deg) * z, v0, sm.d_release, P, tm) @ w
                              for z, wk in _GH))
            if v0 * v0 - 2 * a * max(0.0, d1 - sm.d_release) <= tm.v_min ** 2:
                score = 0.0
        else:
            score = 1.0
        if best is None or score > best.expected + 1e-9:
            S = C - cl.run_in * unit(psi)
            best = Shot(tangent=float(tg), theta=float(th), aim=(float(A[0]), float(A[1])),
                        centre=(float(C[0]), float(C[1])), heading=float(psi), stage=(float(S[0]), float(S[1])),
                        expected=score, first_pin_dist=d1)
    return best
