"""Bowling planner: find ball and pins, line up, strike. No ROS imports.

Everything is in the odom frame (wheel odometry, starts at the robot's start
pose). Perception results arrive in base_footprint and are transformed with the
odom pose at the time of the image; the planner only *uses* detections while it
is standing still, so small timing errors between camera and odom don't matter.

State machine
  SCAN      rotate in 35 deg steps, stop, look; until ball and pins are seen
  GOTO_OBS  drive to an observation pose behind the ball, facing the pins
  OBSERVE   look again from close up, refine ball + pin estimates
  (ram) GOTO_STRIKE -> STRIKE: drive straight through the ball at full speed
  (ram) CHECK  re-measure the ball from the run-up start, shift the start if it is off the line
  (bat) GOTO_APPROACH -> REVERSE_IN -> SPIN: back into the strike pose, spin CCW
  DONE / FAILED
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class PlannerParams:
    mode: str = "ram"                 # ram | bat
    max_lin: float = 0.22             # TB3 Burger limits
    max_ang: float = 2.84
    nav_lin: float = 0.12             # cruise speeds while positioning
    nav_ang: float = 1.2
    scan_step_deg: float = 35.0
    settle_s: float = 0.4             # wait after stopping before trusting images
    observe_s: float = 0.8            # how long to average detections
    min_ball_obs: int = 3
    min_pin_obs: int = 3
    obs_standoff: float = 0.45        # observation pose distance behind ball (m)
    obs_side: float = 0.15            # ...and this far to the side, so the ball
                                      # doesn't hide the head pin from the camera
    pos_tol: float = 0.012            # m
    strike_pos_tol: float = 0.005     # tighter, for the ram run-up start
    yaw_tol_deg: float = 1.0
    refine_max_shift: float = 0.03    # re-plan if refined pose moves more than this
    # ram
    ram_standoff: float = 0.40        # start of the run-up, from ball centre
    ram_follow: float = 0.12          # keep driving this far past first contact point
    ram_check_tol: float = 0.008      # re-measure the ball from the run-up start; if it is
    ram_check_max: int = 2            # this far off the line, shift the start (max n times)
    front_x: float = 0.065            # front of cover from axle (sim RobotParams)
    # bat (matches the sim bat: points out of the robot's right side)
    bat_length: float = 0.25
    bat_hit_r: float = 0.21           # radius where the ball is struck
    bat_half_thick: float = 0.010
    ball_radius: float = 0.05
    bat_bias_deg: float = 4.7         # launch heading bias from sim, RETUNE on real
    bat_reverse: float = 0.35         # back into strike pose over this distance
    bat_follow_deg: float = 40.0
    aim_offset_y: float = 0.0         # aim this far left(+)/right(-) of the head pin
    head_method: str = "spread"       # spread: rack centre from all pin feet (colour camera)
                                      # front: front-most pin centre (point cloud)


@dataclass
class Estimates:
    balls: list = field(default_factory=list)
    pins: list = field(default_factory=list)

    def ball(self):
        if not self.balls:
            return None
        return np.median(np.array(self.balls), axis=0)

    def head_pin(self, from_xy, method="spread"):
        """Robust head-pin estimate from all pin foot points seen.

        Single foot points are noisy (merged blobs, partly hidden pins), but the
        rack is symmetric about the lane: take the lateral centre as the middle
        of the spread of feet (10th-90th percentile) and the depth as the
        nearest feet. Lateral error is what matters for aiming.
        """
        if not self.pins:
            return None
        P = np.array(self.pins)
        med = np.median(P, axis=0)
        keep = P[np.linalg.norm(P - med, axis=1) < 0.45]
        if len(keep) < 2:
            return None
        o = np.asarray(from_xy, float)
        u = med - o
        u /= np.linalg.norm(u) + 1e-9
        n = np.array([-u[1], u[0]])
        a = (keep - o) @ u                      # depth along ball->rack
        l = (keep - o) @ n                      # lateral
        if method == "front":
            # point-cloud pins are pin centres (not noisy feet), so simply take
            # the front-most pin: everything within 4 cm of the nearest depth
            front = a < np.percentile(a, 5) + 0.04
            return np.median(keep[front], axis=0)
        lc = 0.5 * (np.percentile(l, 10) + np.percentile(l, 90))
        depth = np.percentile(a, 5)
        return o + depth * u + lc * n


class BowlingPlanner:
    def __init__(self, p: PlannerParams | None = None):
        self.p = p or PlannerParams()
        self.state = "SCAN"
        self.est = Estimates()
        self.t_state = 0.0
        self.goal = None           # (x, y, yaw or None, reverse)
        self.phase = None
        self.scan_target = None
        self.scan_total = 0.0
        self.plan = {}
        self.log = []
        self.observing = False
        self._last_yaw = None

    # ---------------------------------------------------------------- helpers
    def _set(self, s, t):
        self.log.append((round(t, 2), s))
        self.state, self.t_state = s, t
        self.phase = None

    def _goto(self, pose, x, y, yaw, reverse=False, tol=None):
        """rotate-drive-rotate controller. Returns (v, w, done)."""
        p = self.p
        pos_tol = p.pos_tol if tol is None else tol
        px, py, pth = pose
        dx, dy = x - px, y - py
        dist = math.hypot(dx, dy)
        if self.phase is None:
            self.phase = "turn" if dist > pos_tol else "final"
        if self.phase == "turn":
            hd = math.atan2(dy, dx) + (math.pi if reverse else 0.0)
            e = wrap(hd - pth)
            if abs(e) < math.radians(2.0):
                self.phase = "drive"
                return 0.0, 0.0, False
            return 0.0, float(np.clip(2.5 * e, -p.nav_ang, p.nav_ang)), False
        if self.phase == "drive":
            hd = math.atan2(dy, dx) + (math.pi if reverse else 0.0)
            along = dx * math.cos(pth) + dy * math.sin(pth)
            if reverse:
                along = -along
            if along < pos_tol or dist < pos_tol:
                self.phase = "final"
                return 0.0, 0.0, False
            v = float(np.clip(1.5 * along, 0.02 if pos_tol < 0.01 else 0.03, p.nav_lin))
            w = float(np.clip(2.0 * wrap(hd - pth), -0.8, 0.8)) if dist > 0.05 else 0.0
            return (-v if reverse else v), w, False
        # final heading
        if yaw is None:
            return 0.0, 0.0, True
        e = wrap(yaw - pth)
        if abs(e) < math.radians(p.yaw_tol_deg):
            return 0.0, 0.0, True
        w = float(np.clip(2.5 * e, -p.nav_ang, p.nav_ang))
        if abs(w) < 0.25:
            w = math.copysign(0.25, w)       # overcome static friction
        return 0.0, w, False

    def _settled_window(self, t):
        return t - self.t_state > self.p.settle_s

    # ---------------------------------------------------------------- perception in
    def add_detections(self, t, pose, ball_base, pins_base):
        """Call for every processed image with the odom pose at image time."""
        if not self.observing or not self._settled_window(t):
            return
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        tf = lambda q: (x + c * q[0] - s * q[1], y + s * q[0] + c * q[1])
        if ball_base is not None:
            self.est.balls.append(tf(ball_base))
        for q in pins_base:
            self.est.pins.append(tf(q))

    # ---------------------------------------------------------------- plan
    def _compute_plan(self, pose):
        p = self.p
        b = self.est.ball()
        h = self.est.head_pin(b, p.head_method)
        if b is None or h is None:
            return None
        aim = np.array(h, float)
        d = aim - b
        n_ = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        aim = aim + p.aim_offset_y * n_
        d = aim - b
        yaw_d = math.atan2(d[1], d[0])
        u = np.array([math.cos(yaw_d), math.sin(yaw_d)])
        nl = np.array([-u[1], u[0]])
        obs = b - p.obs_standoff * u + p.obs_side * nl
        obs_yaw = math.atan2(*(b + 0.5 * d - obs)[::-1])   # look between ball and pins
        plan = dict(ball=b, head=np.array(h), yaw=yaw_d, obs=(obs[0], obs[1], obs_yaw))
        if p.mode == "ram":
            s = b - p.ram_standoff * u
            plan["strike_start"] = (s[0], s[1], yaw_d)
            plan["strike_dist"] = p.ram_standoff - p.front_x - p.ball_radius + p.ram_follow
        else:
            yc = yaw_d - math.radians(p.bat_bias_deg)
            R = np.array([[math.cos(yc), -math.sin(yc)], [math.sin(yc), math.cos(yc)]])
            ball_in_robot = np.array([p.bat_half_thick + p.ball_radius + 0.004, -p.bat_hit_r])
            S = b - R @ ball_in_robot
            ys = wrap(yc - math.pi)
            A = S + p.bat_reverse * np.array([math.cos(ys), math.sin(ys)])
            plan.update(yaw_contact=yc, strike=(S[0], S[1], ys), approach=(A[0], A[1], ys))
        return plan

    # ---------------------------------------------------------------- main
    def update(self, t, pose):
        """Returns (v, w) to send on cmd_vel."""
        p = self.p
        st = self.state
        if st == "SCAN":
            if self.phase is None:
                self.phase, self.observing, self.t_state = "look", True, t
            if self.phase == "look":
                if t - self.t_state > p.settle_s + p.observe_s:
                    self.observing = False
                    if (len(self.est.balls) >= p.min_ball_obs and
                            len(self.est.pins) >= p.min_pin_obs):
                        self.plan = self._compute_plan(pose) or {}
                        if self.plan:
                            self._set("GOTO_OBS", t)
                            return 0.0, 0.0
                    if self.scan_total > 2 * math.pi + 0.1:
                        self._set("FAILED", t)
                        return 0.0, 0.0
                    self.scan_target = wrap(pose[2] + math.radians(p.scan_step_deg))
                    self.phase = "turn"
                return 0.0, 0.0
            if self.phase == "turn":
                e = wrap(self.scan_target - pose[2])
                if abs(e) < math.radians(3):
                    self.scan_total += math.radians(p.scan_step_deg)
                    self.phase, self.observing, self.t_state = "look", True, t
                    return 0.0, 0.0
                return 0.0, float(np.clip(2.5 * e, -p.nav_ang, p.nav_ang))

        if st == "GOTO_OBS":
            v, w, done = self._goto(pose, *self.plan["obs"])
            if done:
                self.est = Estimates()       # fresh, close-range observations only
                self._set("OBSERVE", t)
                self.observing = True
            return v, w

        if st == "OBSERVE":
            if t - self.t_state < p.settle_s + p.observe_s:
                return 0.0, 0.0
            self.observing = False
            new = self._compute_plan(pose)
            if new is None:
                self.est = Estimates()
                self._set("SCAN", t)
                return 0.0, 0.0
            self.plan = new
            self._set("GOTO_STRIKE" if p.mode == "ram" else "GOTO_APPROACH", t)
            return 0.0, 0.0

        if st == "GOTO_STRIKE":
            v, w, done = self._goto(pose, *self.plan["strike_start"], tol=p.strike_pos_tol)
            if done:
                if self.plan.get("checks", 0) < p.ram_check_max:
                    # ramming is unforgiving: 2 cm sideways on a 10 cm ball is a
                    # ~15 deg miss. Look at the ball once more from the run-up start.
                    self.est.balls = []
                    self.observing = True
                    self._set("CHECK", t)
                else:
                    self._set("STRIKE", t)
                    self.plan["strike_from"] = pose[:2]
            return v, w

        if st == "CHECK":
            if t - self.t_state < p.settle_s + p.observe_s:
                return 0.0, 0.0
            self.observing = False
            self.plan["checks"] = self.plan.get("checks", 0) + 1
            b = self.est.ball()
            if b is not None:
                yaw = self.plan["yaw"]
                u = np.array([math.cos(yaw), math.sin(yaw)])
                nl = np.array([-u[1], u[0]])
                rel = b - np.asarray(pose[:2])
                lat = float(rel @ nl)                  # ball offset from the run-up line
                self.plan["check_lat"] = lat
                if abs(lat) > p.ram_check_tol:
                    # odometry drifted or the goto stopped short: re-anchor the plan on
                    # the new ball measurement (same aim direction) and go again
                    shift = b - np.asarray(self.plan["ball"])
                    self.plan["ball"] = b
                    self.plan["head"] = np.asarray(self.plan["head"]) + shift
                    s_ = b - p.ram_standoff * u
                    self.plan["strike_start"] = (s_[0], s_[1], yaw)
                    self._set("GOTO_STRIKE", t)
                    return 0.0, 0.0
            self._set("STRIKE", t)
            self.plan["strike_from"] = pose[:2]
            return 0.0, 0.0

        if st == "STRIKE":
            travelled = math.hypot(pose[0] - self.plan["strike_from"][0], pose[1] - self.plan["strike_from"][1])
            if travelled >= self.plan["strike_dist"]:
                self._set("DONE", t)
                return 0.0, 0.0
            w = float(np.clip(3.0 * wrap(self.plan["yaw"] - pose[2]), -0.5, 0.5))
            return p.max_lin, w

        if st == "GOTO_APPROACH":
            v, w, done = self._goto(pose, *self.plan["approach"])
            if done:
                self._set("REVERSE_IN", t)
            return v, w

        if st == "REVERSE_IN":
            v, w, done = self._goto(pose, *self.plan["strike"], reverse=True)
            if done:
                self._set("SPIN", t)
                self._last_yaw, self.plan["spun"] = pose[2], 0.0
            return v, w

        if st == "SPIN":
            self.plan["spun"] += wrap(pose[2] - self._last_yaw)
            self._last_yaw = pose[2]
            if self.plan["spun"] >= math.pi + math.radians(p.bat_follow_deg):
                self._set("DONE", t)
                return 0.0, 0.0
            return 0.0, p.max_ang

        return 0.0, 0.0
