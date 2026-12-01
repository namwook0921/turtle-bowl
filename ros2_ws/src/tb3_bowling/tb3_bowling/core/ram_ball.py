"""Ball-only ram: face the ball, drive straight through it, stop. No pins needed.

Pure Python (no ROS) so the ROS node and the MuJoCo test run the same code.
Poses are odometry (x, y, yaw); ball detections are in the robot frame
(base_footprint) at the image time, converted to the odom frame here.

States: WAIT_BALL -> TURN -> SETTLE -> RAM -> DONE   (FAILED on timeouts)
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clip(x, lo, hi):
    return max(lo, min(hi, x))


@dataclass
class RamParams:
    ram_speed: float = 0.15        # m/s forward while ramming (TB3 Burger max 0.22)
    ram_accel: float = 0.4         # m/s^2 ramp-up, so the wheels don't slip
    overshoot: float = 0.20        # m to keep driving past the ball centre
    max_distance: float = 1.0      # m, hard cap on the ram drive
    ram_timeout: float = 8.0       # s, hard cap on the ram drive
    turn_speed: float = 0.8        # rad/s max while turning to face the ball
    turn_min_speed: float = 0.15   # rad/s, beats the wheel deadband for small corrections
    turn_kp: float = 2.0
    heading_tol_deg: float = 2.5   # face the ball within this before ramming
    turn_timeout: float = 15.0     # s
    settle_time: float = 0.4       # s stopped after turning, to get a fresh ball fix
    see_timeout: float = 5.0       # s to wait for the ball after start
    max_ball_range: float = 1.5    # m, ignore detections further than this
    steer_kp: float = 1.5          # heading correction while ramming
    steer_max: float = 0.4         # rad/s
    steer_until: float = 0.20      # m: stop steering / updating the target when the ball is this close
    fix_window: float = 0.6        # s of detections used for the ball fix (median)


class BallRammer:
    def __init__(self, p: RamParams | None = None):
        self.p = p or RamParams()
        self.reset(0.0)

    def reset(self, t):
        self.state = "WAIT_BALL"
        self.t_state = t
        self.t_start = t
        self.dets: list[tuple[float, float, float]] = []   # (t, x_odom, y_odom)
        self.target = None
        self.frozen = False
        self.ram_start = None
        self.ram_goal = None
        self.v_cmd = 0.0
        self.t_last = t
        self.log: list[str] = []

    def _go(self, s, t, msg=""):
        self.log.append(f"{t:7.2f} {self.state} -> {s} {msg}".rstrip())
        self.state, self.t_state = s, t

    # ------------------------------------------------------------ perception
    def add_ball(self, t, pose, ball_rel):
        """pose = odom (x, y, yaw) at image time t; ball_rel = (x, y) in base_footprint."""
        if pose is None or ball_rel is None or self.frozen:
            return
        bx, by = ball_rel
        if math.hypot(bx, by) > self.p.max_ball_range or bx <= 0:
            return
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        self.dets.append((t, x + c * bx - s * by, y + s * bx + c * by))
        self.dets = [d for d in self.dets if t - d[0] <= self.p.fix_window]
        xs = sorted(d[1] for d in self.dets)
        ys = sorted(d[2] for d in self.dets)
        self.target = (xs[len(xs) // 2], ys[len(ys) // 2])

    def _fresh_fix(self, since):
        return any(d[0] >= since for d in self.dets)

    # ------------------------------------------------------------ control
    def update(self, t, pose):
        """Returns (v, w) for cmd_vel."""
        p = self.p
        x, y, th = pose
        dt = clip(t - self.t_last, 0.0, 0.1)
        self.t_last = t
        if self.state in ("DONE", "FAILED"):
            return 0.0, 0.0
        if self.state == "WAIT_BALL":
            if self.target is not None:
                self._go("TURN", t, f"ball at odom ({self.target[0]:.2f}, {self.target[1]:.2f})")
            elif t - self.t_state > p.see_timeout:
                self._go("FAILED", t, "ball not seen")
            return 0.0, 0.0
        dx, dy = self.target[0] - x, self.target[1] - y
        dist = math.hypot(dx, dy)
        err = wrap(math.atan2(dy, dx) - th)
        if self.state == "TURN":
            if abs(err) < math.radians(p.heading_tol_deg):
                self._go("SETTLE", t, f"err {math.degrees(err):.1f} deg")
                self.dets = []          # need a fix taken while stopped
                return 0.0, 0.0
            if t - self.t_state > p.turn_timeout:
                self._go("FAILED", t, "turn timeout")
                return 0.0, 0.0
            w = clip(p.turn_kp * err, -p.turn_speed, p.turn_speed)
            if abs(w) < p.turn_min_speed:
                w = math.copysign(p.turn_min_speed, err)
            return 0.0, w
        if self.state == "SETTLE":
            if t - self.t_state < p.settle_time:
                return 0.0, 0.0
            if not self._fresh_fix(self.t_state + 0.1):
                if t - self.t_state > p.settle_time + p.see_timeout:
                    self._go("FAILED", t, "lost the ball after turning")
                return 0.0, 0.0
            if abs(err) > math.radians(p.heading_tol_deg) * 1.5:
                self._go("TURN", t, f"re-aim, err {math.degrees(err):.1f} deg")
                return 0.0, 0.0
            self.ram_start = (x, y)
            self.ram_goal = min(p.max_distance, dist + p.overshoot)
            self.v_cmd = 0.0
            self._go("RAM", t, f"ball {dist:.2f} m ahead, drive {self.ram_goal:.2f} m")
            # fall through to RAM
        if self.state == "RAM":
            travelled = math.hypot(x - self.ram_start[0], y - self.ram_start[1])
            if travelled >= self.ram_goal:
                self._go("DONE", t, f"drove {travelled:.2f} m")
                return 0.0, 0.0
            if t - self.t_state > p.ram_timeout:
                self._go("DONE", t, f"ram timeout after {travelled:.2f} m")
                return 0.0, 0.0
            self.v_cmd = min(p.ram_speed, self.v_cmd + p.ram_accel * dt)
            w = 0.0
            if dist > p.steer_until and not self.frozen:
                w = clip(p.steer_kp * err, -p.steer_max, p.steer_max)
            else:
                self.frozen = True     # ball is under the bumper now: drive straight
            return self.v_cmd, w
        return 0.0, 0.0
