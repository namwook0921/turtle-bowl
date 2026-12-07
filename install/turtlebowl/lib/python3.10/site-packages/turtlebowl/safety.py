"""ROS-free core of safety_node: what may reach the motors.

The bowler's command goes in, the command that is published on /cmd_vel comes out:
  1. non-finite numbers become 0
  2. e-stop latch  -> zero until resume()           (reason "estop")
  3. watchdog      -> zero if no command for `watchdog_s`   ("watchdog")
  4. scaled by `speed_scale`, then clamped to +-max_lin / +-max_ang and to the fastest a wheel may
     turn (max_wheel: |v| + |w| * half_track). When over a limit BOTH v and w are multiplied by the
     same factor, so the arc the robot drives does not change   ("clamped"). The wheel limit
     matters: the motors ignore a command over their own limit and keep the previous one.
  5. forward guard -> if v > 0 and a valid LiDAR return lies within `front_stop_m` inside
     +-`front_half_deg` of straight ahead, v := 0 and w is kept        ("front")
The LDS-01 plane is 18 cm up, so it does not see the ball or the 7-10 cm pins; anything it sees
that close in front really is a wall, a leg or a chair.
"""
import math
from dataclasses import dataclass

# worst first: what status() reports if several happened since the last report
REASONS = ("estop", "watchdog", "front", "clamped", "ok")


@dataclass
class SafetyParams:
    max_lin: float = 0.22            # m/s, TurtleBot3 Burger
    max_ang: float = 2.84            # rad/s
    max_wheel: float = 0.208         # m/s at each wheel (apple: 2.6 rad/s in place = 0.208; faster is ignored by
                                     # the motors). 0 = no wheel limit. tools/spin_probe.py measures it
    half_track: float = 0.08         # wheel separation / 2 (Burger)
    speed_scale: float = 1.0         # < 1 for slow dry-runs: multiplies the command, then it is clamped
    watchdog_s: float = 0.5
    front_stop_m: float = 0.15
    front_half_deg: float = 35.0
    range_min: float = 0.12          # LDS-01 valid range; 0.0 means "no return"
    range_max: float = 3.5
    scan_timeout_s: float = 1.0      # a scan older than this is ignored (LiDAR unplugged: do not block forever)


def _finite(x):
    x = float(x)
    return x if math.isfinite(x) else 0.0


def front_blocked(ranges, angle_min, angle_increment, p):
    """True if any valid return <= front_stop_m lies within +-front_half_deg of straight ahead.
    ranges[i] is at angle angle_min + i * angle_increment (CCW from the robot's front)."""
    half = math.radians(p.front_half_deg)
    for i, r in enumerate(ranges):
        if not (p.range_min <= r <= p.range_max):     # also rejects 0.0, inf and nan
            continue
        if r > p.front_stop_m:
            continue
        a = angle_min + i * angle_increment
        if abs(math.atan2(math.sin(a), math.cos(a))) <= half:
            return True
    return False


class Safety:
    def __init__(self, params=None, log=None):
        self.p = params or SafetyParams()
        self.log = log or (lambda s: None)
        self.cmd = (0.0, 0.0)
        self.cmd_t = None            # time of the last raw command; None = never
        self.latched = False
        self.front_hit = False
        self.scan_t = None
        self._front_logged = False
        self._seen = set()

    # ---- inputs
    def on_cmd(self, t, v, w):
        self.cmd = (_finite(v), _finite(w))
        self.cmd_t = t

    def on_scan(self, t, ranges, angle_min, angle_increment):
        self.front_hit = front_blocked(ranges, angle_min, angle_increment, self.p)
        self.scan_t = t

    def estop(self):
        if not self.latched:
            self.log("E-STOP latched: publishing zero until /bowl/resume")
        self.latched = True

    def resume(self):
        if self.latched:
            self.log("e-stop cleared")
        self.latched = False

    # ---- output
    def step(self, t):
        """(v, w, reason) to publish at time t."""
        p = self.p
        if self.latched:
            return self._out(0.0, 0.0, "estop")
        if self.cmd_t is None or t - self.cmd_t > p.watchdog_s:
            return self._out(0.0, 0.0, "watchdog")
        v, w = self.cmd[0] * p.speed_scale, self.cmd[1] * p.speed_scale
        wheel = abs(v) + abs(w) * p.half_track
        k = min(1.0,
                p.max_lin / abs(v) if v else 1.0,
                p.max_ang / abs(w) if w else 1.0,
                p.max_wheel / wheel if p.max_wheel > 0 and wheel > 0 else 1.0)
        reason = "ok"
        if k < 1.0 - 1e-9:
            v, w, reason = v * k, w * k, "clamped"
        scan_ok = self.scan_t is not None and t - self.scan_t <= p.scan_timeout_s
        if v > 0 and scan_ok and self.front_hit:
            if not self._front_logged:
                self.log(f"front guard: obstacle within {p.front_stop_m} m, forward motion zeroed")
                self._front_logged = True
            return self._out(0.0, w, "front")
        return self._out(v, w, reason)

    def _out(self, v, w, reason):
        self._seen.add(reason)
        if reason != "front":
            self._front_logged = False
        return v, w, reason

    def drain_reason(self):
        """Worst reason since the last call (so a brief intervention is not missed at 2 Hz)."""
        for r in REASONS:
            if r in self._seen:
                self._seen.clear()
                return r
        return "ok"
