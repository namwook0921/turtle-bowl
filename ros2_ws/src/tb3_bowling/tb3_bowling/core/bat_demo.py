"""Ball-only bat demo: walk up beside the ball and spin so the bat knocks it forward. No pins.

Pure Python (no ROS) so the ROS node (bat_demo_node.py) and the MuJoCo test
(tools/bat_demo_test.py) run the same code.

Bat: the printed 35 cm bat from cad/bat (branch bat-cad-and-tb3-mujoco-model). It sticks out
of the robot's RIGHT side (-y in base_footprint), tip 0.35 m from the wheel-axle centre, the
strike face is 10 mm ahead of the axle line, blade 12-52 mm off the floor. The robot spins
counter-clockwise (positive w) to strike, so the bat's front face hits the ball.

Poses are odometry (x, y, yaw), or dead reckoning from the commands when the node runs with
use_odom:=false. Ball detections are (x, y) in base_footprint at the image time.

Launch direction: "forward" = the line from where the robot stood at /bowling/start through the
ball (plus aim_deg, positive = to the left). The robot

  WAIT_BALL  stands still and takes a ball fix (ball must be in the camera view at start)
  BACKUP     reverses if the ball is so close that the bat could touch it while turning
  STAGE      turns and drives to the start of a run-in, beside and behind the ball
  OBSERVE    faces the ball from there, takes a fresh fix, re-plans
  ALIGN      turns to the run-in heading
  RUN_IN     drives straight so the bat ends up broadside just behind the ball
  LOOK       (look:=true) turns clockwise to face the ball from ~26 cm, re-measures it
  BACKSWING  turns clockwise until the bat is backswing_deg behind the ball
  SWING      spins counter-clockwise at the rate limit through the ball
  DONE / FAILED

Every turn near the ball is commanded as a signed angle on unwrapped yaw: never "the short
way", which could be through the ball.
"""
from __future__ import annotations
import math
from dataclasses import dataclass


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def unit(a):
    return (math.cos(a), math.sin(a))


@dataclass
class BatParams:
    # ---- geometry (cad/bat, MEASURE on the robot after mounting)
    bat_tip_r: float = 0.35         # wheel-axle centre to bat tip
    bat_root_r: float = 0.094       # where the blade starts (inner end)
    bat_face_x: float = 0.010       # strike face, ahead of the axle line
    hit_r: float = 0.26             # where along the bat to strike the ball (cad HIT_R)
    ball_radius: float = 0.033      # blue-taped tennis ball
    # ---- aim
    aim_deg: float = 0.0            # launch direction relative to the start line, + = left
    launch_trim_deg: float = 28.0   # CALIBRATE: sim value. Ball goes LEFT of the aim -> raise it by the miss angle
    # ---- approach
    address_gap: float = 0.03       # bat face to ball surface at the end of the run-in
    run_in: float = 0.35            # length of the straight run-in
    clear_r: float = 0.47           # keep the robot centre this far from the ball while turning on the spot
    v_travel: float = 0.15
    v_run_in: float = 0.08
    w_turn: float = 1.0
    # ---- swing
    look: bool = True               # face the ball from the stance and re-measure before swinging
    backswing_deg: float = 150.0    # bat this far behind the ball before the swing
    follow_deg: float = 60.0        # keep spinning this far past the ball
    w_backswing: float = 1.2
    w_swing: float = 2.84           # TB3 Burger firmware max
    # ---- perception / timing
    max_ball_range: float = 1.5
    see_timeout: float = 5.0        # s to wait for the ball at start
    settle: float = 0.5             # s stopped before frames are trusted
    observe_s: float = 0.8          # s of frames to average once settled
    step_timeout: float = 30.0      # s, cap on any single state


class BatStriker:
    def __init__(self, p: BatParams | None = None):
        self.p = p or BatParams()
        self.reset(0.0)

    def reset(self, t):
        self.state = "WAIT_BALL"
        self.t_state = t
        self.t_last = t
        self.dets: list[tuple[float, float, float]] = []    # (t, x_odom, y_odom)
        self.t_fresh = t + self.p.settle
        self.B = None           # ball in odom, the estimate the plan uses
        self.phi = None         # launch direction (odom)
        self.R0 = None
        self.plan = None
        self.goal = None
        self.sub = 0
        self.yaw_cum = 0.0
        self._last_yaw = None
        self._in_tol = None
        self.swing_from = None
        self.restaged = 0
        self.log: list[str] = []

    def _go(self, s, t, msg=""):
        self.log.append(f"{t:7.2f} {self.state} -> {s} {msg}".rstrip())
        self.state, self.t_state = s, t
        self.goal, self.sub, self._in_tol = None, 0, None

    # ------------------------------------------------------------ perception
    def wants_frames(self, t):
        return self.state in ("WAIT_BALL", "OBSERVE", "LOOK") and t >= self.t_fresh

    def add_ball(self, t, pose, ball_rel):
        """pose = odom (x, y, yaw) at image time t; ball_rel = (x, y) in base_footprint."""
        if pose is None or ball_rel is None or not self.wants_frames(t):
            return
        bx, by = ball_rel
        if math.hypot(bx, by) > self.p.max_ball_range or bx <= 0:
            return
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        self.dets.append((t, x + c * bx - s * by, y + s * bx + c * by))

    def _fix(self):
        if not self.dets:
            return None
        xs = sorted(d[1] for d in self.dets)
        ys = sorted(d[2] for d in self.dets)
        return (xs[len(xs) // 2], ys[len(ys) // 2])

    def _fresh(self, t):
        self.dets = []
        self.t_fresh = t + self.p.settle

    # ------------------------------------------------------------ geometry
    def make_plan(self, B):
        """Stance C, run-in heading psi and run-in start S that launch the ball along phi."""
        p = self.p
        rho = p.hit_r
        # the bat face meets the ball when the ball is asin((face+r)/rho) ahead of the bat; the
        # push is along the face normal, i.e. the robot heading at contact
        contact = math.asin((p.bat_face_x + p.ball_radius) / rho)
        ball_dir = self.phi - (math.pi / 2 - contact) - math.radians(p.launch_trim_deg)  # C -> B at contact
        C = (B[0] - rho * math.cos(ball_dir), B[1] - rho * math.sin(ball_dir))
        x_ball = p.bat_face_x + p.ball_radius + p.address_gap    # ball ahead of the axle line at the stance
        psi = ball_dir + math.acos(clip(x_ball / rho, -1, 1))
        S = (C[0] - p.run_in * math.cos(psi), C[1] - p.run_in * math.sin(psi))
        return dict(C=C, psi=psi, S=S, ball_dir=ball_dir)

    def bat_clearance(self, a, b, B, n=30):
        """Smallest distance from the ball centre to the bat while driving straight from a to b."""
        h = math.atan2(b[1] - a[1], b[0] - a[0])
        rx, ry = math.sin(h), -math.cos(h)          # robot's right
        best = 1e9
        for i in range(n + 1):
            f = i / n
            px, py = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
            # project ball onto the bat segment root..tip along the right vector
            dx, dy = B[0] - px, B[1] - py
            s = clip(dx * rx + dy * ry, self.p.bat_root_r, self.p.bat_tip_r)
            best = min(best, math.hypot(dx - s * rx, dy - s * ry))
            best = min(best, math.hypot(dx, dy) - 0.11)  # robot body
        return best

    # ------------------------------------------------------------ control helpers
    def _turn_to(self, t, goal_cum, w_max, tol_deg=1.5):
        e = goal_cum - self.yaw_cum
        if abs(e) < math.radians(tol_deg):
            if self._in_tol is None:
                self._in_tol = t
            return 0.0, t - self._in_tol > 0.25
        self._in_tol = None
        w = 2.5 * e
        if abs(w) < 0.25:
            w = math.copysign(0.25, w)
        return clip(w, -w_max, w_max), False

    def _goto(self, pose, target, v_max, tol=0.015):
        x, y, th = pose
        dx, dy = target[0] - x, target[1] - y
        d = math.hypot(dx, dy)
        if d < tol:
            return 0.0, 0.0, True
        err = wrap(math.atan2(dy, dx) - th)
        if abs(err) > math.radians(25):
            return 0.0, clip(2.5 * err, -self.p.w_turn, self.p.w_turn), False
        return min(v_max, max(0.04, 1.0 * d)) * math.cos(err), clip(2.5 * err, -0.8, 0.8), False

    def _drive_line(self, pose, end, hdg, v_max, tol=0.005):
        """Follow the line along hdg that ends at `end`, stop there (forward or back)."""
        x, y, th = pose
        ux, uy = unit(hdg)
        dx, dy = x - end[0], y - end[1]
        rem = -(dx * ux + dy * uy)
        lat = -dx * uy + dy * ux                    # + = left of the line
        if abs(rem) < tol:
            return 0.0, 0.0, True
        sgn = 1.0 if rem > 0 else -1.0
        v = sgn * min(v_max, max(0.03, 1.2 * abs(rem)))
        steer = clip(3.0 * lat, -0.25, 0.25) if abs(rem) > 0.08 else 0.0
        w = clip(2.5 * wrap(hdg - sgn * steer - th), -0.6, 0.6)
        return v, w, False

    # ------------------------------------------------------------ main
    def update(self, t, pose):
        """Returns (v, w) for cmd_vel."""
        p = self.p
        x, y, th = pose
        if self._last_yaw is not None:
            self.yaw_cum += wrap(th - self._last_yaw)
        self._last_yaw = th
        self.t_last = t
        st = self.state
        if st in ("DONE", "FAILED"):
            return 0.0, 0.0
        if st not in ("WAIT_BALL", "SWING") and t - self.t_state > p.step_timeout:
            self._go("FAILED", t, "timeout")
            return 0.0, 0.0

        if st == "WAIT_BALL":
            if t - self.t_fresh >= p.observe_s and len(self.dets) >= 3:
                self.B = self._fix()
                self.R0 = (x, y)
                self.phi = math.atan2(self.B[1] - y, self.B[0] - x) + math.radians(p.aim_deg)
                d = math.hypot(self.B[0] - x, self.B[1] - y)
                self._go("BACKUP", t, f"ball at odom ({self.B[0]:.2f}, {self.B[1]:.2f}), {d:.2f} m away, "
                                      f"launch heading {math.degrees(self.phi):.0f} deg")
            elif t - self.t_state > p.see_timeout + p.settle:
                self._go("FAILED", t, "ball not seen")
            return 0.0, 0.0

        if st == "BACKUP":
            # back straight away from the ball until turning on the spot is safe and the drive
            # to the run-in start keeps the bat off the ball
            plan = self.make_plan(self.B)
            d = math.hypot(self.B[0] - x, self.B[1] - y)
            if d >= p.clear_r and self.bat_clearance((x, y), plan["S"], self.B) > p.ball_radius + 0.03:
                self.plan = plan
                self._go("STAGE", t, f"run-in start ({plan['S'][0]:.2f}, {plan['S'][1]:.2f}), "
                                     f"stance ({plan['C'][0]:.2f}, {plan['C'][1]:.2f})")
                return 0.0, 0.0
            if d > 1.2:
                self._go("FAILED", t, "cannot find a clear path to the run-in")
                return 0.0, 0.0
            return -0.10, 0.0

        if st == "STAGE":
            v, w, done = self._goto(pose, self.plan["S"], p.v_travel)
            if done:
                self._go("OBSERVE", t)
                return 0.0, 0.0
            return v, w

        if st == "OBSERVE":
            if self.sub == 0:
                if self.goal is None:
                    self.goal = self.yaw_cum + wrap(math.atan2(self.B[1] - y, self.B[0] - x) - th)
                w, done = self._turn_to(t, self.goal, p.w_turn)
                if not done:
                    return 0.0, w
                self.sub = 1
                self._fresh(t)
                return 0.0, 0.0
            waited = t - self.t_fresh
            if waited < p.observe_s or (len(self.dets) < 3 and waited < p.observe_s + 2.0):
                return 0.0, 0.0
            if len(self.dets) >= 3:
                self.B = self._fix()
            else:
                self.log.append(f"{t:7.2f} ball not seen from the run-in start, using the first fix")
            self.plan = self.make_plan(self.B)
            S = self.plan["S"]
            off = math.hypot(S[0] - x, S[1] - y)
            if off > 0.04 and self.restaged < 2:
                self.restaged += 1
                if self.bat_clearance((x, y), S, self.B) > p.ball_radius + 0.03:
                    self._go("STAGE", t, f"ball moved {off*100:.0f} cm in the plan: re-stage")
                    return 0.0, 0.0
            self._go("ALIGN", t, f"ball ({self.B[0]:.2f}, {self.B[1]:.2f})")
            return 0.0, 0.0

        if st == "ALIGN":
            if self.goal is None:
                self.goal = self.yaw_cum + wrap(self.plan["psi"] - th)
            w, done = self._turn_to(t, self.goal, p.w_turn, tol_deg=1.0)
            if done:
                self._go("RUN_IN", t)
                return 0.0, 0.0
            return 0.0, w

        if st == "RUN_IN":
            v, w, done = self._drive_line(pose, self.plan["C"], self.plan["psi"], p.v_run_in)
            if done:
                self._go("LOOK" if p.look else "BACKSWING", t,
                         f"at stance, ball {math.hypot(self.B[0]-x, self.B[1]-y)*100:.1f} cm from centre")
                return 0.0, 0.0
            return v, w

        if st == "LOOK":
            if self.sub == 0:
                if self.goal is None:   # clockwise only: the bat moves away from the ball
                    bearing = math.atan2(self.B[1] - y, self.B[0] - x)
                    self.goal = self.yaw_cum - ((th - bearing) % (2 * math.pi))
                w, done = self._turn_to(t, self.goal, p.w_turn)
                if not done:
                    return 0.0, w
                self.sub = 1
                self._fresh(t)
                return 0.0, 0.0
            waited = t - self.t_fresh
            if waited < p.observe_s or (len(self.dets) < 2 and waited < p.observe_s + 1.0):
                return 0.0, 0.0
            if len(self.dets) >= 2:
                # Only the bearing is used: this close, the bottom of the ball is out of the image
                # and the range reads several cm long. The bearing is what the aim depends on.
                old = self.B
                rho = math.hypot(old[0] - x, old[1] - y)
                f = self._fix()
                brg = math.atan2(f[1] - y, f[0] - x)
                self.B = (x + rho * math.cos(brg), y + rho * math.sin(brg))
                self.log.append(f"{t:7.2f} look: ball bearing off the plan by "
                                f"{math.degrees(wrap(brg - math.atan2(old[1] - y, old[0] - x))):+.1f} deg, "
                                f"{rho*100:.1f} cm from centre by odometry")
            else:
                self.log.append(f"{t:7.2f} look: ball not in view (too close for the camera?), swinging on the plan")
            self._go("BACKSWING", t)
            return 0.0, 0.0

        if st == "BACKSWING":
            if self.goal is None:   # clockwise only
                bearing = math.atan2(self.B[1] - y, self.B[0] - x)
                # bat points at heading - 90; want it backswing_deg behind (clockwise of) the ball
                hdg = bearing + math.pi / 2 - math.radians(p.backswing_deg)
                self.goal = self.yaw_cum - ((th - hdg) % (2 * math.pi))
            w, done = self._turn_to(t, self.goal, p.w_backswing, tol_deg=3.0)
            if done:
                self.swing_from = self.yaw_cum
                self._go("SWING", t)
                return 0.0, p.w_swing
            return 0.0, w

        if st == "SWING":
            if self.yaw_cum - self.swing_from >= math.radians(p.backswing_deg + p.follow_deg) or t - self.t_state > 4.0:
                self._go("DONE", t, f"swung {math.degrees(self.yaw_cum - self.swing_from):.0f} deg")
                return 0.0, 0.0
            return 0.0, p.w_swing

        return 0.0, 0.0
