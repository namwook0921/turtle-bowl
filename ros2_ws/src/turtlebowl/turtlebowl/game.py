"""TurtleBowl game logic, ROS-free: a state machine that turns odometry + perception into
(v, w) commands. The ROS node (bowler_node.py) only feeds it and publishes its output.

Strategy (no lane, robot starts anywhere in a ~2x2 m patch, the ball and the rack are
placed somewhere in it):
  SEARCH   turn in place in steps, stopping to look (frames arrive late over Wi-Fi),
           until the ball and at least 3 pins have been seen; if a full turn is not
           enough, drive a bit and look again.
  STAGE    drive to a point behind the ball on the line rack -> ball, going around the
           ball and the rack, then face the ball. (Turning in place with the ball in the
           U throws it out: tested in sim, so the robot lines up BEFORE capturing.)
  APPROACH drive into the ball so it lands in the U.
  PUSH     push the ball toward the target pin, steering gently (|w| <= 0.5 rad/s keeps
           the ball in the U), and stop when the ball is `release_gap` short of the pin;
           the ball rolls on by itself.
  BACKOFF  reverse a little, then wait for the next ball (a person puts it down and
           presses "next"; in sim the referee does).
All positions are kept in the odom frame. Detections are moved into odom with the robot
pose AT THE IMAGE TIMESTAMP, so late frames do not smear the estimates.
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass

import numpy as np


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class GameParams:
    # geometry (MEASURE on the robot): ball centre when it sits in the U, in base_footprint
    ball_x_in_u: float = 0.0806
    u_y: float = 0.045
    ball_radius: float = 0.0286
    pin_radius: float = 0.020
    # behaviour
    release_gap: float = 0.025         # ball surface -> pin surface when the robot stops
    stop_latency: float = 0.09         # s from deciding to stop until the wheels stop (Wi-Fi + motor); lead the stop by v * this
    stop_bias: float = 0.015           # close-range overestimate of the pin distance, measured in sim; RE-MEASURE on the robot
    v_push: float = 0.22
    v_approach: float = 0.12
    v_travel: float = 0.20
    w_turn: float = 1.2
    scan_step_deg: float = 30.0
    dwell: float = 0.7                 # s to wait after stopping before trusting frames
    stage_dist: float = 0.25           # ball centre -> ball-in-U point at the staging pose
    avoid_ball: float = 0.16
    avoid_rack: float = 0.28
    min_pins: int = 3
    max_balls: int = 2
    push_w_max: float = 0.5
    freeze_target_dist: float = 0.30   # stop updating the target from vision when closer than this
    approach_min_x: float = 0.0        # steer onto the ball as if it were at least this far ahead (the side
                                       # carriage catches the ball beside the robot, where bx goes to zero)


class Track:
    """Robust position estimate from repeated observations (odom frame)."""

    def __init__(self, gate=0.25, horizon=3.0):
        self.obs = deque(maxlen=40)
        self.gate = gate
        self.horizon = horizon

    def add(self, t, xy, weight=1.0, rng=1.0):
        if self.obs:
            m = self.mean()
            if math.dist(m, xy) > self.gate and len(self.obs) >= 3:
                # disagrees with the current estimate: trust it only if seen from much closer
                # (a wrong early track must not lock the real ball out), or if the track is stale
                closest = min(o[4] for o in self.obs)
                if rng > 0.7 * closest and t - self.obs[-1][0] < self.horizon:
                    return False
                self.obs.clear()
        self.obs.append((t, xy[0], xy[1], weight, rng))
        return True

    def mean(self):
        a = np.array([(o[1], o[2], o[3]) for o in self.obs])
        w = a[:, 2]
        return (float(np.median(a[:, 0])) if len(a) < 4 else float((a[:, 0] * w).sum() / w.sum()),
                float(np.median(a[:, 1])) if len(a) < 4 else float((a[:, 1] * w).sum() / w.sum()))

    @property
    def n(self):
        return len(self.obs)

    def last_t(self):
        return self.obs[-1][0] if self.obs else -1e9

    def clear(self):
        self.obs.clear()


class PinMap:
    """Cluster pin sightings (odom frame). Far sightings (> ~1.5 m) are noisy (tens of cm),
    so each cluster remembers the closest range it was seen from, and the planner prefers
    clusters that were seen up close and recently."""

    def __init__(self, merge=0.045):
        self.pins = []      # [sum_x, sum_y, sum_w, n, last_t, min_range]
        self.merge = merge

    def add(self, t, xy, w=1.0, rng=1.0):
        best, bd = None, self.merge + (0.04 if rng > 1.5 else 0.0)
        for p in self.pins:
            d = math.dist((p[0] / p[2], p[1] / p[2]), xy)
            if d < bd:
                best, bd = p, d
        if best is None:
            self.pins.append([xy[0] * w, xy[1] * w, w, 1, t, rng])
        else:
            best[0] += xy[0] * w
            best[1] += xy[1] * w
            best[2] += w
            best[3] += 1
            best[4] = t
            best[5] = min(best[5], rng)

    def confirmed(self, min_n=2, max_range=None, since=None):
        return [(p[0] / p[2], p[1] / p[2]) for p in self.pins if p[3] >= min_n
                and (max_range is None or p[5] <= max_range) and (since is None or p[4] >= since)]

    def clear(self):
        self.pins = []


class Game:
    def __init__(self, p: GameParams, log=print):
        self.p = p
        self.log = log
        self.state = "SEARCH"
        self.t_state = 0.0
        self.ball = Track()
        self.pins = PinMap()
        self.poses = deque(maxlen=600)      # (t, x, y, yaw)
        self.ball_count = 0
        self.scan_turned = 0.0
        self.scan_phase = "turn"
        self.scan_start_yaw = None
        self.scan_t = 0.0
        self.explore_n = 0
        self.waypoints = []
        self.target = None
        self.goal_heading = None
        self.backoff_start = None
        self.release_info = None
        self.done = False
        self.events = []
        self.next_requested = False
        self.t = 0.0
        self.live_pins = (-1e9, [])
        self.last_live_used = -1e9
        self.t_next_req = -1e9
        self.retries = 0

    # ------------------------------------------------------------------ inputs
    def on_odom(self, t, x, y, yaw):
        self.poses.append((t, x, y, yaw))
        self.t = t

    def pose_at(self, t):
        if not self.poses:
            return None
        ts = [q[0] for q in self.poses]
        i = bisect.bisect_left(ts, t)
        if i <= 0:
            return self.poses[0][1:]
        if i >= len(ts):
            return self.poses[-1][1:]
        a, b = self.poses[i - 1], self.poses[i]
        f = (t - a[0]) / max(b[0] - a[0], 1e-9)
        return (a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * wrap(b[3] - a[3]))

    def on_detections(self, stamp, det):
        if stamp < self.t_next_req + 0.2:
            return      # captured before the ball was moved for the next throw (late frames)
        pose = self.pose_at(stamp)
        if pose is None:
            return
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        to_odom = lambda bx, by: (x + c * bx - s * by, y + s * bx + c * by)
        b = det.get("ball")
        if b is not None and self.state not in ("PUSH", "RELEASED", "BACKOFF", "RETRY_BACK"):
            w = 1.0 / (0.15 + b["range"]) ** 2
            self.ball.add(stamp, to_odom(b["x"], b["y"]), w, b["range"])
        live = []
        for pdet in det.get("pins", []):
            if pdet["range"] < 2.8:
                w = 1.0 / (0.2 + pdet["range"]) ** 2
                q = to_odom(pdet["x"], pdet["y"])
                self.pins.add(stamp, q, w, pdet["range"])
                live.append((q, pdet["range"], pdet.get("how", "foot")))
        self.live_pins = (stamp, live)

    def request_next(self):
        self.next_requested = True
        self.t_next_req = self.t

    # ------------------------------------------------------------------ helpers
    def _set(self, st):
        if st != self.state:
            self.log(f"[{self.t:7.2f}] {self.state} -> {st}")
            self.events.append((self.t, st))
        self.state, self.t_state = st, self.t

    def _pose(self):
        return self.poses[-1][1:] if self.poses else (0.0, 0.0, 0.0)

    def _target_pin(self, fresh_since=None):
        pins = self.pins.confirmed()
        # ball 2 may face only one or two standing pins
        need = self.p.min_pins if self.ball_count == 0 else 1
        if len(pins) < need or self.ball.n < 2:
            return None
        near = self.pins.confirmed(max_range=1.5)
        if len(near) >= 2:
            pins = near
        if fresh_since is not None:
            fresh = self.pins.confirmed(min_n=1, max_range=1.6, since=fresh_since)
            if len(fresh) >= 2:
                pins = fresh
        B = self.ball.mean()
        # aim at the pin nearest the ball: the "front" of the rack as seen from the ball
        return min(pins, key=lambda q: math.dist(q, B))

    def _rack_centroid(self):
        pins = self.pins.confirmed()
        return tuple(np.mean(pins, 0)) if pins else None

    def _staging_pose(self, T=None):
        B = self.ball.mean()
        T = T or self._target_pin()
        a = np.array(T) - np.array(B)
        a /= np.linalg.norm(a)
        n = np.array([-a[1], a[0]])
        # robot pose such that the U's ball point sits stage_dist behind the ball on the line
        R = np.array(B) - a * (self.p.stage_dist + self.p.ball_x_in_u) - n * self.p.u_y
        return R, math.atan2(a[1], a[0])

    def _plan_path(self, start, goal):
        """Straight line unless it passes the ball or the rack: then via a side point."""
        obstacles = [(self.ball.mean(), self.p.avoid_ball)]
        c = self._rack_centroid()
        if c is not None:
            obstacles.append((c, self.p.avoid_rack))
        pts = [np.array(start), np.array(goal)]
        for _ in range(3):
            changed = False
            for i in range(len(pts) - 1):
                for (o, r) in obstacles:
                    q = _closest_on_segment(pts[i], pts[i + 1], np.array(o))
                    if np.linalg.norm(q - o) < r and np.linalg.norm(pts[i + 1] - o) > r * 0.9:
                        d = pts[i + 1] - pts[i]
                        nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
                        side = 1 if np.dot(q - o, nrm) >= 0 else -1
                        wp = np.array(o) + nrm * side * (r + 0.08)
                        pts.insert(i + 1, wp)
                        changed = True
                        break
                if changed:
                    break
            if not changed:
                break
        return [tuple(p) for p in pts[1:]]

    # ------------------------------------------------------------------ main tick
    def tick(self, t):
        """Returns (v, w). Call at ~20 Hz."""
        self.t = t
        p = self.p
        x, y, yaw = self._pose()
        st = self.state

        if st == "SEARCH":
            if self._target_pin() is not None and self.ball.n >= 3:
                self._set("PLAN")
                return 0.0, 0.0
            if self.scan_start_yaw is None:
                self.scan_start_yaw, self.scan_phase, self.scan_t = yaw, "dwell", t
                self.scan_turned = 0.0
            if self.scan_phase == "dwell":
                if t - self.scan_t > p.dwell:
                    if self.scan_turned >= 2 * math.pi + 0.1:
                        self.scan_start_yaw = None
                        self._set("EXPLORE")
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
            # drive ~0.4 m toward the ball if known, else toward the pins, else straight ahead
            if self.explore_n >= 4:
                self._set("FAILED")
                return 0.0, 0.0
            if not self.waypoints:
                if self.ball.n:
                    goal = np.array(self.ball.mean())
                elif self._rack_centroid() is not None:
                    goal = np.array(self._rack_centroid())
                else:
                    goal = np.array([x + math.cos(yaw), y + math.sin(yaw)])
                d = goal - np.array([x, y])
                dist = min(0.4, max(0.0, np.linalg.norm(d) - 0.35))
                if dist < 0.05:
                    d = np.array([math.cos(yaw + 2.0), math.sin(yaw + 2.0)])
                    dist = 0.4
                self.waypoints = [tuple(np.array([x, y]) + d / np.linalg.norm(d) * dist)]
                self.explore_n += 1
            v, w, arrived = self._goto(self.waypoints[0], p.v_travel)
            if arrived:
                self.waypoints = []
                self._set("SEARCH")
                return 0.0, 0.0
            return v, w

        if st == "PLAN":
            R, h = self._staging_pose(self._target_pin(fresh_since=t - 3.0))
            self.waypoints = self._plan_path((x, y), tuple(R))
            self.goal_heading = h
            self._set("STAGE")
            return 0.0, 0.0

        if st == "STAGE":
            if self.waypoints:
                v, w, arrived = self._goto(self.waypoints[0], p.v_travel)
                if t - getattr(self, "_dbg_t", -9) > 1.0:
                    self._dbg_t = t
                    self.log(f"[{t:7.2f}] stage: pose ({x:.3f},{y:.3f},{math.degrees(yaw):.0f}) wp {tuple(round(c, 3) for c in self.waypoints[0])} "
                             f"n_wp {len(self.waypoints)} cmd ({v:.2f},{w:.2f}) n_poses {len(self.poses)} last_pose_t {self.poses[-1][0]:.2f}")
                if arrived:
                    self.waypoints.pop(0)
                return v, w
            if t - self.t_state > 60:
                self._set("FAILED")
                return 0.0, 0.0
            err = wrap(self.goal_heading - yaw)
            if abs(err) > math.radians(1.5):
                w = 2.5 * err if abs(err) > 0.15 else math.copysign(max(0.25, 2.5 * abs(err)), err)
                return 0.0, float(np.clip(w, -p.w_turn, p.w_turn))
            self._set("CHECK")
            return 0.0, 0.0

        if st == "CHECK":
            # look again from close by (fresh frames of ball and pins), then re-stage if far off
            if t - self.t_state < p.dwell + 0.3:
                return 0.0, 0.0
            T = self._target_pin(fresh_since=self.t_state)
            if T is None:
                # ball or pins are no longer known (a track was reset by a sighting that
                # disagreed with it): look again instead of planning with nothing
                self.scan_start_yaw = None
                self._set("SEARCH")
                return 0.0, 0.0
            R, h = self._staging_pose(T)
            lat = np.dot(np.array([x, y]) - R, np.array([-math.sin(h), math.cos(h)]))
            herr = abs(wrap(h - yaw))
            if (abs(lat) > 0.025 or herr > math.radians(6)) and getattr(self, "_restage", 0) < 2:
                self._restage = getattr(self, "_restage", 0) + 1
                self._set("PLAN")
                return 0.0, 0.0
            self._restage = 0
            # if still not lined up on T (gave up re-staging), aim at the pin this heading
            # actually points at, if any is close enough to the line
            B = np.array(self.ball.mean())
            hdir = np.array([math.cos(yaw), math.sin(yaw)])
            nrm = np.array([-hdir[1], hdir[0]])
            def line_off(q):
                r = np.array(q) - B
                return abs(float(np.dot(r, nrm))) if np.dot(r, hdir) > 0.05 else 9.0
            pins = self.pins.confirmed(min_n=1, max_range=1.6, since=self.t_state - 3.0) or self.pins.confirmed()
            if pins and line_off(T) > 0.03:
                best = min(pins, key=line_off)
                if line_off(best) < line_off(T):
                    T = best
            self.target = T
            self._set("APPROACH")
            return 0.0, 0.0

        if st == "APPROACH":
            B = np.array(self.ball.mean())
            c, s = math.cos(yaw), math.sin(yaw)
            bx = c * (B[0] - x) + s * (B[1] - y)
            by = -s * (B[0] - x) + c * (B[1] - y)
            if bx - p.ball_x_in_u < 0.01:
                self._set("PUSH")
                return p.v_approach, 0.0
            err = math.atan2(by - p.u_y, max(bx, p.approach_min_x))
            v = p.v_approach if bx - p.ball_x_in_u > 0.06 else 0.08
            return v, float(np.clip(2.0 * err, -0.6, 0.6))

        if st == "PUSH":
            T = self.target
            if T is None:
                self._set("FAILED")
                return 0.0, 0.0
            # refresh the target from vision while still far enough
            Lx = x + math.cos(yaw) * p.ball_x_in_u - math.sin(yaw) * p.u_y
            Ly = y + math.sin(yaw) * p.ball_x_in_u + math.cos(yaw) * p.u_y
            dist_T = math.hypot(T[0] - Lx, T[1] - Ly)
            st_live, live = self.live_pins
            if dist_T > p.freeze_target_dist and st_live > self.last_live_used:
                # re-aim on this frame's pins (close-range estimates beat the map): the first
                # detected pin the ball would run into, if any; else the detection nearest T
                self.last_live_used = st_live
                hx0, hy0 = math.cos(yaw), math.sin(yaw)
                on_line = []
                for q, rng, how in live:
                    if how != "foot" or rng > 1.3:
                        continue
                    al = (q[0] - Lx) * hx0 + (q[1] - Ly) * hy0
                    la = -(q[0] - Lx) * hy0 + (q[1] - Ly) * hx0
                    if al > 0.05 and abs(la) < p.pin_radius + p.ball_radius + 0.02:
                        on_line.append((al, q))
                q = None
                if on_line:
                    q = min(on_line)[1]
                else:
                    cands = [(math.dist(qq, T), qq) for qq, rng, how in live if how == "foot" and rng < 1.2]
                    if cands and min(cands)[0] < 0.12:
                        q = min(cands)[1]
                if q is not None:
                    a = 0.5
                    T = self.target = (a * q[0] + (1 - a) * T[0], a * q[1] + (1 - a) * T[1])
            hx, hy = math.cos(yaw), math.sin(yaw)
            along = (T[0] - Lx) * hx + (T[1] - Ly) * hy
            lat = -(T[0] - Lx) * hy + (T[1] - Ly) * hx
            gap = along - p.pin_radius - p.ball_radius
            if gap <= p.release_gap + p.v_push * p.stop_latency + p.stop_bias:
                if abs(lat) > p.pin_radius + p.ball_radius and self.retries < 1:
                    # the ball would miss: do not throw; back off and line up again
                    self.retries += 1
                    self.log(f"[{t:7.2f}] would miss by {lat*100:.0f} cm: backing off to retry")
                    self.backoff_start = (x, y)
                    self._set("RETRY_BACK")
                    return 0.0, 0.0
                self.release_info = dict(t=t, along=along, lat=lat, gap_est=gap, target=list(T), pose=[x, y, yaw])
                self._set("RELEASED")
                return 0.0, 0.0
            err = math.atan2(lat, max(along, 0.05))
            w = float(np.clip(2.0 * err, -p.push_w_max, p.push_w_max))
            return p.v_push, w

        if st == "RETRY_BACK":
            if math.dist((x, y), self.backoff_start) > 0.25 or t - self.t_state > 5:
                self.ball.clear()            # the ball has moved with us: find it again
                self.scan_start_yaw = None
                self._set("SEARCH")
                return 0.0, 0.0
            return -0.12, 0.0

        if st == "RELEASED":
            if t - self.t_state > 1.5:
                self.backoff_start = (x, y)
                self._set("BACKOFF")
            return 0.0, 0.0

        if st == "BACKOFF":
            if math.dist((x, y), self.backoff_start) > 0.22 or t - self.t_state > 5:
                self.ball_count += 1
                self._set("WAIT_NEXT" if self.ball_count < p.max_balls else "DONE")
                return 0.0, 0.0
            return -0.12, 0.0

        if st == "WAIT_NEXT":
            if self.next_requested:
                self.next_requested = False
                self.ball.clear()
                self.pins.clear()           # fallen pins were cleared: map again
                self.target = None
                self.scan_start_yaw = None
                self.explore_n = 0
                self.retries = 0
                self._set("SEARCH")
            return 0.0, 0.0

        if st == "FAILED":
            if self.next_requested:      # give up on this ball, go to the next one
                self.next_requested = False
                self.ball_count += 1
                if self.ball_count >= p.max_balls:
                    self._set("DONE")
                else:
                    self.ball.clear(); self.pins.clear(); self.target = None
                    self.scan_start_yaw = None; self.explore_n = 0
                    self._set("SEARCH")
            return 0.0, 0.0

        if st == "DONE":
            self.done = True
        return 0.0, 0.0

    def _goto(self, wp, vmax):
        x, y, yaw = self._pose()
        dx, dy = wp[0] - x, wp[1] - y
        dist = math.hypot(dx, dy)
        if dist < 0.025:
            return 0.0, 0.0, True
        if dist < 0.10 and getattr(self, "_wp_close", None) == wp:
            # close in: never turn on the spot (a 2 cm side offset is a big angle); creep along
            # the heading and call it reached once alongside
            along = dx * math.cos(yaw) + dy * math.sin(yaw)
            if along < 0.01:
                return 0.0, 0.0, True
            return 0.06, 0.0, False
        if dist < 0.10:
            self._wp_close = wp
        err = wrap(math.atan2(dy, dx) - yaw)
        if abs(err) > 0.4:
            return 0.0, float(np.clip(2.5 * err, -self.p.w_turn, self.p.w_turn)), False
        v = min(vmax, 0.8 * dist + 0.04)
        return v, float(np.clip(2.5 * err, -1.0, 1.0)), False


def _closest_on_segment(a, b, p):
    d = b - a
    t = np.clip(np.dot(p - a, d) / (np.dot(d, d) + 1e-12), 0, 1)
    return a + t * d
