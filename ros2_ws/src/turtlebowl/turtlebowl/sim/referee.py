"""The person running the game, in sim: watches the robot's /bowl/state, scores each ball
once everything has stopped moving, clears fallen pins, puts the ball down somewhere
new and presses "next". Ground truth lives here only; the robot never sees it."""
from __future__ import annotations

import math

import numpy as np


class Referee:
    def __init__(self, sim, ball_timeout=180.0, max_balls=2):
        self.sim = sim
        self.ball_timeout = ball_timeout
        self.max_balls = max_balls
        self.ball_idx = 0
        self.t_ball = 0.0
        self.standing = set(range(10))
        self.results = []
        self.cur = {}
        self.robot_state = "SEARCH"
        self.t_end_req = None
        self.finished = False
        self.fouls0 = 0
        self.watch_stop = False

    def on_state(self, t, state, info=None):
        if state == self.robot_state:
            return
        self.robot_state = state
        if state == "RELEASED":
            s = self.sim
            b = s.ball_pos()[:2]
            pins = [(x, y) for i, (x, y, _) in enumerate(s.pin_state()) if i in self.standing]
            dmin, pmin = min((math.dist(b, q), q) for q in pins)
            # lateral miss: distance from the target pin to the ball's travel line (robot heading)
            _, _, yaw = s.true_pose()
            h = np.array([math.cos(yaw), math.sin(yaw)])
            rel = np.array(pmin) - b
            # where the robot thought the target was, in world coordinates (odom = start pose)
            x0, y0, th0 = s.ws.layout.robot_xy[0], s.ws.layout.robot_xy[1], s.ws.layout.robot_yaw
            tw = None
            if info and info.get("target"):
                tx, ty = info["target"]
                tw = (x0 + math.cos(th0) * tx - math.sin(th0) * ty, y0 + math.sin(th0) * tx + math.cos(th0) * ty)
            self.cur.update(target_world_est=tw, target_true_nearest=[float(v) for v in min(pins, key=lambda q: math.dist(q, tw)) ] if tw else None,
                            pose_true=list(s.true_pose()), pose_odom=(info or {}).get("pose"))
            self.watch_stop = True
            self.cur.update(released=True, t_release=t - self.t_ball,
                            gap_true=float(dmin - s.ws.ball.radius - s.ws.pins.width / 2),
                            lat_true=float(-rel[0] * h[1] + rel[1] * h[0]),
                            v_release=s.ball_speed(), gap_est=(info or {}).get("gap_est"))
        if state in ("WAIT_NEXT", "DONE", "FAILED") and self.t_end_req is None:
            self.t_end_req = t
            self.cur["end_state"] = state

    def update(self, t):
        """Returns 'next' when the robot should be told the next ball is ready, 'end' when
        the frame is over, else None."""
        if self.finished:
            return None
        s = self.sim
        if self.watch_stop:
            # the rule is that the ROBOT stops short: gap between the U's ball spot (where the
            # ball would be had it stayed in the U) and the nearest standing pin, once stopped
            v = float(np.linalg.norm(s.d.cvel[s.base][3:5]))
            if v < 0.005:
                from .world import u_geometry
                u = u_geometry(s.ws)
                x, y, yaw = s.true_pose()
                bx = x + math.cos(yaw) * u["ball_x"] - math.sin(yaw) * u["y"]
                by = y + math.sin(yaw) * u["ball_x"] + math.cos(yaw) * u["y"]
                pins = [(px, py) for i, (px, py, _) in enumerate(s.pin_state()) if i in self.standing]
                d = min(math.dist((bx, by), q) for q in pins)
                self.cur["stop_gap"] = float(d - s.ws.ball.radius - s.ws.pins.width / 2)
                self.cur["robot_pin_contacts_at_stop"] = s.fouls - self.fouls0
                self.watch_stop = False
        if self.t_end_req is None and t - self.t_ball > self.ball_timeout:
            self.t_end_req = t
            self.cur["end_state"] = "TIMEOUT:" + self.robot_state
        if self.t_end_req is None or t - self.t_end_req < 2.0 or s.ball_speed() > 0.005:
            return None
        down = s.pins_down(self.standing)
        self.cur.update(ball=self.ball_idx, pins_down=len(down), t_used=t - self.t_ball,
                        robot_pin_contacts=s.fouls - self.fouls0)
        self.cur.setdefault("released", False)
        self.results.append(self.cur)
        self.cur = {}
        self.standing -= set(down)
        self.ball_idx += 1
        self.fouls0 = s.fouls
        timeout = self.results[-1]["end_state"].startswith("TIMEOUT")
        if self.ball_idx >= self.max_balls or timeout or not self.standing:
            self.finished = True
            return "end"
        s.remove_pins(down)
        s.place_ball(s.sample_ball_xy())
        self.t_ball, self.t_end_req = t, None
        return "next"

    def summary(self):
        tot = sum(r["pins_down"] for r in self.results)
        return dict(balls=self.results, total_pins=tot)
