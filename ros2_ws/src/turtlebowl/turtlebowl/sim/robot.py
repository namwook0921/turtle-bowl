"""ROS-free simulation core: the TurtleBot3 Burger's firmware, sensors and the world.

What it reproduces from the real robot (see README_SIM.md for sources):
  * cmd_vel -> wheel speeds like the OpenCR firmware: |v| <= 0.22 m/s, |w| <= 2.84 rad/s,
    no acceleration profile (burger.yaml profile_acceleration: 0), last command held
    until a 0.5 s timeout (UNMEASURED: firmware timeout value from memory).
  * XL430 wheels as a torque-limited velocity loop (stall 1.5 Nm, no-load 6.7 rad/s:
    the motor model of the original sim; top speed ends up ~0.21 m/s).
  * /odom from 4096-tick encoders + IMU yaw (turtlebot3_node with use_imu: true).
  * LDS-01: 360 rays, 1 deg, 5 Hz, 0.12-3.5 m, at 18.2 cm: it does NOT see 15 cm pins
    or the ball. Ranges with no return are 0.0 (hls_lfcd_lds_driver convention).
  * USB webcam: 640x480, the Lab-6 focal length, barrel distortion, sensor noise,
    exposure follows the scene (auto exposure); frames rendered at `fps`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .world import (WorldSpec, build_xml, rack_positions, u_geometry, WHEEL_R, HALF_TRACK,
                    SCAN_Z, SCAN_X, sample_ball_xy)

MAX_LIN, MAX_ANG = 0.22, 2.84
# no-load wheel speed of the motor model. 6.7 rad/s (64 rpm) is the original sim's; the XL430-W250
# datasheet says 57 rpm = 5.97 rad/s. TURTLEBOWL_MOTOR_RPM=57 reproduces the datasheet (used for the
# launch tables of the real robot, tools/bat_strike.py table).
import os as _os
W_NOLOAD = float(_os.environ.get("TURTLEBOWL_MOTOR_RPM", "0")) * 2 * math.pi / 60 or 6.7
TICKS_PER_REV = 4096


@dataclass
class Motor:
    stall: float = 1.5
    w_noload: float = W_NOLOAD
    kp: float = 5.0

    def torque(self, w_ref, w):
        u = self.kp * (w_ref - w)
        lim = self.stall * max(0.0, 1.0 - abs(w) / self.w_noload) if u * w >= 0 else self.stall
        return float(np.clip(u, -lim, lim))


class SimRobot:
    def __init__(self, ws: WorldSpec, seed: int = 0, render: bool = True, cmd_timeout: float = 0.5):
        self.ws = ws
        self.rng = np.random.default_rng(seed)
        self.m = mujoco.MjModel.from_xml_string(build_xml(ws))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        m = self.m
        self.base = m.body("base").id
        self.ball = m.body("ball").id
        self.pins = [m.body(f"pin{i}").id for i in range(10)]
        self.dl = m.jnt_dofadr[m.joint("wheel_l_j").id]
        self.dr = m.jnt_dofadr[m.joint("wheel_r_j").id]
        self.ql = m.jnt_qposadr[m.joint("wheel_l_j").id]
        self.qr = m.jnt_qposadr[m.joint("wheel_r_j").id]
        self.ball_q = m.jnt_qposadr[m.joint("ball_j").id]
        self.ball_v = m.jnt_dofadr[m.joint("ball_j").id]
        self.motor_l = Motor(stall=1.5 * self.rng.uniform(0.95, 1.05), w_noload=W_NOLOAD * self.rng.uniform(0.97, 1.03))
        self.motor_r = Motor(stall=1.5 * self.rng.uniform(0.95, 1.05), w_noload=W_NOLOAD * self.rng.uniform(0.97, 1.03))
        # effective wheel radii differ a little (tyre wear, carpet sink) -> odom drift
        self.r_eff = (WHEEL_R * self.rng.uniform(0.99, 1.01), WHEEL_R * self.rng.uniform(0.99, 1.01))
        self.cmd = (0.0, 0.0)
        self.cmd_time = -1e9
        self.cmd_timeout = cmd_timeout
        # odometry state (what turtlebot3_node integrates)
        self.enc_prev = None
        self.odom = np.zeros(3)
        self.odom_v = (0.0, 0.0)
        self.imu_yaw0 = self._true_yaw()
        self.imu_bias = self.rng.normal(0, 0.002)      # rad/s gyro bias (yaw drift)
        self.imu_drift = 0.0
        # robot geoms (for "robot touched a pin" fouls)
        # every body that moves with the base (wheels, and the bat's payload body)
        root = m.body_rootid[self.base]
        self.robot_geoms = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root}
        self.pin_geoms = {g: i for g in range(m.ngeom) for i, b in enumerate(self.pins) if m.geom_bodyid[g] == b}
        self.ball_geom = m.geom("ball").id
        self.fouls = 0
        self.standing_fouls = 0
        # carpet nap: a slowly varying sideways push on the rolling ball. UNMEASURED.
        self.nap_force = 0.0
        # camera
        self.renderer = None
        if render:
            self._setup_camera()

    # ------------------------------------------------------------------ helpers
    def _true_yaw(self):
        R = self.d.xmat[self.base].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def true_pose(self):
        return float(self.d.xpos[self.base][0]), float(self.d.xpos[self.base][1]), self._true_yaw()

    def ball_pos(self):
        return self.d.xpos[self.ball].copy()

    def ball_speed(self):
        return float(np.linalg.norm(self.d.qvel[self.ball_v:self.ball_v + 2]))

    def pin_state(self):
        """(x, y, tilt_deg) for each pin."""
        out = []
        for b in self.pins:
            zz = self.d.xmat[b].reshape(3, 3)[2, 2]
            out.append((float(self.d.xpos[b][0]), float(self.d.xpos[b][1]), math.degrees(math.acos(np.clip(zz, -1, 1)))))
        return out

    def pins_down(self, standing_before=None):
        """A pin counts as down if tilted > 30 deg or moved > 4 cm off its spot... counted
        among the pins that were standing at the start of the ball."""
        rest = rack_positions(self.ws.layout.head_xy, self.ws.layout.rack_yaw, self.ws.pins.spacing)
        down = []
        for i, (x, y, tilt) in enumerate(self.pin_state()):
            if standing_before is not None and i not in standing_before:
                continue
            if tilt > 30 or math.dist((x, y), rest[i]) > 0.04 or self.d.xpos[self.pins[i]][2] < -0.5:
                down.append(i)
        return down

    def remove_pins(self, idx):
        """The person clearing fallen pins between balls: park them far away."""
        for k, i in enumerate(idx):
            j = self.m.jnt_qposadr[self.m.body_jntadr[self.pins[i]]]
            dj = self.m.jnt_dofadr[self.m.body_jntadr[self.pins[i]]]
            self.d.qpos[j:j + 3] = (-1.5 + 0.12 * k, -2.3, 0.0005)
            self.d.qpos[j + 3:j + 7] = (1, 0, 0, 0)
            self.d.qvel[dj:dj + 6] = 0
        mujoco.mj_forward(self.m, self.d)

    def place_ball(self, xy):
        q, v = self.ball_q, self.ball_v
        self.d.qpos[q:q + 3] = (xy[0], xy[1], self.ws.ball.radius + 0.0003)
        self.d.qpos[q + 3:q + 7] = (1, 0, 0, 0)
        self.d.qvel[v:v + 6] = 0
        mujoco.mj_forward(self.m, self.d)

    def sample_ball_xy(self):
        return sample_ball_xy(self.rng, self.ws.layout.head_xy, self.true_pose()[:2])

    # ------------------------------------------------------------------ actuation
    def set_cmd(self, v, w, t):
        self.cmd = (float(np.clip(v, -MAX_LIN, MAX_LIN)), float(np.clip(w, -MAX_ANG, MAX_ANG)))
        self.cmd_time = t

    def step(self, n=1):
        m, d = self.m, self.d
        for _ in range(n):
            v, w = self.cmd if d.time - self.cmd_time < self.cmd_timeout else (0.0, 0.0)
            wl, wr = (v - w * HALF_TRACK) / WHEEL_R, (v + w * HALF_TRACK) / WHEEL_R
            d.ctrl[:] = 0
            d.qfrc_applied[self.dl] = self.motor_l.torque(wl, d.qvel[self.dl])
            d.qfrc_applied[self.dr] = self.motor_r.torque(wr, d.qvel[self.dr])
            # carpet nap on a moving ball (sideways force ~ a few mN, slowly varying)
            sp = self.ball_speed()
            if sp > 0.01:
                self.nap_force += (-self.nap_force * 0.002 + self.rng.normal(0, 0.0004))
                vx, vy = d.qvel[self.ball_v], d.qvel[self.ball_v + 1]
                f = self.nap_force * self.ws.ball.mass * 9.81
                d.xfrc_applied[self.ball, 0:2] = (-vy / sp * f, vx / sp * f)
            else:
                d.xfrc_applied[self.ball, 0:2] = 0
            mujoco.mj_step(m, d)
            self._check_fouls()

    def _check_fouls(self):
        d = self.d
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 in self.robot_geoms and g2 in self.pin_geoms) or (g2 in self.robot_geoms and g1 in self.pin_geoms):
                self.fouls += 1
                # the robot (or its bat) hitting a pin that is still standing is the real foul;
                # a pin the ball knocked over rolling into the parked robot is not
                pin = self.pins[self.pin_geoms[g1] if g1 in self.pin_geoms else self.pin_geoms[g2]]
                if d.xmat[pin][8] > 0.94:          # tilted less than 20 deg
                    self.standing_fouls += 1
                return

    # ------------------------------------------------------------------ sensors
    def read_odom(self):
        """turtlebot3_node-style odometry: encoder ticks for distance, IMU for heading."""
        d = self.d
        enc = np.array([math.floor(d.qpos[self.ql] / (2 * math.pi) * TICKS_PER_REV),
                        math.floor(d.qpos[self.qr] / (2 * math.pi) * TICKS_PER_REV)])
        yaw_imu = self.read_imu_yaw()
        if self.enc_prev is None:
            self.enc_prev, self.t_prev = enc, d.time
            self.yaw_prev = yaw_imu
            self.odom[2] = 0.0
            return self.odom.copy(), (0.0, 0.0)
        dt = max(d.time - self.t_prev, 1e-6)
        dl = (enc[0] - self.enc_prev[0]) / TICKS_PER_REV * 2 * math.pi * self.r_eff[0]
        dr = (enc[1] - self.enc_prev[1]) / TICKS_PER_REV * 2 * math.pi * self.r_eff[1]
        ds = (dl + dr) / 2
        dyaw = math.atan2(math.sin(yaw_imu - self.yaw_prev), math.cos(yaw_imu - self.yaw_prev))
        mid = self.odom[2] + dyaw / 2
        self.odom[0] += ds * math.cos(mid)
        self.odom[1] += ds * math.sin(mid)
        self.odom[2] = math.atan2(math.sin(self.odom[2] + dyaw), math.cos(self.odom[2] + dyaw))
        self.odom_v = (ds / dt, dyaw / dt)
        self.enc_prev, self.t_prev, self.yaw_prev = enc, d.time, yaw_imu
        return self.odom.copy(), self.odom_v

    def read_imu_yaw(self):
        self.imu_drift = self.imu_bias * self.d.time
        return self._true_yaw() - self.imu_yaw0 + self.imu_drift + self.rng.normal(0, 0.0005)

    def read_imu(self):
        wz = float(self.d.cvel[self.base][2]) + self.imu_bias + self.rng.normal(0, 0.002)
        return self.read_imu_yaw(), wz

    def read_scan(self, n=360, rmin=0.12, rmax=3.5):
        x, y, yaw = self.true_pose()
        ox = x + SCAN_X * math.cos(yaw)
        oy = y + SCAN_X * math.sin(yaw)
        ang = yaw + np.arange(n) * 2 * math.pi / n
        vec = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1).ravel()
        geomid = np.zeros(n, np.int32)
        dist = np.zeros(n)
        mujoco.mj_multiRay(self.m, self.d, np.array([ox, oy, SCAN_Z]), vec, None, 1, self.base,
                           geomid, dist, None, n, rmax)
        dist = dist + self.rng.normal(0, 0.008, n)
        dist[(geomid < 0) | (dist < rmin) | (dist > rmax)] = 0.0
        dist[self.rng.random(n) < 0.02] = 0.0          # dropouts
        return dist.astype(np.float32)

    # ------------------------------------------------------------------ camera
    def _setup_camera(self):
        import cv2
        cs = self.ws.camera
        # render an ideal pinhole a bit larger than the output, then distort into it
        self.rw, self.rh = cs.width + 40, cs.height + 32
        fovy = 2 * math.degrees(math.atan(self.rh / 2 / cs.fy))
        cam_id = self.m.camera("robot_cam").id
        self.m.cam_fovy[cam_id] = fovy
        self.renderer = mujoco.Renderer(self.m, self.rh, self.rw)
        u, v = np.meshgrid(np.arange(cs.width, dtype=np.float32), np.arange(cs.height, dtype=np.float32))
        pts = np.stack([u.ravel(), v.ravel()], 1)[:, None, :]
        und = cv2.undistortPoints(pts, cs.K(), np.array(cs.dist)).reshape(-1, 2)
        self.map_x = (und[:, 0] * cs.fy + self.rw / 2 - 0.5).reshape(cs.height, cs.width).astype(np.float32)
        self.map_y = (und[:, 1] * cs.fy + self.rh / 2 - 0.5).reshape(cs.height, cs.width).astype(np.float32)
        self.exposure = 1.0

    def render_camera(self):
        """RGB uint8 image as the webcam would deliver it (before JPEG)."""
        import cv2
        self.renderer.update_scene(self.d, camera="robot_cam")
        ideal = self.renderer.render()
        img = cv2.remap(ideal, self.map_x, self.map_y, cv2.INTER_LINEAR).astype(np.float32)
        # auto exposure toward mean 105, slowly
        mean = float(img.mean()) + 1e-3
        self.exposure = float(np.clip(self.exposure * (105.0 / (mean * self.exposure)) ** 0.15, 0.5, 2.5))
        img = img * self.exposure
        img += self.rng.normal(0, 3.0, img.shape)                  # sensor noise
        return np.clip(img, 0, 255).astype(np.uint8)

    def render_view(self, camera, w, h, renderer=None):
        r = renderer or mujoco.Renderer(self.m, h, w)
        r.update_scene(self.d, camera=camera)
        return r.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
