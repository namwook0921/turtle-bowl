"""MuJoCo TurtleBot3 + bowling lane, driven exactly like the real robot:
cmd_vel (v, w) in, wheel-encoder odometry and camera images out.

No ROS imports here, so the same class backs the ROS bridge node and the
plain-Python closed-loop test (tools/closed_loop_test.py).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, replace
import numpy as np
import mujoco

from .scene import RobotParams, SceneParams, build_xml

TB3_MAX_LIN = 0.22
TB3_MAX_ANG = 2.84


@dataclass
class Motor:
    """Dynamixel XL430-W250 behind the TB3 velocity loop: linear torque-speed curve."""
    stall: float = 1.5
    w_noload: float = 6.7
    kp: float = 5.0

    def torque(self, w_ref, w):
        u = self.kp * (w_ref - w)
        lim = self.stall * max(0.0, 1.0 - abs(w) / self.w_noload) if u * w >= 0 else self.stall
        return float(np.clip(u, -lim, lim))


class SimRobot:
    def __init__(self, robot: RobotParams | None = None, scene: SceneParams | None = None,
                 robot_xy=(-0.6, 0.0), robot_yaw=0.0, ball_xy=(0.0, 0.0),
                 img_w=640, img_h=480, render=True, odom_noise=0.0, rng=None,
                 sensor_noise=False, depth_w=424, depth_h=240):
        self.rp = robot or RobotParams()
        self.sp = scene or SceneParams(lane_distance=1.0)
        xml = build_xml(self.rp, self.sp, ball_xy=ball_xy, robot_yaw=robot_yaw, robot_xy=robot_xy)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.motor = Motor()
        self.dof_l = self.m.jnt_dofadr[self.m.joint("wheel_l_j").id]
        self.dof_r = self.m.jnt_dofadr[self.m.joint("wheel_r_j").id]
        self.q_l = self.m.jnt_qposadr[self.m.joint("wheel_l_j").id]
        self.q_r = self.m.jnt_qposadr[self.m.joint("wheel_r_j").id]
        self.base = self.m.body("base").id
        self.ball = self.m.body("ball").id
        self.cmd = (0.0, 0.0)
        self.img_w, self.img_h = img_w, img_h
        self.renderer = mujoco.Renderer(self.m, img_h, img_w) if render else None
        self.cam_id = self.m.camera("robot_cam").id
        self.depth_id = self.m.camera("depth_cam").id
        self.depth_w, self.depth_h = depth_w, depth_h
        self.depth_renderer = None
        self.sensor_noise = sensor_noise
        # per-episode camera character (exposure, white balance, noise level)
        r_ = np.random.default_rng(None if rng is None else int(rng.integers(1 << 31)))
        self.cam_gain = r_.uniform(0.8, 1.2)
        self.cam_gamma = r_.uniform(0.85, 1.15)
        self.cam_wb = r_.uniform(0.92, 1.08, 3)
        self.cam_sigma = r_.uniform(2.0, 6.0)
        self.cam_jpeg = int(r_.integers(55, 90))
        self._nrng = r_
        # wheel-encoder odometry, starts at (0,0,0) like the real TB3
        self.odom = np.zeros(3)
        self.odom_v = (0.0, 0.0)
        self._last_enc = (self.d.qpos[self.q_l], self.d.qpos[self.q_r])
        self.odom_noise = odom_noise
        self.rng = rng or np.random.default_rng(0)

    # ------------------------------------------------------------------ control
    def set_cmd_vel(self, v, w):
        """Same clamping as the TB3 OpenCR firmware."""
        self.cmd = (float(np.clip(v, -TB3_MAX_LIN, TB3_MAX_LIN)),
                    float(np.clip(w, -TB3_MAX_ANG, TB3_MAX_ANG)))

    @property
    def time(self):
        return self.d.time

    def step(self, dt: float):
        r, ht = self.rp.wheel_radius, self.rp.wheel_track / 2
        v, w = self.cmd
        wl_ref, wr_ref = (v - w * ht) / r, (v + w * ht) / r
        n = max(1, int(round(dt / self.m.opt.timestep)))
        for _ in range(n):
            self.d.ctrl[0] = self.motor.torque(wl_ref, self.d.qvel[self.dof_l])
            self.d.ctrl[1] = self.motor.torque(wr_ref, self.d.qvel[self.dof_r])
            mujoco.mj_step(self.m, self.d)
        self._update_odom(n * self.m.opt.timestep)

    def _update_odom(self, dt):
        r, track = self.rp.wheel_radius, self.rp.wheel_track
        el, er = self.d.qpos[self.q_l], self.d.qpos[self.q_r]
        dl, dr = (el - self._last_enc[0]) * r, (er - self._last_enc[1]) * r
        self._last_enc = (el, er)
        if self.odom_noise:
            dl *= 1 + self.rng.normal(0, self.odom_noise)
            dr *= 1 + self.rng.normal(0, self.odom_noise)
        ds, dth = (dl + dr) / 2, (dr - dl) / track
        th = self.odom[2] + dth / 2
        self.odom += (ds * math.cos(th), ds * math.sin(th), dth)
        self.odom[2] = math.atan2(math.sin(self.odom[2]), math.cos(self.odom[2]))
        self.odom_v = (ds / dt, dth / dt) if dt > 0 else (0.0, 0.0)

    # ------------------------------------------------------------------ sensors
    def camera_rgb(self) -> np.ndarray:
        self.renderer.update_scene(self.d, camera=self.cam_id)
        img = self.renderer.render()
        return self._rgb_noise(img) if self.sensor_noise else img

    def _rgb_noise(self, img):
        """Pi-camera-like artefacts: exposure/white balance, motion blur while
        turning (10 ms exposure), sensor noise, JPEG compression."""
        import cv2
        x = img.astype(np.float32) / 255.0
        x = np.clip(x * self.cam_gain * self.cam_wb[None, None, :], 0, 1) ** self.cam_gamma
        w = abs(self.odom_v[1])
        fx = self.camera_info()["fx"]
        blur = int(round(w * 0.010 * fx))
        if blur >= 2:
            k = np.zeros((1, blur), np.float32); k[:] = 1.0 / blur
            x = cv2.filter2D(x, -1, k)
        x = x * 255 + self._nrng.normal(0, self.cam_sigma, x.shape)
        x = np.clip(x, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, self.cam_jpeg])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()

    def depth_image(self) -> np.ndarray:
        """Depth (m) along the optical axis, 0 = no return. D435-like noise:
        sigma ~ 1.5 mm + 0.3% z^2, min range 0.2 m, max 4 m, edge dropouts and
        random holes."""
        if self.depth_renderer is None:
            self.depth_renderer = mujoco.Renderer(self.m, self.depth_h, self.depth_w)
            self.depth_renderer.enable_depth_rendering()
        self.depth_renderer.update_scene(self.d, camera=self.depth_id)
        z = self.depth_renderer.render().astype(np.float32)
        if self.sensor_noise:
            import cv2
            z = z + self._nrng.normal(0, 1, z.shape).astype(np.float32) * (0.0015 + 0.003 * z * z)
            # depth discontinuities lose returns (flying pixels removed by the driver)
            med = cv2.medianBlur(z, 5)
            z[np.abs(z - med) > 0.04 * np.maximum(med, 0.2)] = 0
            z[self._nrng.random(z.shape) < 0.02] = 0
        z[(z < 0.2) | (z > 4.0)] = 0
        return z

    def depth_info(self):
        fovy = math.radians(self.m.cam_fovy[self.depth_id])
        fy = self.depth_h / 2 / math.tan(fovy / 2)
        return dict(width=self.depth_w, height=self.depth_h, fx=fy, fy=fy,
                    cx=(self.depth_w - 1) / 2, cy=(self.depth_h - 1) / 2)

    def camera_info(self):
        """Pinhole intrinsics for the MuJoCo camera (no distortion)."""
        fovy = math.radians(self.m.cam_fovy[self.cam_id])
        fy = self.img_h / 2 / math.tan(fovy / 2)
        return dict(width=self.img_w, height=self.img_h, fx=fy, fy=fy,
                    cx=(self.img_w - 1) / 2, cy=(self.img_h - 1) / 2)

    def camera_extrinsics(self):
        """Camera position (m) in base_footprint (ground under the axle) and pitch."""
        pos_base = self.m.cam_pos[self.cam_id].copy()
        pos_base[2] += self.rp.wheel_radius  # MuJoCo base origin sits at axle height
        return dict(x=float(pos_base[0]), y=float(pos_base[1]), z=float(pos_base[2]),
                    pitch_deg=float(self.rp.cam_pitch_deg))

    # ------------------------------------------------------------------ ground truth (eval only)
    def true_pose(self):
        x, y = self.d.xpos[self.base][:2]
        R = self.d.xmat[self.base].reshape(3, 3)
        return float(x), float(y), math.atan2(R[1, 0], R[0, 0])

    def ball_state(self):
        p = self.d.xpos[self.ball].copy()
        v = self.d.qvel[self.m.jnt_dofadr[self.m.joint("ball_j").id]:][:3].copy()
        return p, v

    def pins_down(self):
        n = 0
        for i in range(10):
            z = self.d.xmat[self.m.body(f"pin{i}").id].reshape(3, 3)[:, 2]
            n += z[2] < math.cos(math.radians(45))
        return int(n)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.depth_renderer is not None:
            self.depth_renderer.close()
            self.depth_renderer = None
