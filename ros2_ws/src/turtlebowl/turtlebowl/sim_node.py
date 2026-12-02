"""Stands in for everything that runs ON THE ROBOT's Raspberry Pi in the lab:
`turtlebot3_bringup robot.launch.py` (+ OpenCR firmware) and `usb_cam`.

Same topics, types and frames as the real robot, so the workstation side (perception,
bowler) runs unchanged on hardware:
  pub  /odom (nav_msgs/Odometry, odom -> base_footprint) + /tf
       /tf_static base_footprint -> base_link -> base_scan, imu_link
       /scan (LaserScan, frame base_scan)   /imu (Imu)   /joint_states
       <cam_ns>/image_raw (only while someone subscribes), <cam_ns>/image_raw/compressed (JPEG),
       <cam_ns>/camera_info   (frame "camera", like usb_cam's params)
       /clock (the sim runs slower than real time; everything uses sim time)
  sub  /cmd_vel (geometry_msgs/Twist; burger.yaml has enable_stamped_cmd_vel: false)
The Wi-Fi link between Pi and workstation is imitated: sensor messages are delivered
late (and camera frames sometimes dropped), cmd_vel is applied late.

The referee (the person running the game) also lives here: it listens to /bowl/state,
scores each ball, resets for the next one and publishes /bowl/next.
"""
from __future__ import annotations

import heapq
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu, JointState, LaserScan
from std_msgs.msg import Empty, String
from tf2_msgs.msg import TFMessage

from .sim.robot import SimRobot
from .sim.referee import Referee
from .sim import presets


def stamp(t):
    m = TimeMsg()
    m.sec = int(t)
    m.nanosec = int((t - int(t)) * 1e9)
    return m


def quat_yaw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


class SimNode(Node):
    def __init__(self):
        super().__init__("turtlebowl_sim")
        P = lambda n, d: self.declare_parameter(n, d).value
        self.seed = P("seed", 0)
        ws = presets.world(P("mount", "side_u"), P("ball", "billiard"), P("pins", "toy15"), self.seed,
                           crr=P("crr", -1.0), spacing=P("pin_spacing", -1.0))
        self.ws = ws
        self.cam_ns = P("camera_ns", "").rstrip("/")
        self.fps = P("camera_fps", ws.camera.fps)
        self.jpeg_q = P("jpeg_quality", 80)
        self.lat_scale = P("latency_scale", 1.0)          # 0 = perfect network
        self.img_drop = P("image_drop", 0.03)
        self.max_rtf = P("max_rtf", 0.0)                   # 0 = as fast as possible
        self.results_path = P("results", "")
        self.video_path = P("video", "")
        self.ball_timeout = P("ball_timeout", 180.0)
        self.camera_info_mode = P("camera_info_mode", "true")   # true | default (fx=fy=700, centred, no dist)
        self.sim = SimRobot(ws, seed=self.seed)
        if ws.mount.tool == "bat":
            from .sim.bat_setup import BatReferee
            self.ref = BatReferee(self.sim, ball_timeout=max(self.ball_timeout, 240.0), seed=self.seed)
        else:
            self.ref = Referee(self.sim, ball_timeout=self.ball_timeout)
        self.rng = np.random.default_rng(self.seed + 99)

        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_odom = self.create_publisher(Odometry, "/odom", rel)
        self.pub_tf = self.create_publisher(TFMessage, "/tf", rel)
        self.pub_tf_static = self.create_publisher(TFMessage, "/tf_static", latched)
        self.pub_scan = self.create_publisher(LaserScan, "/scan", rel)
        self.pub_imu = self.create_publisher(Imu, "/imu", rel)
        self.pub_js = self.create_publisher(JointState, "/joint_states", rel)
        cam_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.pub_img = self.create_publisher(Image, f"{self.cam_ns}/image_raw", cam_qos)
        self.pub_cimg = self.create_publisher(CompressedImage, f"{self.cam_ns}/image_raw/compressed", cam_qos)
        self.pub_info = self.create_publisher(CameraInfo, f"{self.cam_ns}/camera_info", cam_qos)
        self.pub_next = self.create_publisher(Empty, "/bowl/next", rel)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, rel)
        self.create_subscription(String, "/bowl/state", self.on_state, rel)
        self.last_dbg = None
        if self.video_path:
            self.create_subscription(CompressedImage, "/bowl/debug/compressed", self.on_dbg, 2)
        self.queue = []   # (deliver_sim_t, seq, kind, payload)
        self.seq = 0
        self.cmd_rx = 0
        self._publish_static_tf()
        self.get_logger().info(f"sim ready: mount={ws.mount.name} ball={ws.ball.name} pins={ws.pins.name} "
                               f"crr={ws.crr:.3f} seed={self.seed} layout={ws.layout}")

    # ------------------------------------------------------------------ network imitation
    def _delay(self, kind):
        s = self.lat_scale
        if s <= 0:
            return 0.0
        if kind == "img":       # JPEG over Wi-Fi
            return s * (0.04 + self.rng.exponential(0.03))
        if kind == "cmd":
            d = 0.01 + self.rng.exponential(0.015)
            if self.rng.random() < 0.01:
                d += 0.25          # occasional Wi-Fi hiccup
            return s * d
        return s * (0.008 + self.rng.exponential(0.01))

    def _send(self, kind, pub, msg):
        self.seq += 1
        heapq.heappush(self.queue, (self.sim.d.time + self._delay(kind), self.seq, pub, msg))

    def on_cmd(self, msg):
        self.cmd_rx += 1
        self.seq += 1
        heapq.heappush(self.queue, (self.sim.d.time + self._delay("cmd"), self.seq, "cmd",
                                    (msg.linear.x, msg.angular.z)))

    def on_state(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        self.ref.on_state(self.sim.d.time, d.get("state", ""), d.get("release"))

    def on_dbg(self, msg):
        self.last_dbg = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)

    # ------------------------------------------------------------------ publishers
    def _publish_static_tf(self):
        def tf(parent, child, xyz):
            t = TransformStamped()
            t.header.frame_id, t.child_frame_id = parent, child
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
            t.transform.rotation.w = 1.0
            return t
        # URDF (turtlebot3_burger.urdf); the camera TF is NOT here: like in the lab, the
        # workstation launch publishes base_link -> camera.
        self.pub_tf_static.publish(TFMessage(transforms=[
            tf("base_footprint", "base_link", (0.0, 0.0, 0.010)),
            tf("base_link", "base_scan", (-0.032, 0.0, 0.172)),
            tf("base_link", "imu_link", (-0.032, 0.0, 0.068))]))

    def pub_odom_now(self):
        t = self.sim.d.time
        (x, y, yaw), (v, w) = self.sim.read_odom()
        q = quat_yaw(yaw)
        o = Odometry()
        o.header.stamp = stamp(t)
        o.header.frame_id, o.child_frame_id = "odom", "base_footprint"
        o.pose.pose.position.x, o.pose.pose.position.y = float(x), float(y)
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = q[2], q[3]
        o.twist.twist.linear.x, o.twist.twist.angular.z = float(v), float(w)
        self._send("odom", self.pub_odom, o)
        tr = TransformStamped()
        tr.header = o.header
        tr.child_frame_id = "base_footprint"
        tr.transform.translation.x, tr.transform.translation.y = float(x), float(y)
        tr.transform.rotation.z, tr.transform.rotation.w = q[2], q[3]
        self._send("odom", self.pub_tf, TFMessage(transforms=[tr]))
        js = JointState()
        js.header.stamp = stamp(t)
        js.name = ["wheel_left_joint", "wheel_right_joint"]
        d = self.sim.d
        js.position = [float(d.qpos[self.sim.ql]), float(d.qpos[self.sim.qr])]
        js.velocity = [float(d.qvel[self.sim.dl]), float(d.qvel[self.sim.dr])]
        self._send("odom", self.pub_js, js)

    def pub_imu_now(self):
        t = self.sim.d.time
        yaw, wz = self.sim.read_imu()
        m = Imu()
        m.header.stamp = stamp(t)
        m.header.frame_id = "imu_link"
        q = quat_yaw(yaw)
        m.orientation.z, m.orientation.w = q[2], q[3]
        m.angular_velocity.z = float(wz)
        m.linear_acceleration.z = 9.81
        self._send("odom", self.pub_imu, m)

    def pub_scan_now(self):
        t = self.sim.d.time
        m = LaserScan()
        m.header.stamp = stamp(t)
        m.header.frame_id = "base_scan"
        m.angle_min, m.angle_max = 0.0, 2 * math.pi - math.radians(1)
        m.angle_increment = math.radians(1)
        m.time_increment = 0.2 / 360
        m.scan_time = 0.2
        m.range_min, m.range_max = 0.12, 3.5
        m.ranges = self.sim.read_scan().tolist()
        self._send("odom", self.pub_scan, m)

    def pub_camera_now(self):
        t = self.sim.d.time
        rgb = self.sim.render_camera()
        cs = self.ws.camera
        info = CameraInfo()
        info.header.stamp = stamp(t)
        info.header.frame_id = "camera"
        info.width, info.height = cs.width, cs.height
        info.distortion_model = "plumb_bob"
        if self.camera_info_mode == "default":     # an uncalibrated camera_info like the lab's defaults
            K, D = [700.0, 0.0, 320.0, 0.0, 700.0, 240.0, 0.0, 0.0, 1.0], [0.0] * 5
        else:
            K, D = [float(v) for v in cs.K().ravel()], [float(v) for v in cs.dist]
        info.k, info.d = K, D
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [K[0], 0.0, K[2], 0.0, 0.0, K[4], K[5], 0.0, 0.0, 0.0, 1.0, 0.0]
        self._send("odom", self.pub_info, info)
        if self.rng.random() < self.img_drop:
            return
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_q])
        c = CompressedImage()
        c.header = info.header
        c.format = "rgb8; jpeg compressed bgr8"
        c.data = jpg.tobytes()
        self._send("img", self.pub_cimg, c)
        if self.pub_img.get_subscription_count() > 0:
            im = Image()
            im.header = info.header
            im.height, im.width = rgb.shape[:2]
            im.encoding = "rgb8"
            im.step = rgb.shape[1] * 3
            im.data = rgb.tobytes()
            self._send("img", self.pub_img, im)

    # ------------------------------------------------------------------ main loop
    def run(self):
        sim = self.sim
        t_odom = t_imu = t_scan = t_cam = t_clock = t_vid = 0.0
        writer, rr = None, None
        wall0 = time.time()
        while rclpy.ok():
            t = sim.d.time
            if t >= t_clock:
                c = Clock()
                c.clock = stamp(t)
                self.pub_clock.publish(c)
                t_clock += 0.005
            if t >= t_odom:
                self.pub_odom_now(); t_odom += 1 / 30
            if t >= t_imu:
                self.pub_imu_now(); t_imu += 1 / 50
            if t >= t_scan:
                self.pub_scan_now(); t_scan += 0.2
            if t >= t_cam:
                self.pub_camera_now(); t_cam += 1 / self.fps
            while self.queue and self.queue[0][0] <= t:
                _, _, pub, msg = heapq.heappop(self.queue)
                if pub == "cmd":
                    sim.set_cmd(msg[0], msg[1], t)
                else:
                    pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.0)
            r = self.ref.update(t)
            if r == "next":
                self.pub_next.publish(Empty())
                self.get_logger().info(f"referee: ball {self.ref.ball_idx} done: {self.ref.results[-1]}")
            elif r == "end":
                self.get_logger().info(f"referee: frame over: {self.ref.summary()}")
                break
            if self.video_path and t >= t_vid:
                if writer is None:
                    writer = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 480))
                    import mujoco
                    rr = mujoco.Renderer(sim.m, 480, 640)
                ov = sim.render_view("overview", 640, 480, rr)[..., ::-1].copy()
                right = cv2.resize(self.last_dbg, (640, 480)) if self.last_dbg is not None else np.zeros((480, 640, 3), np.uint8)
                frame = np.hstack([ov, right])
                cv2.putText(frame, f"sim t={t:5.1f}s  robot: {self.ref.robot_state}  ball {self.ref.ball_idx + 1}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                writer.write(frame)
                t_vid += 0.2
            sim.step(5)
            if self.max_rtf > 0:
                lag = sim.d.time / self.max_rtf - (time.time() - wall0)
                if lag > 0:
                    time.sleep(lag)
        if writer is not None:
            writer.release()
        out = dict(seed=self.seed, mount=self.ws.mount.name, ball=self.ws.ball.name, pins=self.ws.pins.name,
                   crr=self.ws.crr, sim_time=sim.d.time, wall_time=time.time() - wall0, cmd_msgs=self.cmd_rx,
                   **self.ref.summary())
        if self.results_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.results_path)), exist_ok=True)
            with open(self.results_path, "w") as f:
                json.dump(out, f, default=float, indent=1)
        self.get_logger().info("RESULT " + json.dumps(out, default=float))


def main():
    rclpy.init()
    node = SimNode()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    node.sim.close()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
