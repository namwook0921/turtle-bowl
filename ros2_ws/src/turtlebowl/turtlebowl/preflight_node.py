"""`ros2 run turtlebowl preflight`: listen for `listen_s` (6) seconds, print a PASS/WARN/FAIL table, exit 0/1.
Run it with the Pi's bringup + camera and the workstation's perception running (bowler optional).
It publishes nothing (it only creates a /cmd_vel publisher to count who is listening).

sub  /odom  /scan  <image_topic>  <camera_info_topic>  /bowl/detections  /bowl/state  (sensor QoS: matches any publisher)
params: listen_s 6.0, odom_topic, scan_topic, image_topic /image_raw/compressed, camera_info_topic /camera_info,
        cmd_vel_topic /cmd_vel   (set them for namespaced robots: -p image_topic:=/tb3_1/image_raw/compressed ...)
The decisions are in preflight.py.
"""
import json
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, LaserScan
from std_msgs.msg import String

from .preflight import evaluate, exit_code, format_table, median, rate_hz


def mean_brightness(jpeg_bytes):
    """Mean HSV V of a JPEG; None if it cannot be decoded."""
    try:
        import cv2
        import numpy as np
        bgr = cv2.imdecode(np.frombuffer(bytes(jpeg_bytes), np.uint8), cv2.IMREAD_COLOR)
        return None if bgr is None else float(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    except Exception:
        return None


class PreflightNode(Node):
    def __init__(self):
        super().__init__("preflight")
        P = lambda n, v: self.declare_parameter(n, v).value
        self.listen_s = float(P("listen_s", 6.0))
        self.topics = dict(odom=P("odom_topic", "/odom"), scan=P("scan_topic", "/scan"),
                           image=P("image_topic", "/image_raw/compressed"), info=P("camera_info_topic", "/camera_info"),
                           det="/bowl/detections", state="/bowl/state", cmd_vel=P("cmd_vel_topic", "/cmd_vel"))
        t = self.topics
        self.times = {k: [] for k in ("odom", "scan", "image", "det", "state")}
        self.ages, self.info, self.last_det, self.last_jpeg = [], None, None, None
        sd = qos_profile_sensor_data
        self.create_subscription(Odometry, t["odom"], lambda m: self.hit("odom"), sd)
        self.create_subscription(LaserScan, t["scan"], lambda m: self.hit("scan"), sd)
        self.create_subscription(CompressedImage, t["image"], self.on_image, sd)
        self.create_subscription(CameraInfo, t["info"], self.on_info, sd)
        self.create_subscription(String, t["det"], self.on_det, sd)
        self.create_subscription(String, t["state"], lambda m: self.hit("state"), sd)
        self.pub_cmd = self.create_publisher(Twist, t["cmd_vel"], QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.t0 = time.time()
        self.done, self.code = False, 1
        self.create_timer(0.25, self.check_done)
        self.get_logger().info(f"preflight: listening for {self.listen_s:.0f} s ...")

    def hit(self, key):
        self.times[key].append(time.time())

    def on_image(self, m):
        self.hit("image")
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if st > 0:
            self.ages.append(time.time() - st)
        self.last_jpeg = m.data

    def on_info(self, m):
        self.info = dict(fx=float(m.k[0]), cx=float(m.k[2]), cy=float(m.k[5]), width=int(m.width), height=int(m.height))

    def on_det(self, m):
        self.hit("det")
        try:
            self.last_det = json.loads(m.data)
        except ValueError:
            pass

    def measurements(self):
        m = {f"{k}_hz": rate_hz(v) for k, v in self.times.items()}
        m.update(image_age_s=median(self.ages), info=self.info, last_det=self.last_det, topics=self.topics,
                 cmd_vel_subs=self.pub_cmd.get_subscription_count(),
                 brightness=None if self.last_jpeg is None else mean_brightness(self.last_jpeg))
        return m

    def check_done(self):
        if self.done or time.time() - self.t0 < self.listen_s:
            return
        rows = evaluate(self.measurements())
        print("\n" + format_table(rows) + "\n", flush=True)
        self.code, self.done = exit_code(rows), True


def main():
    rclpy.init()
    n = PreflightNode()
    try:
        while rclpy.ok() and not n.done:
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    code = n.code
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
