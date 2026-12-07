"""Workstation node: webcam frames -> ball and pin detections (classical CV, vision.py).

sub  <image_topic> (sensor_msgs/CompressedImage if `compressed`, else Image)
     <camera_info_topic> (sensor_msgs/CameraInfo)
pub  /bowl/detections (std_msgs/String, JSON; positions in base_footprint at the image stamp)
     /bowl/debug/compressed (annotated frame, a few Hz)
"""
import json
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String

from .vision import Vision, VisionParams


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("bowl_perception")
        d = VisionParams()
        P = lambda n, v: self.declare_parameter(n, v).value
        ball_hsv = P("ball_hsv", [int(x) for r in d.ball_hsv for x in r])
        band_hsv = P("band_hsv", [int(x) for r in d.band_hsv for x in r])
        p = VisionParams(
            cam_x=P("cam_x", d.cam_x), cam_y=P("cam_y", d.cam_y), cam_z=P("cam_z", d.cam_z),
            cam_pitch_up_deg=P("cam_pitch_up_deg", d.cam_pitch_up_deg), cam_roll_deg=P("cam_roll_deg", d.cam_roll_deg),
            ball_radius=P("ball_radius", d.ball_radius), ball_r_bias_px=P("ball_r_bias_px", d.ball_r_bias_px),
            ball_offaxis=P("ball_offaxis", d.ball_offaxis),
            ball_hsv=[ball_hsv[i:i + 6] for i in range(0, len(ball_hsv), 6)],
            pin_height=P("pin_height", d.pin_height), pin_width=P("pin_width", d.pin_width),
            band_z=P("band_z", d.band_z), band_width=P("band_width", d.band_width),
            pin_solid=P("pin_solid", d.pin_solid), pin_scaled=P("pin_scaled", d.pin_scaled),
            pin_knob_h=P("pin_knob_h", d.pin_knob_h), pin_width_ratio=[float(x) for x in P("pin_width_ratio", list(d.pin_width_ratio))],
            band_hsv=[band_hsv[i:i + 6] for i in range(0, len(band_hsv), 6)])
        self.vision = Vision(p)
        self.compressed = P("compressed", True)
        image_topic = P("image_topic", "/image_raw/compressed" if self.compressed else "/image_raw")
        info_topic = P("camera_info_topic", "/camera_info")
        self.debug_hz = P("debug_hz", 5.0)
        self.have_info = False
        # newest frame only: a late frame is worth less than the next one
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(CameraInfo, info_topic, self.on_info, q)
        self.create_subscription(CompressedImage if self.compressed else Image, image_topic, self.on_image, q)
        self.pub = self.create_publisher(String, "/bowl/detections", 10)
        self.pub_dbg = self.create_publisher(CompressedImage, "/bowl/debug/compressed", 2)
        self.t_dbg = 0.0
        self.n = 0
        self.proc_ms = []
        self.get_logger().info(f"perception: {image_topic} (+{info_topic}), mount z={p.cam_z} pitch_up={p.cam_pitch_up_deg}")

    def on_info(self, msg):
        if msg.k[0] <= 0:
            return
        self.vision.set_camera(np.array(msg.k).reshape(3, 3), np.array(msg.d), msg.width, msg.height)
        if not self.have_info:
            self.get_logger().info(f"camera_info: fx={msg.k[0]:.1f} cx={msg.k[2]:.1f} cy={msg.k[5]:.1f} d={list(msg.d)}")
        self.have_info = True

    def on_image(self, msg):
        if not self.have_info:
            return
        t0 = time.time()
        if self.compressed:
            bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        else:
            a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
            bgr = cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else a
        if bgr is None:
            return
        res = self.vision.process(bgr)
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        out = dict(stamp=st, ball=res["ball"].as_dict() if res["ball"] else None,
                   pins=[d.as_dict() for d in res["pins"]],
                   head=res["head"].as_dict() if res["head"] else None)
        self.pub.publish(String(data=json.dumps(out)))
        self.proc_ms.append((time.time() - t0) * 1000)
        self.n += 1
        now = time.time()
        if self.debug_hz > 0 and now - self.t_dbg > 1.0 / self.debug_hz and self.pub_dbg.get_subscription_count() > 0:
            self.t_dbg = now
            ok, jpg = cv2.imencode(".jpg", Vision.draw(res), [cv2.IMWRITE_JPEG_QUALITY, 70])
            c = CompressedImage()
            c.header = msg.header
            c.format = "jpeg"
            c.data = jpg.tobytes()
            self.pub_dbg.publish(c)
        if self.n % 200 == 0:
            self.get_logger().info(f"{self.n} frames, processing {np.mean(self.proc_ms[-200:]):.1f} ms/frame")


def main():
    rclpy.init()
    n = PerceptionNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
