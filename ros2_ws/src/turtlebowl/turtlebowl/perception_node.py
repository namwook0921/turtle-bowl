"""Workstation node: webcam frames -> ball and pin detections (classical CV, vision.py).

sub  <image_topic> (sensor_msgs/CompressedImage if `compressed`, else Image)
     <camera_info_topic> (sensor_msgs/CameraInfo)
pub  /bowl/detections (std_msgs/String, JSON; positions in base_footprint at the image stamp;
                       "target" = the pin to send the ball at, the front pin as seen from the ball)
     /bowl/debug/compressed (annotated frame, a few Hz)
     /bowl/map (sensor_msgs/Image: annotated frame + top-down local map of ball, pins, target, a few Hz)
     /bowl/markers (visualization_msgs/MarkerArray in base_footprint: ball, pins, target, aim line, camera FOV)
View in RViz: ros2 launch turtlebowl view.launch.py  (perception + RViz only, never drives)

calibration_file: a Lab 6 calibration.json (K, dist, image_size). When set, it replaces the
robot's camera_info, whose K is a placeholder (fx = fy = 700) on the lab robots.
"""
import json
import os
import time

import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from geometry_msgs.msg import Point
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from .local_map import draw_local_map, side_by_side
from .vision import Vision, VisionParams


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("bowl_perception")
        d = VisionParams()
        P = lambda n, v: self.declare_parameter(n, v).value
        ball_hsv = P("ball_hsv", [int(x) for r in d.ball_hsv for x in r])
        band_hsv = P("band_hsv", [int(x) for r in d.band_hsv for x in r])
        pin_hsv = P("pin_hsv", [int(x) for r in d.pin_hsv for x in r])
        block_hsv = P("block_hsv", [int(x) for r in d.block_hsv for x in r])
        p = VisionParams(
            cam_x=P("cam_x", d.cam_x), cam_y=P("cam_y", d.cam_y), cam_z=P("cam_z", d.cam_z),
            cam_pitch_up_deg=P("cam_pitch_up_deg", d.cam_pitch_up_deg), cam_roll_deg=P("cam_roll_deg", d.cam_roll_deg),
            ball_radius=P("ball_radius", d.ball_radius),
            ball_hsv=[ball_hsv[i:i + 6] for i in range(0, len(ball_hsv), 6)],
            pin_height=P("pin_height", d.pin_height), pin_width=P("pin_width", d.pin_width),
            band_z=P("band_z", d.band_z), band_width=P("band_width", d.band_width),
            band_hsv=[band_hsv[i:i + 6] for i in range(0, len(band_hsv), 6)],
            pin_mode=P("pin_mode", d.pin_mode), pin_hsv=[pin_hsv[i:i + 6] for i in range(0, len(pin_hsv), 6)],
            knob_height=P("knob_height", d.knob_height), knob_width=P("knob_width", d.knob_width),
            foot_width=P("foot_width", d.foot_width),
            block_hsv=[block_hsv[i:i + 6] for i in range(0, len(block_hsv), 6)],
            block_min_area=P("block_min_area", d.block_min_area))
        self.vision = Vision(p)
        self.compressed = P("compressed", True)
        image_topic = P("image_topic", "/image_raw/compressed" if self.compressed else "/image_raw")
        info_topic = P("camera_info_topic", "/camera_info")
        self.debug_hz = P("debug_hz", 5.0)
        self.have_info = False
        self.calib = None
        calib_file = os.path.expanduser(P("calibration_file", ""))
        if calib_file:
            with open(calib_file) as f:
                c = json.load(f)
            self.calib = (np.array(c["K"], float), np.array(c["dist"], float).ravel(), tuple(c["image_size"]))
            self.get_logger().info(f"calibration from {calib_file}: fx={self.calib[0][0, 0]:.1f} "
                                   f"cx={self.calib[0][0, 2]:.1f} cy={self.calib[0][1, 2]:.1f} (camera_info K ignored)")
        # newest frame only: a late frame is worth less than the next one
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(CameraInfo, info_topic, self.on_info, q)
        self.create_subscription(CompressedImage if self.compressed else Image, image_topic, self.on_image, q)
        self.pub = self.create_publisher(String, "/bowl/detections", 10)
        self.pub_dbg = self.create_publisher(CompressedImage, "/bowl/debug/compressed", 2)
        self.pub_map = self.create_publisher(Image, "/bowl/map", 2)
        self.pub_mk = self.create_publisher(MarkerArray, "/bowl/markers", 2)
        self.marker_frame = P("marker_frame", "base_footprint")
        self.t_map = 0.0
        self.t_dbg = 0.0
        self.n = 0
        self.proc_ms = []
        self.get_logger().info(f"perception: {image_topic} (+{info_topic}), mount z={p.cam_z} pitch_up={p.cam_pitch_up_deg}")

    def on_info(self, msg):
        if self.calib is not None:
            K, D, (w, h) = self.calib
            if (msg.width, msg.height) != (w, h) and msg.width > 0:
                self.get_logger().error(f"calibration is for {w}x{h} but the camera sends {msg.width}x{msg.height}",
                                        throttle_duration_sec=10.0)
                return
            self.vision.set_camera(K, D, w, h)
            self.have_info = True
            return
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
                   head=res["head"].as_dict() if res["head"] else None,
                   target=res["target"].as_dict() if res["target"] else None,
                   red_blocks=res.get("blocks", []))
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
        if self.debug_hz > 0 and now - self.t_map > 1.0 / self.debug_hz:
            self.t_map = now
            if self.pub_mk.get_subscription_count() > 0:
                self.pub_mk.publish(self.markers(res, bgr.shape[1]))
            if self.pub_map.get_subscription_count() > 0:
                vp = self.vision.p
                m = draw_local_map(res["ball"], res["pins"], res["target"], K=self.vision.K, image_width=bgr.shape[1],
                                   cam=(vp.cam_x, vp.cam_y), ball_radius=vp.ball_radius, pin_radius=vp.pin_width / 2)
                img = np.ascontiguousarray(side_by_side(Vision.draw(res), m))
                im = Image()
                im.header = msg.header
                im.header.frame_id = "camera"
                im.height, im.width = img.shape[:2]
                im.encoding = "bgr8"
                im.step = im.width * 3
                im.data = img.tobytes()
                self.pub_map.publish(im)
        if self.n % 200 == 0:
            self.get_logger().info(f"{self.n} frames, processing {np.mean(self.proc_ms[-200:]):.1f} ms/frame")


    def markers(self, res, width):
        """Ball, pins, target and the camera's field of view, in base_footprint. Stamp 0 = 'latest
        TF', so RViz never waits for TF at an image stamp from the robot's (maybe skewed) clock."""
        vp = self.vision.p
        out = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        out.markers.append(clear)

        def mk(ns, i, typ, rgba, x=0.0, y=0.0, z=0.0, sx=0.01, sy=0.01, sz=0.01):
            m = Marker()
            m.header.frame_id = self.marker_frame
            m.ns, m.id, m.type, m.action = ns, i, typ, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = float(sx), float(sy), float(sz)
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            out.markers.append(m)
            return m

        def text(ns, i, s, x, y, z, rgba):
            m = mk(ns, i, Marker.TEXT_VIEW_FACING, rgba, x, y, z, sz=0.05)
            m.text = s

        b, tg = res["ball"], res["target"]
        if b is not None:
            r = vp.ball_radius
            mk("ball", 0, Marker.SPHERE, (0.15, 0.35, 1.0, 1.0), b.x, b.y, r, 2 * r, 2 * r, 2 * r)
            text("ball", 1, f"ball {b.range:.2f} m", b.x, b.y, 2 * r + 0.06, (0.6, 0.75, 1.0, 1.0))
        for i, q in enumerate(res["pins"]):
            mk("pins", i, Marker.CYLINDER, (0.9, 0.1, 0.1, 1.0), q.x, q.y, vp.pin_height / 2,
               vp.pin_width, vp.pin_width, vp.pin_height)
        if tg is not None:
            mk("target", 0, Marker.CYLINDER, (1.0, 0.85, 0.0, 0.5), tg.x, tg.y, 0.005,
               vp.pin_width + 0.05, vp.pin_width + 0.05, 0.01)
            text("target", 1, f"target ({tg.x:.2f}, {tg.y:+.2f})", tg.x, tg.y, vp.pin_height + 0.06, (1.0, 0.85, 0.0, 1.0))
            if b is not None:
                a = mk("target", 2, Marker.ARROW, (1.0, 0.85, 0.0, 1.0), sx=0.012, sy=0.03, sz=0.04)
                a.points = [Point(x=b.x, y=b.y, z=0.01), Point(x=tg.x, y=tg.y, z=0.01)]
        K = self.vision.K
        if K is not None:
            fov = mk("fov", 0, Marker.LINE_LIST, (0.6, 0.6, 0.4, 0.8), sx=0.005)
            c = Point(x=vp.cam_x, y=vp.cam_y, z=0.0)
            for a_ in (math.atan2(K[0, 2], K[0, 0]), -math.atan2(width - K[0, 2], K[0, 0])):
                fov.points += [c, Point(x=vp.cam_x + 3 * math.cos(a_), y=vp.cam_y + 3 * math.sin(a_), z=0.0)]
        return out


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
