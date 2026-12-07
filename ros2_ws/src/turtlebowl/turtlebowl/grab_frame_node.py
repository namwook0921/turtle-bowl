"""Save camera frames + calibration for offline colour tuning on the workstation, then exit.

  ros2 run turtlebowl grab_frame --ros-args -p out_dir:=frames -p n:=3 -p period_s:=1.0
sub  image_topic (CompressedImage, default /image_raw/compressed)   camera_info_topic (/camera_info)
out  <out_dir>/frame_0.jpg ... frame_<n-1>.jpg   (the camera's own JPEG bytes when format says jpeg)
     <out_dir>/camera_info.json  {"K": [9 floats], "D": [...], "width": w, "height": h}
Give floats for period_s (1.0, not 1). Frames are at least period_s apart; the node exits once all n frames and the camera_info are saved.
Move the ball / pins between frames (period_s) to get several lighting and distance samples.
"""
import json
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage


def is_jpeg(fmt):
    return "jpeg" in (fmt or "").lower() or "jpg" in (fmt or "").lower()


def frame_path(out_dir, k):
    return os.path.join(out_dir, f"frame_{k}.jpg")


def info_dict(k, d, width, height):
    return {"K": [float(x) for x in k], "D": [float(x) for x in d], "width": int(width), "height": int(height)}


def save_frame(path, fmt, data):
    """Write the frame as a JPEG. Raw JPEG bytes if the message is one, otherwise decode and re-encode."""
    data = bytes(data)
    if not is_jpeg(fmt):
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot decode a '{fmt}' frame")
        data = bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
    with open(path, "wb") as f:
        f.write(data)


class GrabFrameNode(Node):
    def __init__(self):
        super().__init__("grab_frame")
        P = lambda n, v: self.declare_parameter(n, v).value
        self.out_dir = str(P("out_dir", "frames"))
        self.n = int(P("n", 1))
        self.period_s = float(P("period_s", 1.0))
        image_topic = P("image_topic", "/image_raw/compressed")
        info_topic = P("camera_info_topic", "/camera_info")
        os.makedirs(self.out_dir, exist_ok=True)
        self.saved = 0
        self.have_info = False
        self.t_last = 0.0
        self.done = False
        self.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data)
        self.create_subscription(CompressedImage, image_topic, self.on_image, qos_profile_sensor_data)
        self.topics = (image_topic, info_topic)
        self.create_timer(5.0, self.nag)
        self.get_logger().info(f"grab_frame: {self.n} frame(s) from {image_topic} into {self.out_dir}/")

    def nag(self):
        if not self.done:
            self.get_logger().warn(f"still waiting: saved {self.saved}/{self.n} frames, camera_info "
                                   f"{'yes' if self.have_info else 'NO'} (topics {self.topics})")

    def on_info(self, m):
        if self.have_info or m.k[0] <= 0:
            return
        with open(os.path.join(self.out_dir, "camera_info.json"), "w") as f:
            json.dump(info_dict(m.k, m.d, m.width, m.height), f, indent=1)
        self.have_info = True
        self.get_logger().info("saved camera_info.json")
        self.check_done()

    def on_image(self, m):
        now = time.time()
        if self.saved >= self.n or now - self.t_last < self.period_s:
            return
        try:
            save_frame(frame_path(self.out_dir, self.saved), m.format, m.data)
        except Exception as e:
            self.get_logger().error(f"frame not saved: {e}")
            return
        self.get_logger().info(f"saved {frame_path(self.out_dir, self.saved)}")
        self.saved += 1
        self.t_last = now
        self.check_done()

    def check_done(self):
        if self.saved >= self.n and self.have_info:
            self.done = True


def main():
    rclpy.init()
    n = GrabFrameNode()
    try:
        while rclpy.ok() and not n.done:
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
