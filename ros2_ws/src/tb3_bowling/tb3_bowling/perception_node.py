"""Ball + pin perception node. Same node for MuJoCo and the real Pi camera.

Subscribes
  camera/image_raw        sensor_msgs/Image            (or .../compressed with compressed:=true)
  camera/camera_info      sensor_msgs/CameraInfo       (intrinsics; falls back to params)
Publishes (all stamped with the image time, frame base_footprint)
  bowling/ball            geometry_msgs/PointStamped   only when the ball is seen
  bowling/pins            geometry_msgs/PoseArray      pin foot points, every frame (may be empty)
  bowling/debug_image     sensor_msgs/Image            bgr8 overlay, for rqt_image_view
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo, CompressedImage
from geometry_msgs.msg import PointStamped, PoseArray, Pose

from .core.perception import Detector, PerceptionParams
from .ros_utils import image_to_rgb, compressed_to_rgb, rgb_to_image


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("bowling_perception")
        d = PerceptionParams()
        P = lambda name, default: self.declare_parameter(name, default).value
        p = PerceptionParams(
            fx=P("fx", d.fx), fy=P("fy", d.fy), cx=P("cx", d.cx), cy=P("cy", d.cy),
            cam_x=P("cam_x", d.cam_x), cam_y=P("cam_y", d.cam_y), cam_z=P("cam_z", d.cam_z),
            cam_pitch_deg=P("cam_pitch_deg", d.cam_pitch_deg),
            ball_radius=P("ball_radius", d.ball_radius),
            ball_hsv_lo=tuple(P("ball_hsv_lo", list(d.ball_hsv_lo))),
            ball_hsv_hi=tuple(P("ball_hsv_hi", list(d.ball_hsv_hi))),
            ball_min_area=P("ball_min_area", d.ball_min_area),
            ball_min_circularity=P("ball_min_circularity", d.ball_min_circularity),
            pin_s_max=P("pin_s_max", d.pin_s_max), pin_v_min=P("pin_v_min", d.pin_v_min),
            pin_min_area=P("pin_min_area", d.pin_min_area),
            pin_min_aspect=P("pin_min_aspect", d.pin_min_aspect),
            max_range=P("max_range", d.max_range),
        )
        self.use_camera_info = P("use_camera_info", True)
        self.publish_debug = P("publish_debug", True)
        self.frame = P("base_frame", "base_footprint")
        self.det = Detector(p)
        sensor_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        if P("compressed", False):
            self.create_subscription(CompressedImage, "camera/image_raw/compressed",
                                     lambda m: self._on_image(m, compressed_to_rgb(m)), sensor_qos)
        else:
            self.create_subscription(Image, "camera/image_raw",
                                     lambda m: self._on_image(m, image_to_rgb(m)), sensor_qos)
        self.create_subscription(CameraInfo, "camera/camera_info", self._on_info, 10)
        self.pub_ball = self.create_publisher(PointStamped, "bowling/ball", 10)
        self.pub_pins = self.create_publisher(PoseArray, "bowling/pins", 10)
        self.pub_dbg = self.create_publisher(Image, "bowling/debug_image", 2)
        self.have_info = False
        self.n = 0

    def _on_info(self, m: CameraInfo):
        if self.use_camera_info and m.k[0] > 0 and not self.have_info:
            self.det.set_intrinsics(m.k[0], m.k[4], m.k[2], m.k[5])
            self.have_info = True
            self.get_logger().info(f"intrinsics from camera_info: fx={m.k[0]:.1f} cx={m.k[2]:.1f} cy={m.k[5]:.1f}")

    def _on_image(self, msg, rgb):
        d = self.det.detect(rgb)
        stamp = msg.header.stamp
        if d.ball is not None:
            b = PointStamped()
            b.header.stamp, b.header.frame_id = stamp, self.frame
            b.point.x, b.point.y, b.point.z = d.ball[0], d.ball[1], self.det.p.ball_radius
            self.pub_ball.publish(b)
        pa = PoseArray()
        pa.header.stamp, pa.header.frame_id = stamp, self.frame
        for (x, y) in d.pins:
            ps = Pose(); ps.position.x, ps.position.y = x, y; ps.orientation.w = 1.0
            pa.poses.append(ps)
        self.pub_pins.publish(pa)
        if self.publish_debug and self.pub_dbg.get_subscription_count() > 0:
            self.pub_dbg.publish(rgb_to_image(self.det.debug_image(rgb, d), stamp, msg.header.frame_id, "bgr8"))
        self.n += 1
        if self.n % 50 == 1:
            self.get_logger().info(f"frame {self.n}: ball={d.ball and tuple(round(v, 2) for v in d.ball)} pins={len(d.pins)}")


def main():
    rclpy.init()
    n = PerceptionNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
