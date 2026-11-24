"""MuJoCo stand-in for the real TurtleBot3 + Pi camera.

Publishes the same topics the real robot does, so perception and bowler nodes
don't know whether they're talking to the sim or the robot:
  /odom                  nav_msgs/Odometry   (from wheel encoders, like the OpenCR firmware)
  /tf                    odom -> base_footprint
  /camera/image_raw      sensor_msgs/Image   rgb8 640x480
  /camera/camera_info    sensor_msgs/CameraInfo
  /camera/depth/image_rect_raw  sensor_msgs/Image 32FC1 metres, 424x240 (publish_depth:=true;
                         a RealSense publishes 16UC1 mm on the same topic, perception reads both)
  /camera/depth/camera_info     sensor_msgs/CameraInfo
  /clock                 sim time (launch other nodes with use_sim_time:=true)
Subscribes:
  /cmd_vel               geometry_msgs/Twist (or TwistStamped with cmd_vel_stamped:=true)
Extra, sim only:
  /sim/ball_pose         geometry_msgs/PointStamped (ground truth, world frame)
  /sim/pins_down         std_msgs/Int32
"""
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Twist, TwistStamped, TransformStamped, PointStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Int32
from tf2_msgs.msg import TFMessage

from .sim.robot_sim import SimRobot
from .sim.scene import RobotParams, SceneParams
from .ros_utils import rgb_to_image, quat_from_yaw


def to_time(t: float) -> Time:
    s = int(t)
    return Time(sec=s, nanosec=int((t - s) * 1e9))


class MujocoBridge(Node):
    def __init__(self):
        super().__init__("mujoco_bridge")
        P = self.declare_parameter
        mode = P("attachment", "none").value            # none | bat
        cam = P("camera_mode", "cover").value           # exposed | cover | raised
        lane = P("lane_distance", 1.0).value
        seed = P("seed", 0).value
        start = P("robot_start", [-0.6, 0.0, 0.0]).value
        ball = P("ball_xy", [0.0, 0.0]).value
        self.dt = P("physics_dt", 0.01).value           # control/physics chunk (s)
        self.cam_period = 1.0 / P("camera_rate", 10.0).value
        self.odom_period = 1.0 / P("odom_rate", 30.0).value
        self.rt_factor = P("real_time_factor", 1.0).value  # 0 = as fast as possible
        self.stamped = P("cmd_vel_stamped", False).value
        self.cmd_timeout = P("cmd_vel_timeout", 0.5).value
        rp = RobotParams(attachment=mode, bat_length=P("bat_length", 0.25).value,
                         bat_mass=P("bat_mass", 0.15).value, camera_mode=cam)
        visual = P("visual", "basic").value             # basic | realistic (wood floor, room, lights)
        self.publish_rgb = P("publish_rgb", True).value
        self.publish_depth = P("publish_depth", False).value
        self.sim = SimRobot(rp, SceneParams(lane_distance=lane, visual=visual, visual_seed=seed),
                            robot_xy=tuple(start[:2]), robot_yaw=start[2], ball_xy=tuple(ball),
                            odom_noise=P("odom_noise", 0.01).value,
                            rng=np.random.default_rng(seed),
                            sensor_noise=P("sensor_noise", False).value,
                            render=self.publish_rgb)

        qos = QoSProfile(depth=10)
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_odom = self.create_publisher(Odometry, "odom", qos)
        self.pub_tf = self.create_publisher(TFMessage, "/tf", qos)
        self.pub_img = self.create_publisher(
            Image, "camera/image_raw",
            QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.pub_info = self.create_publisher(CameraInfo, "camera/camera_info", qos)
        self.pub_depth = self.create_publisher(
            Image, "camera/depth/image_rect_raw",
            QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.pub_depth_info = self.create_publisher(CameraInfo, "camera/depth/camera_info", qos)
        self.pub_ball = self.create_publisher(PointStamped, "sim/ball_pose", qos)
        self.pub_pins = self.create_publisher(Int32, "sim/pins_down", qos)
        if self.stamped:
            self.create_subscription(TwistStamped, "cmd_vel", lambda m: self._cmd(m.twist), qos)
        else:
            self.create_subscription(Twist, "cmd_vel", self._cmd, qos)
        self.last_cmd_t = -1e9
        self.next_cam = 0.0
        self.next_odom = 0.0
        self.wall0 = time.monotonic()
        self.create_timer(self.dt if self.rt_factor > 0 else 0.0005, self._tick,
                          clock=rclpy.clock.Clock(clock_type=rclpy.clock.ClockType.STEADY_TIME))
        ci = self.sim.camera_info()
        self.get_logger().info(f"MuJoCo bridge up: attachment={mode} camera={cam} lane={lane} m visual={visual}, "
                               f"rgb={self.publish_rgb} depth={self.publish_depth}, "
                               f"camera fx={ci['fx']:.1f}, extrinsics={self.sim.camera_extrinsics()}")

    def _cmd(self, tw: Twist):
        self.sim.set_cmd_vel(tw.linear.x, tw.angular.z)
        self.last_cmd_t = self.sim.time

    def _tick(self):
        # keep sim time <= wall time * factor
        if self.rt_factor > 0 and self.sim.time > (time.monotonic() - self.wall0) * self.rt_factor:
            return
        if self.sim.time - self.last_cmd_t > self.cmd_timeout:
            self.sim.set_cmd_vel(0.0, 0.0)          # same safety stop as the real robot
        self.sim.step(self.dt)
        t = self.sim.time
        stamp = to_time(t)
        self.pub_clock.publish(Clock(clock=stamp))
        if t >= self.next_odom:
            self.next_odom += self.odom_period
            self._publish_odom(stamp)
        if t >= self.next_cam:
            self.next_cam += self.cam_period
            self._publish_camera(stamp)

    def _publish_odom(self, stamp):
        x, y, th = self.sim.odom
        q = quat_from_yaw(th)
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, "odom", "base_footprint"
        o.pose.pose.position.x, o.pose.pose.position.y = float(x), float(y)
        (o.pose.pose.orientation.x, o.pose.pose.orientation.y,
         o.pose.pose.orientation.z, o.pose.pose.orientation.w) = q
        o.twist.twist.linear.x, o.twist.twist.angular.z = map(float, self.sim.odom_v)
        self.pub_odom.publish(o)
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, "odom", "base_footprint"
        tf.transform.translation.x, tf.transform.translation.y = float(x), float(y)
        (tf.transform.rotation.x, tf.transform.rotation.y,
         tf.transform.rotation.z, tf.transform.rotation.w) = q
        self.pub_tf.publish(TFMessage(transforms=[tf]))
        bp, _ = self.sim.ball_state()
        b = PointStamped()
        b.header.stamp, b.header.frame_id = stamp, "world"
        b.point.x, b.point.y, b.point.z = map(float, bp)
        self.pub_ball.publish(b)
        self.pub_pins.publish(Int32(data=self.sim.pins_down()))

    @staticmethod
    def _info_msg(ci, stamp, frame):
        info = CameraInfo()
        info.header.stamp, info.header.frame_id = stamp, frame
        info.width, info.height = ci["width"], ci["height"]
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [ci["fx"], 0.0, ci["cx"], 0.0, ci["fy"], ci["cy"], 0.0, 0.0, 1.0]
        info.r = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
        info.p = [ci["fx"], 0.0, ci["cx"], 0.0, 0.0, ci["fy"], ci["cy"], 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def _publish_camera(self, stamp):
        if self.publish_depth:
            z = np.ascontiguousarray(self.sim.depth_image(), dtype=np.float32)
            m = Image()
            m.header.stamp, m.header.frame_id = stamp, "camera_depth_optical_frame"
            m.height, m.width = z.shape
            m.encoding, m.is_bigendian, m.step = "32FC1", 0, z.shape[1] * 4
            m.data = z.tobytes()
            self.pub_depth.publish(m)
            self.pub_depth_info.publish(self._info_msg(self.sim.depth_info(), stamp, "camera_depth_optical_frame"))
        if not self.publish_rgb:
            return
        rgb = self.sim.camera_rgb()
        self.pub_img.publish(rgb_to_image(rgb, stamp, "camera_optical_frame"))
        self.pub_info.publish(self._info_msg(self.sim.camera_info(), stamp, "camera_optical_frame"))


def main():
    rclpy.init()
    n = MujocoBridge()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        n.sim.close()
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
