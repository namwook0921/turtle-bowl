"""Ball-only bat demo (no pins): drive up beside the ball and spin so the printed bat hits it.

Subscribes  odom (nav_msgs/Odometry, unless use_odom:=false), bowling/ball (PointStamped,
            base_footprint), bowling/start (Empty)
Publishes   cmd_vel (Twist, or TwistStamped with cmd_vel_stamped:=true), bowling/state (String)

The ball must be in the camera view when /bowling/start arrives. The ball is hit along the
line from the robot through the ball (aim_deg turns it, + = left). See core/bat_demo.py.

use_odom:=false: the robot's pose is dead reckoned from the commands this node sends (the
TB3 follows cmd_vel closely at these speeds). Use it when /odom is missing or stale.

Stops the robot on DONE/FAILED, when odometry stops arriving (odom_timeout, with use_odom),
or Ctrl+C. Publish /bowling/start again to repeat:
  ros2 topic pub -w 1 --once /bowling/start std_msgs/msg/Empty
"""
import bisect
import math
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist, TwistStamped, PointStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Empty

from .core.bat_demo import BatStriker, BatParams, wrap
from .ros_utils import yaw_from_quat, stamp_to_sec

TB3_MAX_LIN, TB3_MAX_ANG = 0.22, 2.84
DT = 0.05


class BatDemoNode(Node):
    def __init__(self):
        super().__init__("bat_demo")
        kw = {k: self.declare_parameter(k, v).value for k, v in vars(BatParams()).items()}
        kw["w_swing"] = min(float(kw["w_swing"]), TB3_MAX_ANG)
        self.bs = BatStriker(BatParams(**kw))
        self.stamped = self.declare_parameter("cmd_vel_stamped", False).value
        self.use_odom = self.declare_parameter("use_odom", True).value
        self.odom_timeout = self.declare_parameter("odom_timeout", 1.0).value
        self.running = False
        self.odom_hist = deque(maxlen=400)       # (t, x, y, yaw), t = robot's header stamp
        self.odom_rx = None
        self.dr = [0.0, 0.0, 0.0]                # dead-reckoned pose (use_odom:=false)
        self.last_cmd = (0.0, 0.0)
        if self.use_odom:
            self.create_subscription(Odometry, "odom", self._on_odom, qos_profile_sensor_data)
        self.create_subscription(PointStamped, "bowling/ball", self._on_ball, 10)
        self.create_subscription(Empty, "bowling/start", self._on_start, 1)
        self.pub_cmd = self.create_publisher(TwistStamped if self.stamped else Twist, "cmd_vel", 10)
        self.pub_state = self.create_publisher(String, "bowling/state", 10)
        self.create_timer(DT, self._tick)
        self.n_log = 0
        self.get_logger().info(
            f"bat_demo ready: bat tip {kw['bat_tip_r']} m, strike at {kw['hit_r']} m, swing {kw['w_swing']} rad/s, "
            f"aim {kw['aim_deg']} deg, trim {kw['launch_trim_deg']} deg, use_odom={self.use_odom}. "
            f"Waiting for /bowling/start")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_start(self, _):
        self.get_logger().info("start received")
        self.bs.reset(self._now())
        self.n_log = 0
        self.dr = [0.0, 0.0, 0.0]
        self.running = True

    def _on_odom(self, m: Odometry):
        p = m.pose.pose
        self.odom_rx = self._now()
        self.odom_hist.append((stamp_to_sec(m.header.stamp), p.position.x, p.position.y,
                               yaw_from_quat(p.orientation)))

    def _pose(self):
        if not self.use_odom:
            return tuple(self.dr)
        return self.odom_hist[-1][1:] if self.odom_hist else None

    def _pose_at(self, t):
        """Odom pose interpolated at the image time (camera frames lag odom a little)."""
        if not self.use_odom:
            return tuple(self.dr)     # frames are only used while stopped
        if not self.odom_hist:
            return None
        ts = [h[0] for h in self.odom_hist]
        i = bisect.bisect_left(ts, t)
        if i <= 0:
            return self.odom_hist[0][1:]
        if i >= len(ts):
            return self.odom_hist[-1][1:]
        a, b = self.odom_hist[i - 1], self.odom_hist[i]
        f = (t - a[0]) / max(1e-9, b[0] - a[0])
        return (a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * wrap(b[3] - a[3]))

    def _on_ball(self, m: PointStamped):
        if self.running:
            # the stamp is the robot's clock (may differ from this PC's): it picks the odom pose,
            # the controller itself runs on local time
            self.bs.add_ball(self._now(), self._pose_at(stamp_to_sec(m.header.stamp)), (m.point.x, m.point.y))

    def _send(self, v, w):
        v = max(-TB3_MAX_LIN, min(TB3_MAX_LIN, float(v)))
        w = max(-TB3_MAX_ANG, min(TB3_MAX_ANG, float(w)))
        self.last_cmd = (v, w)
        tw = Twist()
        tw.linear.x, tw.angular.z = v, w
        if self.stamped:
            ts = TwistStamped(); ts.header.stamp = self.get_clock().now().to_msg(); ts.twist = tw
            self.pub_cmd.publish(ts)
        else:
            self.pub_cmd.publish(tw)

    def _integrate(self):
        v, w = self.last_cmd
        x, y, th = self.dr
        th2 = th + w * DT / 2
        self.dr = [x + v * DT * math.cos(th2), y + v * DT * math.sin(th2), wrap(th + w * DT)]

    def _tick(self):
        if not self.running:
            return
        if not self.use_odom:
            self._integrate()
        elif not self.odom_hist:
            self._send(0.0, 0.0)
            self.get_logger().warn("no odom yet, holding (try use_odom:=false)", throttle_duration_sec=2.0)
            return
        elif self._now() - self.odom_rx > self.odom_timeout:
            self._send(0.0, 0.0)
            if self.bs.state not in ("WAIT_BALL", "DONE", "FAILED"):
                self.get_logger().error("odom stale while moving: aborting (try use_odom:=false)")
                self.bs.state = "FAILED"
            else:
                self.get_logger().warn("odom stale, holding (try use_odom:=false)", throttle_duration_sec=2.0)
            return
        v, w = self.bs.update(self._now(), self._pose())
        self._send(v, w)
        while self.n_log < len(self.bs.log):
            self.get_logger().info(self.bs.log[self.n_log])
            self.n_log += 1
            self.pub_state.publish(String(data=self.bs.state))
        if self.bs.state in ("DONE", "FAILED"):
            self._send(0.0, 0.0)
            self.running = False
            self.get_logger().info(f"{self.bs.state}. Put the ball back and publish /bowling/start to go again.")


def main():
    # Handle Ctrl+C ourselves so the context is still alive to publish the stop command.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    n = BatDemoNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            for _ in range(3):
                n._send(0.0, 0.0)
        except Exception:
            pass
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
