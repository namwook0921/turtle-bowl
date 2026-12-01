"""Bowler: runs the planner on odometry + perception and drives /cmd_vel.

Subscribes  odom (nav_msgs/Odometry), bowling/ball, bowling/pins, bowling/start (std_msgs/Empty)
Publishes   cmd_vel (Twist, or TwistStamped with cmd_vel_stamped:=true), bowling/state (String)

autostart:=true starts immediately; otherwise publish once to /bowling/start:
  ros2 topic pub --once /bowling/start std_msgs/msg/Empty
"""
import bisect
import math
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist, TwistStamped, PointStamped, PoseArray
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Empty

from .core.planner import BowlingPlanner, PlannerParams, wrap
from .ros_utils import yaw_from_quat, stamp_to_sec


class BowlerNode(Node):
    def __init__(self):
        super().__init__("bowler")
        d = PlannerParams()
        kw = {}
        for k, v in vars(d).items():
            kw[k] = self.declare_parameter(k, v).value
        self.planner = BowlingPlanner(PlannerParams(**kw))
        self.stamped = self.declare_parameter("cmd_vel_stamped", False).value
        self.running = self.declare_parameter("autostart", False).value
        rate = self.declare_parameter("control_rate", 20.0).value
        self.odom_hist = deque(maxlen=400)       # (t, x, y, yaw)
        self.odom_rx = None                      # local arrival time (robot clock may differ)
        self.last_ball = None
        self.create_subscription(Odometry, "odom", self._on_odom, qos_profile_sensor_data)
        self.create_subscription(PointStamped, "bowling/ball", self._on_ball, 10)
        self.create_subscription(PoseArray, "bowling/pins", self._on_pins, 10)
        self.create_subscription(Empty, "bowling/start", self._on_start, 1)
        self.pub_cmd = self.create_publisher(TwistStamped if self.stamped else Twist, "cmd_vel", 10)
        self.pub_state = self.create_publisher(String, "bowling/state", 10)
        self.create_timer(1.0 / rate, self._tick)
        self.last_state = None
        self.get_logger().info(f"bowler ready, mode={kw['mode']}, autostart={self.running}")

    def _on_start(self, _):
        self.get_logger().info("start received")
        self.planner = BowlingPlanner(self.planner.p)
        self.running = True

    def _on_odom(self, m: Odometry):
        p = m.pose.pose
        self.odom_rx = self.get_clock().now().nanoseconds * 1e-9
        self.odom_hist.append((stamp_to_sec(m.header.stamp), p.position.x, p.position.y,
                               yaw_from_quat(p.orientation)))

    def _pose_at(self, t):
        """Odom pose interpolated at time t (images lag odom a little on the real robot)."""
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
        self.last_ball = (stamp_to_sec(m.header.stamp), (m.point.x, m.point.y))

    def _on_pins(self, m: PoseArray):
        if not self.running:
            return
        t = stamp_to_sec(m.header.stamp)
        pose = self._pose_at(t)
        if pose is None:
            return
        ball = self.last_ball[1] if self.last_ball and abs(self.last_ball[0] - t) < 1e-3 else None
        pins = [(p.position.x, p.position.y) for p in m.poses]
        self.planner.add_detections(t, pose, ball, pins)

    def _send(self, v, w):
        tw = Twist()
        tw.linear.x, tw.angular.z = float(v), float(w)
        if self.stamped:
            ts = TwistStamped(); ts.header.stamp = self.get_clock().now().to_msg(); ts.twist = tw
            self.pub_cmd.publish(ts)
        else:
            self.pub_cmd.publish(tw)

    def _tick(self):
        if not self.running or not self.odom_hist:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.odom_rx > 1.0:
            self._send(0.0, 0.0)                 # stale odom: stop
            self.get_logger().warn("odom stale, holding", throttle_duration_sec=2.0)
            return
        v, w = self.planner.update(now, self.odom_hist[-1][1:])
        self._send(v, w)
        st = self.planner.state
        if st != self.last_state:
            self.get_logger().info(f"state -> {st}")
            self.last_state = st
            self.pub_state.publish(String(data=st))
            if st in ("DONE", "FAILED"):
                self._send(0.0, 0.0)
                self.running = False


def main():
    rclpy.init()
    n = BowlerNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            n._send(0.0, 0.0)
        except Exception:
            pass
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
