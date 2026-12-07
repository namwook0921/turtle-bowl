"""Ball-only ram (no pins): face the ball, drive through it, stop.

Subscribes  odom (nav_msgs/Odometry), bowling/ball (PointStamped, base_footprint), bowling/start (Empty)
Publishes   cmd_vel (Twist, or TwistStamped with cmd_vel_stamped:=true), bowling/state (String)

Stops the robot when: it has driven ball distance + overshoot, max_distance, ram_timeout,
odometry stops arriving (odom_timeout, 1 s), or Ctrl+C. Publish /bowling/start again to repeat.
  ros2 topic pub --once /bowling/start std_msgs/msg/Empty
"""
import bisect
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist, TwistStamped, PointStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Empty

from .core.ram_ball import BallRammer, RamParams, wrap
from .ros_utils import yaw_from_quat, stamp_to_sec


class RamBallNode(Node):
    def __init__(self):
        super().__init__("ram_ball")
        kw = {k: self.declare_parameter(k, v).value for k, v in vars(RamParams()).items()}
        kw["ram_speed"] = min(float(kw["ram_speed"]), 0.22)
        self.rb = BallRammer(RamParams(**kw))
        self.stamped = self.declare_parameter("cmd_vel_stamped", False).value
        self.running = False
        autostart = self.declare_parameter("autostart", False).value
        self.odom_hist = deque(maxlen=400)       # (t, x, y, yaw), t = robot's header stamp
        self.odom_rx = None                      # local time the last odom arrived
        self.odom_timeout = self.declare_parameter("odom_timeout", 1.0).value
        # best effort matches both reliable and best-effort odom publishers
        self.create_subscription(Odometry, "odom", self._on_odom, qos_profile_sensor_data)
        self.create_subscription(PointStamped, "bowling/ball", self._on_ball, 10)
        self.create_subscription(Empty, "bowling/start", self._on_start, 1)
        self.pub_cmd = self.create_publisher(TwistStamped if self.stamped else Twist, "cmd_vel", 10)
        self.pub_state = self.create_publisher(String, "bowling/state", 10)
        self.create_timer(0.05, self._tick)
        self.n_log = 0
        if autostart:
            self._on_start(None)
        self.get_logger().info(f"ram_ball ready: ram_speed={kw['ram_speed']} m/s, overshoot={kw['overshoot']} m, "
                               f"max_distance={kw['max_distance']} m. Waiting for /bowling/start")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_start(self, _):
        self.get_logger().info("start received")
        self.rb.reset(self._now())
        self.n_log = 0
        self.running = True

    def _on_odom(self, m: Odometry):
        p = m.pose.pose
        self.odom_rx = self._now()
        self.odom_hist.append((stamp_to_sec(m.header.stamp), p.position.x, p.position.y,
                               yaw_from_quat(p.orientation)))

    def _pose_at(self, t):
        """Odom pose interpolated at time t (camera frames lag odom a little)."""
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
            # header stamps come from the robot's clock, which may not match this PC's:
            # interpolate odom with the stamp, but time the controller with the local clock
            pose = self._pose_at(stamp_to_sec(m.header.stamp))
            self.rb.add_ball(self._now(), pose, (m.point.x, m.point.y))

    def _send(self, v, w):
        tw = Twist()
        tw.linear.x, tw.angular.z = float(v), float(w)
        if self.stamped:
            ts = TwistStamped(); ts.header.stamp = self.get_clock().now().to_msg(); ts.twist = tw
            self.pub_cmd.publish(ts)
        else:
            self.pub_cmd.publish(tw)

    def _tick(self):
        if not self.running:
            return
        if not self.odom_hist:
            self._send(0.0, 0.0)
            self.get_logger().warn("no odom yet, holding", throttle_duration_sec=2.0)
            return
        now = self._now()
        if now - self.odom_rx > self.odom_timeout:
            self._send(0.0, 0.0)
            if self.rb.state in ("TURN", "SETTLE", "RAM"):
                self.get_logger().error("odom stale while moving: aborting")
                self.rb.state = "FAILED"
            else:
                self.get_logger().warn("odom stale, holding", throttle_duration_sec=2.0)
            return
        v, w = self.rb.update(now, self.odom_hist[-1][1:])
        self._send(v, w)
        while self.n_log < len(self.rb.log):
            self.get_logger().info(self.rb.log[self.n_log])
            self.n_log += 1
            self.pub_state.publish(String(data=self.rb.state))
        if self.rb.state in ("DONE", "FAILED"):
            self._send(0.0, 0.0)
            self.running = False
            self.get_logger().info(f"{self.rb.state}. Publish /bowling/start to go again.")


def main():
    # Handle Ctrl+C ourselves so the context is still alive to publish the stop command.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    n = RamBallNode()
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
