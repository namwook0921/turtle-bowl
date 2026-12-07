"""Safety filter between the bowler and the motors (real robot; bat_real.launch.py wires it).

sub  /bowl/cmd_vel_raw (geometry_msgs/Twist)  the bowler's command (the launch remaps its /cmd_vel here)
     /scan (LaserScan, sensor QoS)            forward guard
     /bowl/estop (std_msgs/Empty)             latch zero output:  ros2 topic pub --once /bowl/estop std_msgs/msg/Empty
     /bowl/resume (std_msgs/Empty)            clear the latch
pub  /cmd_vel (geometry_msgs/Twist, 20 Hz)    the filtered command; zero Twist on shutdown
     /bowl/safety (std_msgs/String, ~2 Hz)    JSON {reason: ok|estop|watchdog|front|clamped, v, w, speed_scale}
params: max_lin 0.22, max_ang 2.84, speed_scale 1.0, watchdog_s 0.5, front_stop_m 0.15, front_half_deg 35.0
The rules live in safety.py (unit-tested). Topic names are absolute; the launch file remaps them.
"""
import json
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String

from .safety import Safety, SafetyParams


class SafetyNode(Node):
    def __init__(self):
        super().__init__("safety")
        d = SafetyParams()
        kw = {k: self.declare_parameter(k, getattr(d, k)).value for k in d.__dataclass_fields__}
        kw = {k: float(v) for k, v in kw.items()}
        self.core = Safety(SafetyParams(**kw), log=lambda s: self.get_logger().warn(s))
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Twist, "/bowl/cmd_vel_raw", self.on_cmd, rel)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Empty, "/bowl/estop", lambda m: self.core.estop(), rel)
        self.create_subscription(Empty, "/bowl/resume", lambda m: self.core.resume(), rel)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", rel)
        self.pub_status = self.create_publisher(String, "/bowl/safety", rel)
        self.last = (0.0, 0.0)
        self.create_timer(0.05, self.tick)
        self.create_timer(0.5, self.report)
        self.get_logger().info(f"safety: {kw}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, m):
        self.core.on_cmd(self.now(), m.linear.x, m.angular.z)

    def on_scan(self, m):
        self.core.on_scan(self.now(), list(m.ranges), m.angle_min, m.angle_increment)

    def publish(self, v, w):
        c = Twist()
        c.linear.x, c.angular.z = float(v), float(w)
        self.pub_cmd.publish(c)

    def tick(self):
        v, w, _ = self.core.step(self.now())
        self.last = (v, w)
        self.publish(v, w)

    def report(self):
        self.pub_status.publish(String(data=json.dumps(dict(
            reason=self.core.drain_reason(), v=self.last[0], w=self.last[1], speed_scale=self.core.p.speed_scale))))


def main():
    try:        # keep the context alive on Ctrl-C / SIGINT so the final zero Twist can still be sent
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:
        rclpy.init()
    n = SafetyNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    for _ in range(3):              # zero command, even if a second Ctrl-C arrives meanwhile
        try:
            n.publish(0.0, 0.0)
            time.sleep(0.03)
        except BaseException:
            pass
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
