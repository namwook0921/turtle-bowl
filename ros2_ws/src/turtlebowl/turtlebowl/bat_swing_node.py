"""One practice swing of the bat, open loop on odometry: for calibrating how the bat throws.

Put the robot down with the ball beside it on the right: ball centre 33.5 cm from the middle
of the wheel axle (so it meets the bat 1.5 cm in from the 35 cm tip) and about 6.5 cm ahead of
the axle line (2 cm in front of the bat's face). That is rho_nominal in config/bat.yaml.
Then

    ros2 run turtlebowl bat_swing

turns the robot clockwise by `backswing_deg` (the bat moves away from the ball), waits, and
spins counter-clockwise at `w_swing` until it is `follow_deg` past where it started, then
stops. It is the same swing as tools/bat_strike.py in sim and as BatGame's BACKSWING + SWING.

Before it starts, mark the floor under the middle of the axle and under the ball. Measure
where the ball goes against the TANGENT: the line through the ball's mark, at right angles to
the line from the robot's mark to the ball's mark. How far left of that line the ball is at
0.2, 0.32, 0.44 and 0.6 m along it is what `strike_y` in config/robot_bat.yaml holds.

Keep feet, cables and pins out of the bat's 35 cm circle.

sub  /odom (nav_msgs/Odometry)      pub  /cmd_vel (geometry_msgs/Twist, 20 Hz)
"""
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy


class BatSwing(Node):
    def __init__(self):
        super().__init__("bat_swing")
        P = lambda n, d: self.declare_parameter(n, d).value
        self.back = math.radians(P("backswing_deg", 150.0))
        self.follow = math.radians(P("follow_deg", 50.0))
        self.w_back = P("w_backswing", 1.5)
        self.w_swing = P("w_swing", 2.6)         # apple's motors ignore faster spins (tools/spin_probe.py)
        self.pause = P("pause_s", 0.8)
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Odometry, "/odom", self.on_odom, rel)
        self.pub = self.create_publisher(Twist, "/cmd_vel", rel)
        self.yaw_cum, self.last_yaw = 0.0, None        # unwrapped yaw since the start
        self.phase, self.t_phase = "wait", None
        self.swing_start = 0.0
        self.done = False
        self.create_timer(0.05, self.tick)

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.last_yaw is not None:
            self.yaw_cum += math.atan2(math.sin(yaw - self.last_yaw), math.cos(yaw - self.last_yaw))
        self.last_yaw = yaw

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def go(self, phase):
        self.get_logger().info(f"{self.phase} -> {phase} (turned {math.degrees(self.yaw_cum):+.0f} deg so far)")
        self.phase, self.t_phase = phase, self.now()

    def tick(self):
        w = 0.0
        if self.phase == "wait":
            if self.last_yaw is not None:
                self.yaw_cum = 0.0
                self.go("backswing")
        elif self.phase == "backswing":
            err = -self.back - self.yaw_cum
            if abs(err) < math.radians(3.0):
                self.go("pause")
            else:
                w = max(-self.w_back, min(self.w_back, 2.5 * err))
                w = math.copysign(max(abs(w), 0.25), w)
        elif self.phase == "pause":
            if self.now() - self.t_phase > self.pause:
                self.swing_start = self.yaw_cum
                self.go("swing")
        elif self.phase == "swing":
            if self.yaw_cum >= self.follow or self.now() - self.t_phase > 3.0:
                self.go("stop")
            elif self.now() - self.t_phase > 0.6 and self.yaw_cum < self.swing_start + math.radians(5.0):
                self.get_logger().error(
                    f"the robot is not turning at w_swing={self.w_swing} rad/s (odometry moved "
                    f"{math.degrees(self.yaw_cum - self.swing_start):+.1f} deg in 0.6 s). Try a lower speed, "
                    f"e.g. --ros-args -p w_swing:=2.4")
                self.go("stop")
            else:
                w = self.w_swing
        elif self.phase == "stop":
            if self.now() - self.t_phase > 1.0:
                self.done = True
        c = Twist()
        c.angular.z = float(w)
        self.pub.publish(c)


def main():
    try:        # keep the context alive on Ctrl-C so the final zero Twist is still sent
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:
        rclpy.init()
    n = BatSwing()
    try:
        while rclpy.ok() and not n.done:
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    for _ in range(3):
        n.pub.publish(Twist())
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
