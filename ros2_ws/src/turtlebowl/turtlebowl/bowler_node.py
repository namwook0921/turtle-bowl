"""Workstation node: odometry + detections -> /cmd_vel, via the game state machine: game.py
for the U pusher (parameter mode: push, the default) or batgame.py for the bat (mode: bat).

sub  /odom (nav_msgs/Odometry)  /bowl/detections (String JSON)  /scan (LaserScan, bat only)
     /bowl/next (std_msgs/Empty:
     "the next ball is down", from a person: `ros2 topic pub --once /bowl/next std_msgs/msg/Empty`)
pub  /cmd_vel (geometry_msgs/Twist, 20 Hz)   /bowl/state (String JSON)
"""
import json
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String

from .batgame import BatGame, BatParams
from .game import Game, GameParams


class BowlerNode(Node):
    def __init__(self):
        super().__init__("bowler")
        bat = self.declare_parameter("mode", "push").value == "bat"
        d = BatParams() if bat else GameParams()
        kw = {k: self.declare_parameter(k, getattr(d, k)).value for k in d.__dataclass_fields__}
        log = lambda s: self.get_logger().info(s)
        self.game = BatGame(BatParams(**kw), log=log) if bat else Game(GameParams(**kw), log=log)
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Odometry, "/odom", self.on_odom, rel)
        self.create_subscription(String, "/bowl/detections", self.on_det, 10)
        self.create_subscription(Empty, "/bowl/next", lambda m: self.game.request_next(), rel)
        if bat:      # the bat's planner keeps its stance clear of walls and furniture seen by the LiDAR
            self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", rel)
        self.pub_state = self.create_publisher(String, "/bowl/state", rel)
        self.have_odom = False
        self.last_state = None
        self.create_timer(0.05, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.game.on_odom(t, m.pose.pose.position.x, m.pose.pose.position.y, yaw)
        self.have_odom = True

    def on_scan(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.game.on_scan(t, m.ranges, m.angle_min, m.angle_increment)

    def on_det(self, m):
        d = json.loads(m.data)
        self.game.on_detections(d["stamp"], d)

    def tick(self):
        if not self.have_odom:
            return
        v, w = self.game.tick(self.now())
        c = Twist()
        c.linear.x, c.angular.z = float(v), float(w)
        self.pub_cmd.publish(c)
        st = self.game.state
        self.pub_state.publish(String(data=json.dumps(dict(state=st, ball=self.game.ball_count,
                                                           release=self.game.release_info))))


def main():
    rclpy.init()
    n = BowlerNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
