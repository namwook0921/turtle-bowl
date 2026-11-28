"""Workstation node: odometry + detections -> /cmd_vel, via the game state machine (game.py).

sub  /odom (nav_msgs/Odometry)  /bowl/detections (String JSON)  /bowl/next (std_msgs/Empty:
     "the next ball is down", from a person: `ros2 topic pub --once /bowl/next std_msgs/msg/Empty`)
pub  /cmd_vel (geometry_msgs/Twist, 20 Hz)   /bowl/state (String JSON)
"""
import json
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, String

from .game import Game, GameParams


class BowlerNode(Node):
    def __init__(self):
        super().__init__("bowler")
        d = GameParams()
        kw = {k: self.declare_parameter(k, getattr(d, k)).value for k in d.__dataclass_fields__}
        self.game = Game(GameParams(**kw), log=lambda s: self.get_logger().info(s))
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Odometry, "/odom", self.on_odom, rel)
        self.create_subscription(String, "/bowl/detections", self.on_det, 10)
        self.create_subscription(Empty, "/bowl/next", lambda m: self.game.request_next(), rel)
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
