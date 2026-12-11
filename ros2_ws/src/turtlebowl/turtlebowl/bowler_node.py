"""Workstation node: odometry + detections -> /cmd_vel, via the game state machine: game.py
for the U pusher (parameter mode: push, the default) or batgame.py for the bat (mode: bat).

sub  /odom (nav_msgs/Odometry)  /bowl/detections (String JSON)  /scan (LaserScan, bat only)
     /bowl/next (std_msgs/Empty: "the next ball is down", from a person:
                 `ros2 topic pub --once /bowl/next std_msgs/msg/Empty`)
pub  /cmd_vel (geometry_msgs/Twist, 20 Hz)   /bowl/state (String JSON)

Clocks: odometry, image and scan stamps come from the robot's clock, the game runs on this
PC's. Every stamp is moved onto this PC's clock with the offset seen on odometry (the smallest
arrival - stamp over the last few seconds), so a robot whose clock is off by seconds still works.

Safety: zero command while odometry is older than `odom_timeout` (the game is not ticked), and
a zero Twist on Ctrl+C. On the real robot bat.launch.py also puts safety_node between this
node and the motors (e-stop, watchdog, LiDAR front guard, speed scale).
"""
import json
import math
import time
from collections import deque

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String

from .batgame import BatGame, BatParams
from .game import Game, GameParams
from .simplegame import SimpleBat


class BowlerNode(Node):
    def __init__(self):
        super().__init__("bowler")
        mode = self.declare_parameter("mode", "push").value
        self.bat = mode in ("bat", "simple")
        self.odom_timeout = self.declare_parameter("odom_timeout", 0.5).value
        d = BatParams() if self.bat else GameParams()
        kw = {k: self.declare_parameter(k, getattr(d, k)).value for k in d.__dataclass_fields__}
        log = lambda s: self.get_logger().info(s)
        if mode == "simple":       # look once, fix the map, execute (simplegame.py)
            map_dir = self.declare_parameter("map_dir", "~/turtle-bowl/bowl_maps").value
            start = self.declare_parameter("start_mode", "search").value     # search | view
            sightings = self.declare_parameter("pin_sightings", 3).value     # still sightings for a "steady" pin
            spare = self.declare_parameter("spare_only", False).value        # every ball is a spare (1+ pins)
            self.game = SimpleBat(BatParams(**kw), log=log, save_dir=map_dir, start_mode=start, pin_sightings=sightings,
                                  spare_only=spare)
            self.get_logger().info(f"start mode: {start}; " + ("SPARE ONLY: needs 1 steady pin" if spare else
                                   f"map needs {kw['min_pins']} steady pin(s)") + f", each seen {sightings}x")
        elif self.bat:             # the full bat game with look / range / correct (batgame.py)
            self.game = BatGame(BatParams(**kw), log=log)
        else:                      # the U pusher (game.py)
            self.game = Game(GameParams(**kw), log=log)
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        # sensor QoS matches both reliable and best-effort publishers
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(String, "/bowl/detections", self.on_det, 10)
        self.create_subscription(Empty, "/bowl/next", lambda m: self.game.request_next(), rel)
        if self.bat:      # the bat's planner keeps its stance clear of walls and furniture seen by the LiDAR
            self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", rel)
        self.pub_state = self.create_publisher(String, "/bowl/state", rel)
        self.have_odom = False
        self.odom_rx = None
        self.offsets = deque(maxlen=100)      # (arrival - stamp) on odometry, this PC's clock - robot's
        self.offset = None
        self.stale_logged = False
        self.create_timer(0.05, self.tick)
        self.get_logger().info(f"bowler: mode={mode}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def stamp(h):
        return h.stamp.sec + h.stamp.nanosec * 1e-9

    def local(self, robot_t):
        """A robot-clock stamp on this PC's clock."""
        return robot_t + (self.offset or 0.0)

    def on_odom(self, m):
        rx = self.now()
        st = self.stamp(m.header)
        self.offsets.append(rx - st)
        off = min(self.offsets)
        if self.offset is None or abs(off - self.offset) > 0.5:
            self.get_logger().info(f"robot clock offset: {off*1000:+.0f} ms (this PC minus the robot)")
        self.offset = off
        self.odom_rx = rx
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.game.on_odom(self.local(st), m.pose.pose.position.x, m.pose.pose.position.y, yaw)
        self.have_odom = True

    def on_scan(self, m):
        if self.offset is not None:
            self.game.on_scan(self.local(self.stamp(m.header)), m.ranges, m.angle_min, m.angle_increment)

    def on_det(self, m):
        if self.offset is None:
            return
        d = json.loads(m.data)
        self.game.on_detections(self.local(d["stamp"]), d)

    def send(self, v, w):
        c = Twist()
        c.linear.x, c.angular.z = float(v), float(w)
        self.pub_cmd.publish(c)

    def tick(self):
        if not self.have_odom:
            return
        now = self.now()
        if now - self.odom_rx > self.odom_timeout:
            self.send(0.0, 0.0)
            if not self.stale_logged:
                self.get_logger().error(f"no odometry for {now - self.odom_rx:.1f} s: holding still")
                self.stale_logged = True
            return
        self.stale_logged = False
        v, w = self.game.tick(now)
        self.send(v, w)
        st = self.game.state
        self.pub_state.publish(String(data=json.dumps(dict(state=st, ball=self.game.ball_count,
                                                           release=self.game.release_info), default=float)))


def main():
    try:        # keep the context alive on Ctrl-C so the final zero Twist can still be sent
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:
        rclpy.init()
    n = BowlerNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    for _ in range(3):              # zero command, even if a second Ctrl-C arrives meanwhile
        try:
            n.send(0.0, 0.0)
            time.sleep(0.03)
        except BaseException:
            pass
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
