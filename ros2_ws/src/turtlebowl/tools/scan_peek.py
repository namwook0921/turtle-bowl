"""Read-only LiDAR check: prints the nearest /scan return in a sector in front of the robot.
Never publishes anything, so it cannot move the robot.

  python3 tools/scan_peek.py            # +-15 deg in front
  python3 tools/scan_peek.py 30         # +-30 deg

Put a pin (then the ball) 20-40 cm straight ahead and watch whether the nearest range changes.
The Burger's LiDAR scans a horizontal plane 18.2 cm above the floor (URDF: base_scan is 0.172 m
above base_link, which is 0.010 m above the floor), so anything shorter than that is invisible.
"""
import math
import sys

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

HALF = math.radians(float(sys.argv[1]) if len(sys.argv) > 1 else 15.0)


def on_scan(m):
    best = None
    for i, r in enumerate(m.ranges):
        a = math.atan2(math.sin(m.angle_min + i * m.angle_increment), math.cos(m.angle_min + i * m.angle_increment))
        if abs(a) <= HALF and m.range_min < r < m.range_max and math.isfinite(r):
            if best is None or r < best[0]:
                best = (r, a)
    if best is None:
        print(f"nothing within {m.range_max:.1f} m in +-{math.degrees(HALF):.0f} deg", flush=True)
    else:
        print(f"nearest in +-{math.degrees(HALF):.0f} deg: {best[0]:.3f} m at {math.degrees(best[1]):+.1f} deg", flush=True)


def main():
    rclpy.init()
    n = rclpy.create_node("scan_peek")
    n.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
