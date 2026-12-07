"""Find the fastest spin-in-place the robot actually does (MOVES THE ROBOT: clear 40 cm around it).

  python3 tools/spin_probe.py                     # 1.5 ... 2.84 rad/s
  python3 tools/spin_probe.py 2.4 2.5 2.6 2.7     # your own list

For each speed: spin for 0.7 s, measure the yaw rate from /odom over the last 0.35 s, stop for
0.6 s. Directions alternate so the robot ends up roughly where it started. A speed the motors
refuse gives ~0 rad/s (they keep their last command, which is "stop").
Prints the table and the highest commanded speed that was followed. Ctrl+C stops the robot.
"""
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data

SPEEDS = [float(a) for a in sys.argv[1:]] or [1.5, 2.0, 2.2, 2.4, 2.5, 2.55, 2.6, 2.65, 2.7, 2.8, 2.84]


def main():
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:
        rclpy.init()
    n = rclpy.create_node("spin_probe")
    pub = n.create_publisher(Twist, "/cmd_vel", QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    rates = []
    n.create_subscription(Odometry, "/odom", lambda m: rates.append((time.time(), m.twist.twist.angular.z)),
                          qos_profile_sensor_data)

    def send(w, secs):
        t_end = time.time() + secs
        while time.time() < t_end:
            c = Twist()
            c.angular.z = float(w)
            pub.publish(c)
            rclpy.spin_once(n, timeout_sec=0.05)

    rows = []
    try:
        send(0.0, 1.0)
        if not rates:
            print("no /odom: is the bringup running?")
            return
        for k, w in enumerate(SPEEDS):
            sgn = 1.0 if k % 2 == 0 else -1.0
            t0 = time.time()
            send(sgn * w, 0.7)
            got = [abs(r) for t, r in rates if t > t0 + 0.35]
            meas = sum(got) / len(got) if got else 0.0
            rows.append((w, meas))
            print(f"commanded {w:5.2f} rad/s -> odometry {meas:5.2f} rad/s  {'OK' if meas > 0.8 * w else 'NOT FOLLOWED'}",
                  flush=True)
            send(0.0, 0.6)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(3):
            try:
                pub.publish(Twist())
                time.sleep(0.03)
            except BaseException:
                pass
    ok = [w for w, m in rows if m > 0.8 * w]
    if ok:
        best = max(ok)
        print(f"\nhighest speed followed: {best:.2f} rad/s  -> wheel speed {best * 0.08:.3f} m/s "
              f"(wheel separation 0.16 m). Tell Claude this number.")
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
