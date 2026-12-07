"""Check the ball's measured distance against a tape measure (read-only: only listens to
/bowl/detections, so perception must be running: view.launch.py or bat.launch.py).

Put the ball straight ahead of the robot, its centre TRUE metres from the middle of the wheel
axle, and run:

  python3 tools/check_range.py 0.30
  python3 tools/check_range.py 0.60

Averages 30 detections and prints what perception says, and the ball_radius that would make it
read right. Do it at two distances: if both suggest about the same ball_radius, use it in
config/robot.yaml and config/bat.yaml. If they disagree, the lens position (cam_x) is off:
send both outputs to Claude.
"""
import json
import math
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def main():
    true_d = float(sys.argv[1])
    rclpy.init()
    n = Node("check_range")
    cam_x = None
    ball_r = None
    try:
        from rcl_interfaces.srv import GetParameters
        cli = n.create_client(GetParameters, "/bowl_perception/get_parameters")
        if cli.wait_for_service(timeout_sec=3.0):
            fut = cli.call_async(GetParameters.Request(names=["cam_x", "ball_radius"]))
            rclpy.spin_until_future_complete(n, fut, timeout_sec=3.0)
            if fut.result():
                cam_x, ball_r = [v.double_value for v in fut.result().values]
    except Exception:
        pass
    if cam_x is None:
        print("could not read /bowl_perception parameters: is perception running (view.launch.py)?")
        return
    got = []
    n.create_subscription(String, "/bowl/detections",
                          lambda m: got.append(json.loads(m.data).get("ball")), 10)
    t0 = time.time()
    while len([b for b in got if b]) < 30 and time.time() - t0 < 20:
        rclpy.spin_once(n, timeout_sec=0.1)
    balls = [b for b in got if b]
    print(f"{len(balls)} detections of the ball out of {len(got)} frames")
    if not balls:
        print("no ball detected: is it in view, and lit?")
        return
    xs = sorted(b["x"] for b in balls)
    ys = sorted(b["y"] for b in balls)
    x, y = xs[len(xs) // 2], ys[len(ys) // 2]
    d = math.hypot(x, y)
    print(f"perception: ball at x={x:.3f} y={y:+.3f} -> {d:.3f} m from the axle; tape says {true_d:.3f} m "
          f"(error {(d - true_d) * 100:+.1f} cm)")
    # ranging by size: lens -> ball distance scales with the ball radius it assumes
    lens_meas, lens_true = math.hypot(x - cam_x, y), max(true_d - cam_x, 1e-3)
    print(f"ball_radius {ball_r:.4f} m would read right as {ball_r * lens_true / lens_meas:.4f} m "
          f"(cam_x = {cam_x:.3f} m assumed)")
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
