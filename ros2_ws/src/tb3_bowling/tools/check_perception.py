"""Render robot-camera views from random poses and compare perception to ground truth."""
import sys, math, os
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tb3_bowling.sim.robot_sim import SimRobot
from tb3_bowling.sim.scene import RobotParams, SceneParams, pin_positions
from tb3_bowling.core.perception import Detector, PerceptionParams

rng = np.random.default_rng(1)
errs_b, errs_p, nb, npn = [], [], 0, 0
out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/perc"
os.makedirs(out, exist_ok=True)
for k in range(30):
    rx, ry = rng.uniform(-0.9, -0.3), rng.uniform(-0.3, 0.3)
    bx, by = 0.0, rng.uniform(-0.1, 0.1)
    yaw = math.atan2(by - ry, bx - rx) + rng.uniform(-0.4, 0.4)
    sim = SimRobot(RobotParams(camera_mode="cover"), SceneParams(lane_distance=1.0),
                   robot_xy=(rx, ry), robot_yaw=yaw, ball_xy=(bx, by))
    ci, ex = sim.camera_info(), sim.camera_extrinsics()
    det = Detector(PerceptionParams(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"],
                                    cam_x=ex["x"], cam_y=ex["y"], cam_z=ex["z"], cam_pitch_deg=ex["pitch_deg"]))
    img = sim.camera_rgb()
    d = det.detect(img)
    x, y, th = sim.true_pose()
    c, s = math.cos(th), math.sin(th)
    to_world = lambda p: (x + c * p[0] - s * p[1], y + s * p[0] + c * p[1])
    if d.ball:
        nb += 1
        wb = to_world(d.ball); errs_b.append(math.hypot(wb[0] - bx, wb[1] - by))
    pins = pin_positions(SceneParams(lane_distance=1.0))
    if d.pins:
        npn += 1
        head = min((to_world(p) for p in d.pins), key=lambda q: math.hypot(q[0] - x, q[1] - y))
        errs_p.append(min(math.hypot(head[0] - px, head[1] - py) for px, py in pins))
    if k < 6:
        cv2.imwrite(f"{out}/view{k}.png", det.debug_image(img, d))
    if d.pins:
        feet = [to_world(p) for p in d.pins]
        print(k, "range to head pin %.2f" % math.hypot(pins[0][0]-x, pins[0][1]-y), "feet", [(round(a,2), round(b,2)) for a,b in feet][:5])
    sim.close()
print(f"ball seen {nb}/30, err mean {np.mean(errs_b)*100:.1f} cm max {np.max(errs_b)*100:.1f} cm")
print(f"pins seen {npn}/30, nearest-foot err to a real pin mean {np.mean(errs_p)*100:.1f} cm max {np.max(errs_p)*100:.1f} cm")
