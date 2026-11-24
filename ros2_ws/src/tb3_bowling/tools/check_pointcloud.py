"""Depth point-cloud perception (core/pointcloud.py) vs ground truth from random
poses, with realistic visuals and D435-like depth noise.
usage: python tools/check_pointcloud.py [out_dir] [n] [pitch_error_deg]"""
import sys, math, os
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tb3_bowling.sim.robot_sim import SimRobot
from tb3_bowling.sim.scene import RobotParams, SceneParams, pin_positions
from tb3_bowling.core.pointcloud import CloudDetector, CloudParams

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pc"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
pitch_err = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)
errs_b, errs_p, nb, npn, fp_b, hts, pes = [], [], 0, 0, 0, [], []
for k in range(N):
    rx, ry = rng.uniform(-0.9, -0.3), rng.uniform(-0.3, 0.3)
    bx, by = 0.0, rng.uniform(-0.1, 0.1)
    yaw = math.atan2(by - ry, bx - rx) + rng.uniform(-0.4, 0.4)
    sp = SceneParams(lane_distance=1.0, visual="realistic", visual_seed=k)
    sim = SimRobot(RobotParams(camera_mode="cover"), sp, robot_xy=(rx, ry), robot_yaw=yaw,
                   ball_xy=(bx, by), sensor_noise=True, rng=np.random.default_rng(k), render=False)
    di, ex = sim.depth_info(), sim.camera_extrinsics()
    det = CloudDetector(CloudParams(fx=di["fx"], fy=di["fy"], cx=di["cx"], cy=di["cy"],
                                    cam_x=ex["x"], cam_y=ex["y"], cam_z=ex["z"],
                                    cam_pitch_deg=ex["pitch_deg"] + pitch_err))
    z = sim.depth_image()
    d = det.detect(z)
    hts.append(det.last.get("cam_height", np.nan)); pes.append(det.last.get("pitch_est_deg", np.nan))
    x, y, th = sim.true_pose()
    c, s = math.cos(th), math.sin(th)
    to_world = lambda p: (x + c * p[0] - s * p[1], y + s * p[0] + c * p[1])
    if d.ball:
        nb += 1
        wb = to_world(d.ball); e = math.hypot(wb[0] - bx, wb[1] - by); errs_b.append(e)
        fp_b += e > 0.1
    pins = pin_positions(sp)
    if d.pins:
        npn += 1
        head = min((to_world(p) for p in d.pins), key=lambda q: math.hypot(q[0] - x, q[1] - y))
        errs_p.append(min(math.hypot(head[0] - px, head[1] - py) for px, py in pins))
    if k < 6:
        cv2.imwrite(f"{out}/view{k}.png", det.debug_image(z, d))
    print(k, "ball", None if not d.ball else round(errs_b[-1] * 100, 1), "pins", len(d.pins),
          [(i[0], round(i[1]["top"], 3), round(i[1]["width"], 3), round(i[1].get("rms", 0), 4), round(i[1].get("r_free", 0), 3)) for i in det.last.get("clusters", [])][:6])
    sim.close()
f = lambda a: f"mean {np.mean(a)*100:.1f} cm, max {np.max(a)*100:.1f} cm" if a else "n/a"
print(f"ball seen {nb}/{N}, err {f(errs_b)}, wrong (>10 cm) {fp_b}")
print(f"pins seen {npn}/{N}, nearest-pin err {f(errs_p)}")
print(f"floor fit: cam height {np.nanmean(hts):.3f}±{np.nanstd(hts):.3f} m (true {ex['z']:.3f}), "
      f"pitch {np.nanmean(pes):.1f}±{np.nanstd(pes):.1f} deg (true {ex['pitch_deg']:.1f}, assumed {ex['pitch_deg']+pitch_err:.1f})")
