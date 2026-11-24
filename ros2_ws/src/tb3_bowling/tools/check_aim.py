"""Aim-point accuracy from the observation pose: render views from noisy observation
poses (as the planner would reach them) and score the head-pin estimate laterally."""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tb3_bowling.sim.robot_sim import SimRobot
from tb3_bowling.sim.scene import RobotParams, SceneParams
from tb3_bowling.core.perception import Detector, PerceptionParams
from tb3_bowling.core.planner import Estimates

rng = np.random.default_rng(3)
lat, dep = [], []
for k in range(25):
    by = rng.uniform(-0.08, 0.08)
    b = np.array([0.0, by]); h = np.array([1.0, 0.0])
    u = (h - b) / np.linalg.norm(h - b); n = np.array([-u[1], u[0]])
    obs = b - 0.45 * u + 0.15 * n + rng.normal(0, 0.02, 2)
    look = b + 0.5 * (h - b) - obs
    yaw = math.atan2(look[1], look[0]) + rng.normal(0, math.radians(2))
    sim = SimRobot(RobotParams(camera_mode="cover"), SceneParams(lane_distance=1.0), robot_xy=tuple(obs), robot_yaw=yaw, ball_xy=tuple(b))
    ci, ex = sim.camera_info(), sim.camera_extrinsics()
    det = Detector(PerceptionParams(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"], cam_x=ex["x"], cam_y=ex["y"], cam_z=ex["z"], cam_pitch_deg=ex["pitch_deg"]))
    est = Estimates()
    x, y, th = sim.true_pose(); c, s = math.cos(th), math.sin(th)
    for _ in range(3):
        d = det.detect(sim.camera_rgb())
        if d.ball: est.balls.append((x + c*d.ball[0] - s*d.ball[1], y + s*d.ball[0] + c*d.ball[1]))
        est.pins += [(x + c*q[0] - s*q[1], y + s*q[0] + c*q[1]) for q in d.pins]
    sim.close()
    hb = est.head_pin(est.ball())
    if hb is None: print(k, "no est"); continue
    e = hb - h; un = np.array([0.0, 1.0])
    lat.append(e[1]); dep.append(e[0])
print(f"head pin lateral err: mean {np.mean(lat)*100:+.1f} cm, std {np.std(lat)*100:.1f} cm, max {np.max(np.abs(lat))*100:.1f}")
print(f"head pin depth err:   mean {np.mean(dep)*100:+.1f} cm, std {np.std(dep)*100:.1f} cm")
