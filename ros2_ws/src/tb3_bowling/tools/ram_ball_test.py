"""MuJoCo check of the ball-only ram (no pins needed), same core code as ram_ball_node.
usage: python tools/ram_ball_test.py N [video_dir]
Robot starts 0.25-0.7 m from the ball, ball up to 25 deg off to the side.
"""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tb3_bowling.sim.robot_sim import SimRobot
from tb3_bowling.sim.scene import RobotParams, SceneParams
from tb3_bowling.core.perception import Detector, PerceptionParams
from tb3_bowling.core.ram_ball import BallRammer, RamParams

CTRL_DT, CAM_DT = 0.05, 0.1


def run(seed, video=None):
    rng = np.random.default_rng(seed)
    ball = (0.0, 0.0)
    r, a = rng.uniform(0.25, 0.7), rng.uniform(math.radians(150), math.radians(210))
    start = (r * math.cos(a), r * math.sin(a))
    face = math.atan2(-start[1], -start[0])
    yaw0 = face + rng.uniform(-math.radians(25), math.radians(25))   # ball must start in the camera view
    sim = SimRobot(RobotParams(camera_mode="cover"), SceneParams(lane_distance=1.0), robot_xy=start,
                   robot_yaw=yaw0, ball_xy=ball, odom_noise=0.01, rng=rng)
    ci, ex = sim.camera_info(), sim.camera_extrinsics()
    det = Detector(PerceptionParams(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"],
                                    cam_x=ex["x"], cam_y=ex["y"], cam_z=ex["z"], cam_pitch_deg=ex["pitch_deg"]))
    rb = BallRammer(RamParams())
    rb.reset(0.0)
    next_cam, vmax, frames = 0.0, 0.0, []
    while sim.time < 30 and rb.state not in ("DONE", "FAILED"):
        t = sim.time
        if t >= next_cam:
            next_cam += CAM_DT
            img = sim.camera_rgb()
            d = det.detect(img)
            rb.add_ball(t, tuple(sim.odom), d.ball)
            if video is not None:
                frames.append(det.debug_image(img, d)[..., ::-1])
        v, w = rb.update(t, tuple(sim.odom))
        sim.set_cmd_vel(v, w)
        sim.step(CTRL_DT)
        vmax = max(vmax, float(np.hypot(*sim.ball_state()[1][:2])))
    sim.set_cmd_vel(0, 0)
    sim.step(1.0)
    bp, _ = sim.ball_state()
    moved = math.hypot(bp[0] - ball[0], bp[1] - ball[1])
    rob = sim.true_pose()
    res = dict(seed=seed, start_dist=round(r, 2), start_off_deg=round(math.degrees(yaw0 - face), 1),
               state=rb.state, ball_moved_m=round(moved, 2), ball_vmax=round(vmax, 2),
               robot_end_from_ball=round(math.hypot(rob[0] - bp[0], rob[1] - bp[1]), 2), t=round(sim.time, 1))
    if video and frames:
        import imageio
        imageio.mimsave(os.path.join(video, f"ram_ball_seed{seed}.mp4"), frames, fps=10)
    sim.close()
    return res, rb.log


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    vid = sys.argv[2] if len(sys.argv) > 2 else None
    hits = 0
    for s in range(N):
        res, log = run(s, vid)
        hits += res["state"] == "DONE" and res["ball_moved_m"] > 0.1
        print(res)
        if res["state"] != "DONE":
            print("   " + "\n   ".join(log))
    print(f"hit {hits}/{N}")
