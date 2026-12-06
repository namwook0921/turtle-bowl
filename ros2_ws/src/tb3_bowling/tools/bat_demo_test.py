"""MuJoCo check of the ball-only bat demo (no pins), same core code as bat_demo_node.
usage: python tools/bat_demo_test.py N [video_dir] [--no-odom]
Robot starts 0.35-0.9 m from the ball with the ball somewhere in the camera view.
The sim bat is the printed cad/bat bat (35 cm, blade 12-52 mm up, right side) and the ball
a 66 mm tennis ball. Reports how far the ball went and how far its direction is from the
aim (the start line), and whether anything touched the ball before the swing.
  --no-odom   control from dead reckoning of the commands, like use_odom:=false
"""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tb3_bowling.sim.robot_sim import SimRobot, TB3_MAX_LIN, TB3_MAX_ANG
from tb3_bowling.sim.scene import RobotParams, SceneParams
from tb3_bowling.core.perception import Detector, PerceptionParams
from tb3_bowling.core.bat_demo import BatStriker, BatParams, wrap

CTRL_DT, CAM_DT = 0.05, 0.1
BALL_R = 0.033
BAT = dict(attachment="bat", bat_length=0.35, bat_root=0.094, bat_face_x=0.010,
           bat_z=(0.012, 0.052), bat_mass=0.146)


class DeadReckon:
    """Integrates the commanded twist, as bat_demo_node does with use_odom:=false."""
    def __init__(self):
        self.pose = [0.0, 0.0, 0.0]

    def step(self, v, w, dt):
        v, w = float(np.clip(v, -TB3_MAX_LIN, TB3_MAX_LIN)), float(np.clip(w, -TB3_MAX_ANG, TB3_MAX_ANG))
        x, y, th = self.pose
        th2 = th + w * dt / 2
        self.pose = [x + v * dt * math.cos(th2), y + v * dt * math.sin(th2), wrap(th + w * dt)]


def overview(sim):
    """Top-down view centred on the ball's start, for the videos."""
    import mujoco
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (0.0, 0.0, 0.0)
    cam.distance, cam.elevation, cam.azimuth = 2.6, -60.0, 90.0
    sim.renderer.update_scene(sim.d, camera=cam)
    return sim.renderer.render()


def run(seed, video=None, use_odom=True, **kw):
    rng = np.random.default_rng(seed)
    ball = (0.0, 0.0)
    r, a = rng.uniform(0.35, 0.9), rng.uniform(0, 2 * math.pi)
    start = (r * math.cos(a), r * math.sin(a))
    face = math.atan2(-start[1], -start[0])
    yaw0 = face + rng.uniform(-math.radians(20), math.radians(20))
    sim = SimRobot(RobotParams(camera_mode="cover", **BAT),
                   SceneParams(lane_distance=3.5, ball_radius=BALL_R, ball_mass=0.057),
                   robot_xy=start, robot_yaw=yaw0, ball_xy=ball, odom_noise=0.01, rng=rng)
    ci, ex = sim.camera_info(), sim.camera_extrinsics()
    det = Detector(PerceptionParams(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"], ball_radius=BALL_R,
                                    cam_x=ex["x"], cam_y=ex["y"], cam_z=ex["z"], cam_pitch_deg=ex["pitch_deg"],
                                    pin_v_min=256))
    bs = BatStriker(BatParams(**kw))
    bs.reset(0.0)
    dr = DeadReckon()
    pose = lambda: tuple(sim.odom) if use_odom else tuple(dr.pose)
    next_cam, frames, early, vmax = 0.0, [], 0.0, 0.0
    while sim.time < 60 and bs.state not in ("DONE", "FAILED"):
        t = sim.time
        if t >= next_cam:
            next_cam += CAM_DT
            img = sim.camera_rgb()
            d = det.detect(img)
            bs.add_ball(t, pose(), d.ball)
            if video is not None:
                frames.append(np.concatenate([det.debug_image(img, d)[..., ::-1], overview(sim)], 1))
        v, w = bs.update(t, pose())
        sim.set_cmd_vel(v, w)
        sim.step(CTRL_DT)
        dr.step(v, w, CTRL_DT)
        bp, bv = sim.ball_state()
        if bs.state != "SWING" and bs.swing_from is None:
            early = max(early, math.hypot(bp[0] - ball[0], bp[1] - ball[1]))
        vmax = max(vmax, float(np.hypot(*bv[:2])))
    sim.set_cmd_vel(0, 0)
    for _ in range(25 if video else 1):
        sim.step(2.5 / (25 if video else 1))
        if video:
            img = sim.camera_rgb()
            frames.append(np.concatenate([det.debug_image(img, det.detect(img))[..., ::-1], overview(sim)], 1))
    bp, _ = sim.ball_state()
    moved = math.hypot(bp[0] - ball[0], bp[1] - ball[1])
    aim = math.atan2(ball[1] - start[1], ball[0] - start[0]) + math.radians(bs.p.aim_deg)
    err = math.degrees(wrap(math.atan2(bp[1] - ball[1], bp[0] - ball[0]) - aim)) if moved > 0.05 else float("nan")
    res = dict(seed=seed, start_dist=round(r, 2), state=bs.state, ball_moved_m=round(moved, 2),
               ball_vmax=round(vmax, 2), dir_err_deg=round(err, 1), pushed_before_swing_cm=round(early * 100, 1),
               t=round(sim.time, 1))
    if video and frames:
        import imageio
        imageio.mimsave(os.path.join(video, f"bat_demo_seed{seed}.mp4"), frames, fps=10)
    sim.close()
    return res, bs.log


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    N = int(args[0]) if args else 10
    vid = args[1] if len(args) > 1 else None
    use_odom = "--no-odom" not in sys.argv
    hits, errs = 0, []
    for s in range(N):
        res, log = run(s, vid, use_odom)
        ok = res["state"] == "DONE" and res["ball_moved_m"] > 0.3 and res["pushed_before_swing_cm"] < 2
        hits += ok
        if ok:
            errs.append(res["dir_err_deg"])
        print(res)
        if not ok:
            print("   " + "\n   ".join(log))
    print(f"hit {hits}/{N}" + (f", direction error mean {np.mean(errs):+.1f} deg, sd {np.std(errs):.1f} deg" if errs else ""))
