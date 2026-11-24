"""Closed-loop test without ROS: MuJoCo sim -> camera -> perception -> planner -> cmd_vel.
Same core code the ROS nodes run.  usage: python tools/closed_loop_test.py ram|bat N [out_dir] [seed0]
env: PERCEPTION=color|cloud (default color), REALISTIC=1 for the wood-floor room,
     lighting randomisation and camera/depth noise, VIDEO=dir for MP4s.
"""
import sys, os, math, json, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tb3_bowling.sim.robot_sim import SimRobot
from tb3_bowling.sim.scene import RobotParams, SceneParams
from tb3_bowling.core.perception import Detector, PerceptionParams
from tb3_bowling.core.pointcloud import CloudDetector, CloudParams
from tb3_bowling.core.planner import BowlingPlanner, PlannerParams, wrap

CTRL_DT, CAM_DT = 0.05, 0.1


def make_robot(mode):
    if mode == "bat":
        return RobotParams(attachment="bat", bat_length=0.25, bat_mass=0.15, camera_mode="cover")
    return RobotParams(camera_mode="cover")


_ov = {}


def _compose(sim, cam_rgb, state, t, label="robot camera + detections"):
    """Overview (left) + robot camera with detections (right), 1280x480."""
    import mujoco, cv2
    if "r" not in _ov or _ov.get("m") is not sim.m:
        _ov["r"], _ov["m"] = mujoco.Renderer(sim.m, 480, 640), sim.m
    c = mujoco.MjvCamera(); c.lookat[:] = [0.25, 0.0, 0.0]; c.distance = 2.3; c.azimuth = 90; c.elevation = -55
    _ov["r"].update_scene(sim.d, c)
    ov = _ov["r"].render().copy()
    frame = np.concatenate([ov, cam_rgb], axis=1)
    frame = np.ascontiguousarray(frame)
    cv2.putText(frame, f"t={t:5.1f}s  state: {state}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, label, (650, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return frame


def run(mode, seed, t_max=90.0, odom_noise=0.01, video=None, method="color", realistic=False):
    rng = np.random.default_rng(seed)
    lane = 1.0
    ball = (0.0, rng.uniform(-0.08, 0.08))
    # start somewhere behind/beside the ball, random heading
    while True:
        r, a = rng.uniform(0.5, 0.9), rng.uniform(math.radians(120), math.radians(240))
        start = (ball[0] + r * math.cos(a), ball[1] + r * math.sin(a))
        if abs(start[1]) < 0.6:
            break
    yaw0 = rng.uniform(-math.pi, math.pi)
    sp = SceneParams(lane_distance=lane, visual="realistic" if realistic else "basic", visual_seed=seed)
    sim = SimRobot(make_robot(mode), sp, robot_xy=start, robot_yaw=yaw0, ball_xy=ball,
                   odom_noise=odom_noise, rng=rng, sensor_noise=realistic,
                   render=(method == "color" or video is not None))
    ci, ex = sim.camera_info(), sim.camera_extrinsics()
    if method == "cloud":
        di = sim.depth_info()
        det = CloudDetector(CloudParams(fx=di["fx"], fy=di["fy"], cx=di["cx"], cy=di["cy"],
                                        cam_x=ex["x"], cam_y=ex["y"], cam_z=ex["z"], cam_pitch_deg=ex["pitch_deg"]))
        grab = sim.depth_image
    else:
        det = Detector(PerceptionParams(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"],
                                        cam_x=ex["x"], cam_y=ex["y"], cam_z=ex["z"], cam_pitch_deg=ex["pitch_deg"]))
        grab = sim.camera_rgb
    pl = BowlingPlanner(PlannerParams(mode=mode, head_method="front" if method == "cloud" else "spread"))
    next_cam = 0.0
    frames = []
    t_done = None
    vmax = 0.0
    last_plan, plan_eval = None, {}
    while sim.time < t_max:
        t = sim.time
        if t >= next_cam:
            next_cam += CAM_DT
            img = grab()
            d = det.detect(img)
            pl.add_detections(t, tuple(sim.odom), d.ball, d.pins)
            if video is not None:
                import cv2
                if method == "cloud":
                    # depth view with detections (bottom, aspect kept) + the RGB camera (top right)
                    dbg = np.zeros((480, 640, 3), np.uint8)
                    dbg[480 - 362:] = cv2.resize(det.debug_image(img, d), (640, 362))[..., ::-1]
                    dbg[:480 - 362, 640 - 157:] = cv2.resize(sim.camera_rgb(), (157, 480 - 362))
                    label = "depth camera + point-cloud detections"
                else:
                    dbg = det.debug_image(img, d)[..., ::-1]
                    label = "robot camera + detections"
                frames.append(_compose(sim, dbg, pl.state, t, label))
        v, w = pl.update(t, tuple(sim.odom))
        if pl.plan and "head" in pl.plan and pl.plan is not last_plan:
            # score the plan with the odom->world map at the moment it was made, so
            # odometry drift accumulated afterwards doesn't count as perception error
            last_plan = pl.plan
            tp, od = sim.true_pose(), sim.odom
            dth = tp[2] - od[2]
            cc, ss = math.cos(dth), math.sin(dth)
            Wn = lambda q: (tp[0] + cc * (q[0] - od[0]) - ss * (q[1] - od[1]),
                            tp[1] + ss * (q[0] - od[0]) + cc * (q[1] - od[1]))
            hb, hh = Wn(pl.plan["ball"]), Wn(pl.plan["head"])
            plan_eval = dict(ball_rel_err_cm=round(100 * math.hypot(hb[0] - ball[0], hb[1] - ball[1]), 1),
                             head_rel_err_cm=round(100 * math.hypot(hh[0] - lane, hh[1]), 1),
                             head_rel_lat_cm=round(100 * hh[1], 1))
        sim.set_cmd_vel(v, w)
        sim.step(CTRL_DT)
        bp, bv = sim.ball_state()
        vmax = max(vmax, float(np.hypot(bv[0], bv[1])))
        if pl.state in ("DONE", "FAILED") and t_done is None:
            t_done = t
        if t_done is not None:
            # let the ball roll to the pins
            if sim.time - t_done > 1.0 and (np.hypot(*bv[:2]) < 0.01 or bp[0] > lane + 0.6):
                break
    bp, _ = sim.ball_state()
    res = dict(mode=mode, seed=seed, state=pl.state, t_strike=t_done, v_ball_max=round(vmax, 3),
               ball_end=(round(float(bp[0]), 3), round(float(bp[1]), 3)),
               pins_down=sim.pins_down(), log=pl.log,
               plan_err_ball_cm=None, **plan_eval)
    if pl.plan and "ball" in pl.plan:
        # planner estimates are in odom = robot start pose; map to world to score them
        c0, s0 = math.cos(yaw0), math.sin(yaw0)
        W = lambda q: (start[0] + c0 * q[0] - s0 * q[1], start[1] + s0 * q[0] + c0 * q[1])
        bw, hw = W(pl.plan["ball"]), W(pl.plan["head"])
        res["ball_est_err_cm"] = round(100 * math.hypot(bw[0] - ball[0], bw[1] - ball[1]), 1)
        res["head_est_err_cm"] = round(100 * math.hypot(hw[0] - lane, hw[1]), 1)
        res["aim_yaw_err_deg"] = round(math.degrees(wrap(pl.plan["yaw"] + yaw0 - math.atan2(-ball[1], lane - ball[0]))), 2)
        tp = sim.true_pose()
        res["odom_drift_cm"] = round(100 * math.hypot(*(np.array(W(sim.odom[:2])) - tp[:2])), 1)
    sim.close()
    return res, frames


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "ram"
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    out = sys.argv[3] if len(sys.argv) > 3 else None
    s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    results = []
    for seed in range(s0, s0 + N):
        t0 = time.time()
        vid = os.environ.get("VIDEO")
        if vid:
            os.makedirs(vid, exist_ok=True)
        r, frames = run(mode, seed, video=vid, method=os.environ.get("PERCEPTION", "color"),
                        realistic=os.environ.get("REALISTIC", "0") == "1")
        if vid and frames:
            import imageio_ffmpeg
            path = os.path.join(vid, f"closed_loop_{mode}_{os.environ.get('PERCEPTION', 'color')}_seed{seed}.mp4")
            w = imageio_ffmpeg.write_frames(path, (1280, 480), fps=20, quality=7, macro_block_size=8)
            w.send(None)
            for f in frames:
                w.send(np.ascontiguousarray(f))
            w.close()
            print("video", path)
        results.append(r)
        print(seed, r["state"], "t_strike", r["t_strike"] and round(r["t_strike"], 1), "v", r["v_ball_max"],
              "pins", r["pins_down"], "ball_end", r["ball_end"], {k: r.get(k) for k in ("ball_rel_err_cm","head_rel_err_cm","head_rel_lat_cm","aim_yaw_err_deg","odom_drift_cm")}, f"({time.time()-t0:.0f}s)", flush=True)
    ok = [r for r in results if r["state"] == "DONE"]
    print(f"{mode}: completed {len(ok)}/{N}, mean pins {np.mean([r['pins_down'] for r in results]):.2f}, "
          f"hit head-pin area {sum(r['pins_down']>0 for r in results)}/{N}")
    if out:
        os.makedirs(out, exist_ok=True)
        json.dump(results, open(os.path.join(out, f"closed_loop_{mode}_{os.environ.get('PERCEPTION', 'color')}{'_real' if os.environ.get('REALISTIC') == '1' else ''}_{s0}.json"), "w"), indent=1)
