"""The bat robot end to end without ROS: sim -> webcam frame -> vision -> BatGame -> cmd_vel,
with the Wi-Fi delays of the ROS setup imitated (as tools/dev_loop.py does for the U).

  python tools/bat_dev_loop.py 3                      # one frame (two balls), seed 3, prints JSON
  python tools/bat_dev_loop.py 3 --video out.mp4      # ... with a side-by-side video
  python tools/bat_dev_loop.py 0-15 --jobs 8          # many seeds, prints a summary table
options: --ball hockey65|billiard|blue65  --pins print95|print685|print685_red  --strategy expected|nearest|centroid  --no-look
         --slope DEG (max floor slope)  --pitch-err DEG  --z-err M (mis-measured camera)
         --bias-err DEG (launch table off by this much)  --out results.json
"""
import argparse
import heapq
import json
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from turtlebowl.batgame import BatGame, BatParams  # noqa: E402
from turtlebowl.sim.bat_setup import BatReferee, bat_node_params, bat_world, vision_params  # noqa: E402
from turtlebowl.sim.robot import SimRobot  # noqa: E402
from turtlebowl.vision import Vision, VisionParams  # noqa: E402


def run_episode(seed, ball="hockey65", pins="print95", strategy="expected", look=True, slope=0.0, pitch_err=0.0, z_err=0.0,
                bias_err=0.0, video=None, quiet=True, max_balls=2):
    ws = bat_world(ball, pins, seed=seed, slope_deg=slope)
    sim = SimRobot(ws, seed=seed)
    perc, gp = bat_node_params(ws, dict(cam_pitch_up_deg=pitch_err, cam_z=z_err))
    gp["strike_trim_deg"] = bias_err         # a launch table that is off by a constant angle (a mis-calibrated bat)
    vis = Vision(vision_params(perc))
    cs = ws.camera
    vis.set_camera(cs.K(), cs.dist, cs.width, cs.height)
    log = (lambda s: None) if quiet else print
    game = BatGame(BatParams(strategy=strategy, use_look=look, max_balls=max_balls, **gp), log=log)
    ref = BatReferee(sim, seed=seed, max_balls=max_balls)
    rng = np.random.default_rng(seed + 7)
    q, seq = [], 0
    t_cam = t_odom = t_ctrl = t_vid = t_scan = 0.0
    writer = rr = last_dbg = None
    if video:
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 480))
    while True:
        t = sim.d.time
        if t >= t_odom:
            o, _ = sim.read_odom()
            seq += 1
            heapq.heappush(q, (t + 0.01 + rng.exponential(0.01), seq, "odom", (t, *o)))
            t_odom += 1 / 30
        if t >= t_cam:
            img = sim.render_camera()
            if rng.random() > 0.03:
                seq += 1
                heapq.heappush(q, (t + 0.05 + rng.exponential(0.03), seq, "img", (t, img)))
            t_cam += 1 / cs.fps
        if t >= t_scan:                              # the LDS: 360 rays at 5 Hz
            seq += 1
            heapq.heappush(q, (t + 0.02 + rng.exponential(0.02), seq, "scan", (t, sim.read_scan())))
            t_scan += 0.2
        while q and q[0][0] <= t:
            _, _, kind, pl = heapq.heappop(q)
            if kind == "odom":
                game.on_odom(*pl)
            elif kind == "scan":
                game.on_scan(pl[0], pl[1], 0.0, 2 * math.pi / len(pl[1]))
            elif kind == "img":
                bgr = cv2.cvtColor(pl[1], cv2.COLOR_RGB2BGR)
                bgr = cv2.imdecode(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)
                res = vis.process(bgr)
                game.on_detections(pl[0], dict(ball=res["ball"].as_dict() if res["ball"] else None,
                                               pins=[d.as_dict() for d in res["pins"]]))
                last_dbg = Vision.draw(res) if writer is not None else None
            elif kind == "cmd":
                sim.set_cmd(*pl, t)
        if t >= t_ctrl:
            v, w = game.tick(t)
            ref.on_state(t, game.state, game.release_info)
            seq += 1
            heapq.heappush(q, (t + 0.01 + rng.exponential(0.015), seq, "cmd", (v, w)))
            t_ctrl += 0.05
            r = ref.update(t)
            if r == "next":
                game.request_next()
            elif r == "end":
                break
        if writer is not None and t >= t_vid and last_dbg is not None:
            if rr is None:
                import mujoco
                rr = mujoco.Renderer(sim.m, 480, 640)
            ov = sim.render_view("overview", 640, 480, rr)[..., ::-1]
            frame = np.hstack([ov, last_dbg])
            cv2.putText(frame, f"t={t:5.1f}s {game.state} ball {ref.ball_idx + 1}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            writer.write(frame)
            t_vid += 0.2
        sim.step(5)
    if writer is not None:
        writer.release()
    sim.close()
    return dict(seed=seed, ball=ball, crr=ws.crr, slope_deg=math.degrees(math.hypot(*ws.slope)), **ref.summary(),
                score_est=game.score_est, events=game.events, notes=game.notes,
                strike={k: gp[k] for k in ("strike_rho", "strike_x", "strike_y", "strike_v")})


def _job(kw):
    try:
        return run_episode(**kw)
    except Exception as e:                       # one bad seed must not sink the batch
        import traceback
        return dict(seed=kw["seed"], error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(), balls=[], total_pins=0)


def residuals(res):
    """{x: [true lateral position of the ball - what the table predicted]} over all swings."""
    from turtlebowl.shot import StrikeModel
    out = {}
    for r in res:
        gp = r.get("strike")
        if not gp:
            continue
        sm = StrikeModel(rho=gp["strike_rho"], x=gp["strike_x"], y=gp["strike_y"], v_release=gp["strike_v"])
        for b in r["balls"]:
            for x, y in zip(b.get("curve_x", []), b.get("curve_y", [])):
                out.setdefault(x, []).append(y - sm.lateral(b["rho_est"], x))
    return out


def calibrate(res, path):
    """Fold the mean residual back into the launch table (all rows alike) and save it. This
    is the sim's version of practice swings on the real robot."""
    tab = json.load(open(path))
    rs = residuals(res)
    xs = [x for x in tab["x"] if len(rs.get(x, [])) >= 4]
    if not xs:
        print("not enough swings to calibrate")
        return
    corr = [float(np.mean(rs[x])) for x in xs]
    full = np.interp(tab["x"], xs, corr)          # held constant beyond the last measured distance
    for row in tab["rows"]:
        row["y"] = [round(float(y + c), 4) for y, c in zip(row["y"], full)]
    tab["source"] = "sim: tools/bat_strike.py table, then corrected in closed loop (tools/bat_dev_loop.py --calibrate)"
    json.dump(tab, open(path, "w"), indent=1)
    print("launch table corrected by (cm): " + ", ".join(f"{x:.2f} m: {c*100:+.1f}" for x, c in zip(xs, corr) if x in (0.2, 0.32, 0.44, 0.6)))


def summarise(res):
    balls = [b for r in res for b in r["balls"]]
    swung = [b for b in balls if b.get("swung")]
    f = lambda k: np.array([b[k] for b in swung if b.get(k) is not None], float)
    line = lambda a, s=1.0: (f"{np.median(np.abs(a))*s:.1f} (90%: {np.percentile(np.abs(a), 90)*s:.1f})" if len(a) else "n/a")
    n = len(res)
    out = [f"frames {n}, errors {sum('error' in r for r in res)}; balls swung {len(swung)}/{sum(len(r['balls']) for r in res)}"
           f" (planned {n * 2} at most)",
           f"pins per frame: mean {np.mean([r['total_pins'] for r in res]):.1f}, median {np.median([r['total_pins'] for r in res]):.0f}, "
           f"all ten down in {sum(r['total_pins'] == 10 for r in res)}/{n} frames; pins per swing {np.mean([b['pins_down'] for b in swung]) if swung else 0:.1f}",
           f"ball 1 pins: mean {np.mean([r['balls'][0]['pins_down'] for r in res if r['balls']]):.1f}; swings with 0 pins: "
           f"{sum(b['pins_down'] == 0 for b in swung)}",
           f"bat touched a standing pin: {sum(bool(b.get('bat_hit_standing_pin')) for b in balls)} balls; "
           f"ball disturbed before the swing (> 5 mm): {sum(b.get('ball_moved_before_swing', 0) > 0.005 for b in swung)}",
           f"ball's closest pass to the aim point (cm): {line(f('miss_true'), 100)}; aim point to the nearest standing pin (cm): "
           f"{line(f('aim_to_pin'), 100)}; odometry error at swing (cm): {line(f('odom_err'), 100)}",
           "true path minus the launch table, in the frame the robot aims in (cm, mean +- sd, n): " + ", ".join(
               f"{x:.2f} m: {np.mean(v)*100:+.1f} +- {np.std(v)*100:.1f} ({len(v)})" for x, v in sorted(residuals(res).items())
               if x in (0.2, 0.32, 0.44, 0.6) and len(v) >= 3),
           f"ball as believed vs true, in the robot frame: bearing {np.mean(f('ball_bearing_err_deg')):+.1f} deg mean "
           f"({line(f('ball_bearing_err_deg'))} abs), distance {np.mean(f('rho_est') - f('rho_true'))*100:+.1f} cm mean; "
           f"true hit distance {np.mean(f('rho_true'))*100:.1f} cm",
           f"release speed (m/s): {np.mean(f('v_release')):.2f}; time per ball (s): {np.median([b['t_used'] for b in balls]):.0f}"]
    ends = {}
    for b in balls:
        ends[b.get("end_state")] = ends.get(b.get("end_state"), 0) + 1
    out.append(f"end states: {ends}")
    for r in res:
        for t_, why in r.get("notes", []):
            out.append(f"  seed {r['seed']} t={t_}: {why}"[:230])
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--ball", default="hockey65")
    ap.add_argument("--pins", default="print95")
    ap.add_argument("--strategy", default="expected")
    ap.add_argument("--no-look", action="store_true")
    ap.add_argument("--slope", type=float, default=0.0)
    ap.add_argument("--pitch-err", type=float, default=0.0)
    ap.add_argument("--z-err", type=float, default=0.0)
    ap.add_argument("--bias-err", type=float, default=0.0)
    ap.add_argument("--video")
    ap.add_argument("--out")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--calibrate", metavar="TABLE.json", help="fold the measured path error back into this launch table")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    kw = dict(ball=a.ball, pins=a.pins, strategy=a.strategy, look=not a.no_look, slope=a.slope, pitch_err=a.pitch_err,
              z_err=a.z_err, bias_err=a.bias_err)
    if len(seeds) == 1:
        r = run_episode(seeds[0], video=a.video, quiet=not a.verbose, **kw)
        print(json.dumps(r, default=float))
        return
    with Pool(a.jobs) as pool:
        res = pool.map(_job, [dict(seed=s, **kw) for s in seeds], chunksize=1)
    for r in res:
        if "error" in r:
            print(f"seed {r['seed']}: {r['error']}")
    print(summarise(res))
    if a.calibrate:
        calibrate(res, a.calibrate)
    if a.out:
        json.dump(res, open(a.out, "w"), default=float)


if __name__ == "__main__":
    main()
