"""Compare the pushers on the same pins, each through its whole pipeline without ROS:
webcam frame -> vision -> game logic -> cmd_vel, with the Wi-Fi delays imitated.

  python tools/compare_mounts.py side_u sidecar_u bat --seeds 0-15 --jobs 8 [--out DIR]
  python tools/compare_mounts.py sidecar_u --seeds 4 --video /tmp/sidecar.mp4     # one frame, with a video

side_u      the U low in front of the robot, 4.5 cm left of centre (game.py)
sidecar_u   the U as a side carriage beside the left wheel (game.py, same logic)
bat         the 35 cm bat (batgame.py)

The U mounts push the ball up to the pins and stop short; the bat throws from where the
ball lies. So their layouts differ: for the U the ball starts anywhere in the patch, for the
bat 0.33-0.60 m in front of the pins (sim/bat_setup.py). Pins are the printed top-heavy
ones for all three; the ball is the one each was tuned with unless --ball is given.
"""
import argparse
import heapq
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from turtlebowl.game import Game, GameParams  # noqa: E402
from turtlebowl.sim import presets  # noqa: E402
from turtlebowl.sim.referee import Referee  # noqa: E402
from turtlebowl.sim.robot import SimRobot  # noqa: E402
from turtlebowl.sim.bat_setup import vision_params  # noqa: E402
from turtlebowl.vision import Vision, VisionParams  # noqa: E402
import bat_dev_loop  # noqa: E402

DEFAULT_BALL = dict(side_u="billiard", sidecar_u="billiard", bat="hockey65")


def run_u_episode(seed, mount, ball, pins, video=None):
    """One frame (two balls) with a U mount: tools/dev_loop.py as a function.
    video: write a side-by-side mp4 (overview camera, and the robot's webcam with detections)."""
    ws = presets.world(mount, ball, pins, seed)
    sim = SimRobot(ws, seed=seed)
    perc, bowl = presets.node_params(ws)
    vis = Vision(vision_params(perc))
    cs = ws.camera
    vis.set_camera(cs.K(), cs.dist, cs.width, cs.height)
    game = Game(GameParams(**bowl), log=lambda s: None)
    ref = Referee(sim)
    rng = np.random.default_rng(seed + 7)
    q, seq = [], 0
    t_cam = t_odom = t_ctrl = t_vid = 0.0
    hits0 = 0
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
        while q and q[0][0] <= t:
            _, _, kind, pl = heapq.heappop(q)
            if kind == "odom":
                game.on_odom(*pl)
            elif kind == "img":
                bgr = cv2.cvtColor(pl[1], cv2.COLOR_RGB2BGR)
                bgr = cv2.imdecode(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)
                res = vis.process(bgr)
                game.on_detections(pl[0], dict(ball=res["ball"].as_dict() if res["ball"] else None,
                                               pins=[d.as_dict() for d in res["pins"]]))
                last_dbg = Vision.draw(res) if writer is not None else None
            elif kind == "cmd":
                sim.set_cmd(*pl, t)
        if writer is not None and t >= t_vid and last_dbg is not None:
            if rr is None:
                import mujoco
                rr = mujoco.Renderer(sim.m, 480, 640)
            frame = np.hstack([sim.render_view("overview", 640, 480, rr)[..., ::-1], last_dbg])
            hit = "  ROBOT TOUCHED A STANDING PIN" if sim.standing_fouls > hits0 else ""
            cv2.putText(frame, f"t={t:5.1f}s {game.state} ball {ref.ball_idx + 1}{hit}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            writer.write(frame)
            t_vid += 0.2
        if t >= t_ctrl:
            v, w = game.tick(t)
            ref.on_state(t, game.state, game.release_info)
            seq += 1
            heapq.heappush(q, (t + 0.01 + rng.exponential(0.015), seq, "cmd", (v, w)))
            t_ctrl += 0.05
            r = ref.update(t)
            if r in ("next", "end"):
                # same measure as the bat's referee: did the robot touch a pin that was still standing?
                ref.results[-1]["robot_hit_standing_pin"] = sim.standing_fouls > hits0
                hits0 = sim.standing_fouls
            if r == "next":
                game.request_next()
            elif r == "end":
                break
        sim.step(5)
    if writer is not None:
        writer.release()
    sim.close()
    return dict(seed=seed, mount=mount, ball=ball, crr=ws.crr, **ref.summary())


def _job(kw):
    try:
        if kw["mount"] == "bat":
            return dict(bat_dev_loop.run_episode(kw["seed"], ball=kw["ball"], video=kw.get("video")), mount="bat")
        return run_u_episode(**kw)
    except Exception as e:
        import traceback
        return dict(seed=kw["seed"], mount=kw["mount"], error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(),
                    balls=[], total_pins=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mounts", nargs="+")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--pins", default="print95")
    ap.add_argument("--ball")
    ap.add_argument("--out")
    ap.add_argument("--video", help="with one mount and one seed: write a side-by-side mp4 of the frame")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    jobs = [dict(seed=s, mount=m, ball=a.ball or DEFAULT_BALL.get(m, "billiard"), pins=a.pins) for m in a.mounts for s in seeds]
    if a.video and len(jobs) == 1:
        jobs[0]["video"] = a.video
        res = [_job(jobs[0])]
    else:
        with Pool(a.jobs) as pool:
            res = pool.map(_job, jobs, chunksize=1)
    print(f"{'mount':10s} {'ball':9s} {'frames':>6s} {'pins/frame':>10s} {'median':>6s} {'ball 1':>6s} {'ball 2':>6s} "
          f"{'10 down':>7s} {'balls thrown':>12s} {'robot hit a standing pin':>24s} {'s/ball':>6s}")
    for m in a.mounts:
        rs = [r for r in res if r["mount"] == m]
        for r in rs:
            if "error" in r:
                print(f"  seed {r['seed']}: {r['error']}")
        balls = [b for r in rs for b in r["balls"]]
        thrown = [b for b in balls if b.get("swung") or b.get("released")]
        b1 = [r["balls"][0]["pins_down"] for r in rs if len(r["balls"]) > 0]
        b2 = [r["balls"][1]["pins_down"] for r in rs if len(r["balls"]) > 1]
        tot = [r["total_pins"] for r in rs]
        foul = sum(bool(b.get("bat_hit_standing_pin") or b.get("robot_hit_standing_pin")) for b in balls)
        print(f"{m:10s} {rs[0]['ball'] if rs else '':9s} {len(rs):6d} {np.mean(tot):10.1f} {np.median(tot):6.0f} "
              f"{np.mean(b1) if b1 else 0:6.1f} {np.mean(b2) if b2 else 0:6.1f} {sum(t == 10 for t in tot):7d} "
              f"{len(thrown):5d} of {len(rs) * 2:<3d} {foul:17d} balls {np.median([b['t_used'] for b in balls]) if balls else 0:6.0f}")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, "compare_mounts.json"), "w"), default=float)


if __name__ == "__main__":
    main()
