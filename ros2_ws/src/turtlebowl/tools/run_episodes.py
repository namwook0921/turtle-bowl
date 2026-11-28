"""Run full ROS episodes (sim robot + perception + bowler, over real ROS topics) in
parallel, each in its own ROS_DOMAIN_ID, and summarise the referee's scores.

usage (from ros2_ws, after `colcon build --packages-select turtlebowl` and sourcing):
  python3 src/turtlebowl/tools/run_episodes.py OUT_DIR --seeds 0-11 --mount side_u [--jobs 4]
        [--video-first 2] [--extra pitch_err:=1.5 release_gap:=0.03]
Needs mujoco importable by the ROS python (PYTHONPATH with the venv's site-packages)
and MUJOCO_GL=osmesa on a headless machine."""
import argparse
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DOMAINS = queue.Queue()


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def run_one(args, seed, k):
    tag = f"{args.mount}_{args.ball}_{args.pins}_s{seed}"
    res = os.path.join(args.out, f"{tag}.json")
    log = os.path.join(args.out, f"{tag}.log")
    if os.path.exists(res) and not args.force:
        return json.load(open(res))
    cmd = ["ros2", "launch", "turtlebowl", "sim_bowl.launch.py", f"mount:={args.mount}", f"ball:={args.ball}",
           f"pins:={args.pins}", f"seed:={seed}", f"results:={res}"] + args.extra
    if k < args.video_first:
        cmd.append(f"video:={os.path.join(args.out, tag + '.mp4')}")
    # a free ROS domain per running episode (episodes sharing a domain hear each other's
    # topics); --domain-base keeps batches that run at the same time apart
    dom = DOMAINS.get()
    env = dict(os.environ, ROS_DOMAIN_ID=str(dom))
    t0 = time.time()
    with open(log, "w") as f:
        try:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            f.write("\nTIMEOUT (wall)\n")
            subprocess.run(["pkill", "-f", f"seed:={seed} "], check=False)
        finally:
            DOMAINS.put(dom)
    if os.path.exists(res):
        r = json.load(open(res))
    else:
        r = dict(seed=seed, error="no result (crash or wall timeout)", balls=[], total_pins=None)
    r["wall"] = time.time() - t0
    print(f"  seed {seed:3d}: {summarise_one(r)}  ({r['wall']:.0f} s wall)", flush=True)
    return r


def summarise_one(r):
    if r.get("error"):
        return r["error"]
    parts = []
    for b in r["balls"]:
        if b.get("released"):
            parts.append(f"ball{b['ball']+1}: {b['pins_down']} pins, gap {b['gap_true']*100:+.1f} cm, lat {b['lat_true']*100:+.1f} cm, {b['t_used']:.0f}s")
        else:
            parts.append(f"ball{b['ball']+1}: not released ({b.get('end_state')})")
    return f"total {r['total_pins']} | " + " | ".join(parts)


def summarise(rs):
    balls = [b for r in rs for b in r.get("balls", [])]
    rel = [b for b in balls if b.get("released")]
    frames_ok = [r for r in rs if not r.get("error") and r["balls"] and all(b.get("released") for b in r["balls"])
                 and (len(r["balls"]) == 2 or r.get("total_pins") == 10)]
    sg = [b["stop_gap"] * 100 for b in rel if b.get("stop_gap") is not None]
    clean = [b for b in rel if b.get("robot_pin_contacts", 0) == 0]
    s = dict(episodes=len(rs), crashed=sum(1 for r in rs if r.get("error")),
             balls=len(balls), released=len(rel), frames_complete=len(frames_ok),
             pins_per_frame=float(np.mean([r["total_pins"] for r in rs if r.get("total_pins") is not None])) if rs else None,
             pins_per_released_ball=float(np.mean([b["pins_down"] for b in rel])) if rel else None,
             gap_true_cm=[float(np.percentile([b["gap_true"] * 100 for b in rel], q)) for q in (10, 50, 90)] if rel else None,
             abs_lat_cm=[float(np.percentile([abs(b["lat_true"]) * 100 for b in rel], q)) for q in (50, 90)] if rel else None,
             time_per_ball_s=float(np.median([b["t_used"] for b in balls])) if balls else None,
             robot_pin_contacts=int(sum(b.get("robot_pin_contacts", 0) > 0 for b in balls)),
             stop_gap_cm=[float(np.percentile(sg, q)) for q in (10, 50, 90)] if sg else None,
             stopped_short_share=float(np.mean([g > 0 for g in sg])) if sg else None,
             pins_per_clean_ball=float(np.mean([b["pins_down"] for b in clean])) if clean else None,
             clean_balls=len(clean),
             failures=sorted({b.get("end_state") for b in balls if not b.get("released")} - {None}))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--mount", default="side_u")
    ap.add_argument("--ball", default="billiard")
    ap.add_argument("--pins", default="toy15")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--video-first", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--domain-base", type=int, default=100,
                    help="ROS_DOMAIN_IDs used: [base, base+jobs). Give batches that run at the same time disjoint ranges")
    ap.add_argument("--extra", nargs="*", default=[])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = parse_seeds(args.seeds)
    for d in range(args.domain_base, args.domain_base + args.jobs):
        DOMAINS.put(d)
    print(f"{len(seeds)} episodes, mount={args.mount} ball={args.ball} pins={args.pins} extra={args.extra}", flush=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        rs = list(ex.map(lambda sk: run_one(args, sk[1], sk[0]), list(enumerate(seeds))))
    s = summarise(rs)
    s.update(mount=args.mount, ball=args.ball, pins=args.pins, extra=args.extra)
    json.dump(dict(summary=s, episodes=rs), open(os.path.join(args.out, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
