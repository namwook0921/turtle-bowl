"""Domain-randomised comparison of bowling configurations.

usage:  python experiments.py [N_TRIALS]     (default 100)
writes: results/trials.csv, results/summary.csv, results/*.png
"""
import sys, os, csv, math, json
from multiprocessing import Pool
import numpy as np
from sim import Config, run_trial, sample_dr
from scene import RobotParams, SceneParams

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

LANE = float(os.environ.get("LANE", "1.0"))   # m, robot centre to head pin
SC = lambda: SceneParams(lane_distance=LANE)
SET = os.environ.get("SET", "first")

if SET == "first":   # the build the team picked first: ram with see-through cover, and the bat
    CONFIGS = [
        Config("ram_drive_exposed_cam", "drive", scene=SC()),
        Config("ram_drive_clear_cover", "drive", scene=SC(), robot=RobotParams(camera_mode="cover")),
        Config("bat_spin_L25cm_150g", "spin", scene=SC(),
               robot=RobotParams(attachment="bat", bat_length=0.25, bat_mass=0.15)),
        Config("bat_spin_L35cm_150g", "spin", scene=SC(),
               robot=RobotParams(attachment="bat", bat_length=0.35, bat_mass=0.15)),
        Config("bat_spin_L25cm_150g_clear_cover", "spin", scene=SC(),
               robot=RobotParams(attachment="bat", bat_length=0.25, bat_mass=0.15, camera_mode="cover")),
    ]
else:
    CONFIGS = [
    Config("ram_drive_exposed_cam", "drive", scene=SC()),
    Config("ram_drive_plastic_cover", "drive", scene=SC(), robot=RobotParams(camera_mode="cover")),
    Config("ram_drive_raised_cam", "drive", scene=SC(), robot=RobotParams(camera_mode="raised")),
    Config("ram_spin_chassis", "spin", scene=SC()),
    Config("bat_spin_L25cm_150g", "spin", scene=SC(), robot=RobotParams(attachment="bat", bat_length=0.25, bat_mass=0.15)),
    Config("bat_spin_L35cm_150g", "spin", scene=SC(), robot=RobotParams(attachment="bat", bat_length=0.35, bat_mass=0.15)),
    Config("servo_SG90_arm15cm_head100g", "servo", servo="SG90", scene=SC(),
           robot=RobotParams(attachment="pendulum", pend_arm_len=0.15, pend_head_mass=0.10)),
    Config("servo_MG996R_arm10cm_head20g", "servo", servo="MG996R", scene=SC(),
           robot=RobotParams(attachment="pendulum", pend_arm_len=0.10, pend_head_mass=0.02)),
    Config("servo_MG996R_arm15cm_head20g", "servo", servo="MG996R", scene=SC(),
           robot=RobotParams(attachment="pendulum", pend_arm_len=0.15, pend_head_mass=0.02)),
    Config("spring_kicker_k0.3_head100g", "spring", scene=SC(),
           robot=RobotParams(attachment="pendulum", pend_spring_k=0.3, pend_head_mass=0.10)),
    ]
OUT = os.path.join(OUT, f"{SET}_lane{LANE:g}m")
os.makedirs(OUT, exist_ok=True)
# Aim calibration for the bat: the rotating bat launches the ball a few degrees
# off-axis (contact normal rotates during the hit). Measure the nominal heading
# once and shift the setup sideways so the nominal path crosses the head pin.
for c in CONFIGS:
    if c.robot.attachment == "bat":
        h = run_trial(c, None)["heading_deg"]
        c.aim_y = -(c.scene.lane_distance - 0.06) * math.tan(math.radians(h))

FIELDS = ["name", "trial", "v_ball_max", "heading_deg", "y_at_deck", "pins_down",
          "cam_force_max", "robot_tilt_max", "t_contact"]


def job(args):
    ci, k = args
    cfg = CONFIGS[ci]
    rng = None if k < 0 else np.random.default_rng(1000 * ci + k)
    try:
        r = run_trial(cfg, rng, record=(k < 20))
    except ValueError as e:  # infeasible placement under DR: count as a miss
        print(e, flush=True)
        r = dict(name=cfg.name, contact=False, t_contact=float("nan"), v_ball_max=0.0,
                 heading_deg=float("nan"), y_at_deck=float("nan"), pins_down=0,
                 cam_force_max=0.0, robot_tilt_max=0.0, dr=sample_dr(rng), traj=None)
    r["trial"] = k
    return ci, r


def stats(x):
    x = np.asarray([v for v in x if not math.isnan(v)])
    if len(x) == 0:
        return dict(mean=float("nan"), std=float("nan"), p5=float("nan"), p95=float("nan"))
    return dict(mean=x.mean(), std=x.std(), p5=np.percentile(x, 5), p95=np.percentile(x, 95))


if __name__ == "__main__":
    # Ram configs roll at ~0.2 m/s and need ~15 s of sim each, so they get fewer
    # trials (their spread is small and they never reach the pins with energy).
    nk = lambda c: N if SET == "first" else (max(10, N * 3 // 10) if c.name.startswith("ram") else N)
    jobs = [(ci, k) for ci, c in enumerate(CONFIGS) for k in range(-1, nk(c))]
    jobs.sort(key=lambda j: not CONFIGS[j[0]].name.startswith("ram"))  # slow ones first
    nominal, trials = {}, {c.name: [] for c in CONFIGS}
    with Pool(os.cpu_count()) as p:
        for n, (ci, r) in enumerate(p.imap_unordered(job, jobs, chunksize=2)):
            name = CONFIGS[ci].name
            if r["trial"] < 0:
                nominal[name] = r
            else:
                trials[name].append(r)
            if n % 50 == 0:
                print(f"{n}/{len(jobs)}", flush=True)

    with open(os.path.join(OUT, "trials.csv"), "w", newline="") as f:
        w = csv.writer(f)
        drkeys = sorted(next(iter(trials.values()))[0]["dr"].keys())
        w.writerow(FIELDS + ["dr_" + k for k in drkeys])
        for name, rs in trials.items():
            for r in sorted(rs, key=lambda r: r["trial"]):
                w.writerow([r[k] for k in FIELDS] + [r["dr"][k] for k in drkeys])

    rows = []
    for c in CONFIGS:
        rs = trials[c.name]
        v = stats([r["v_ball_max"] for r in rs])
        h = stats([r["heading_deg"] for r in rs])
        y = stats([r["y_at_deck"] for r in rs])
        pins = [r["pins_down"] for r in rs]
        nom = nominal[c.name]
        rows.append(dict(
            config=c.name,
            v_nominal=round(nom["v_ball_max"], 3),
            v_mean=round(v["mean"], 3), v_std=round(v["std"], 3),
            v_p5=round(v["p5"], 3), v_p95=round(v["p95"], 3),
            heading_mean_deg=round(h["mean"], 2), heading_std_deg=round(h["std"], 2),
            y_deck_std_cm=round(100 * y["std"], 1),
            reached_pins_pct=round(100 * np.mean([not math.isnan(r["y_at_deck"]) for r in rs]), 0),
            pins_mean=round(float(np.mean(pins)), 2), pins_std=round(float(np.std(pins)), 2),
            strike_pct=round(100 * np.mean([p_ == 10 for p_ in pins]), 0),
            cam_hit_pct=round(100 * np.mean([r["cam_force_max"] > 0 for r in rs]), 0),
            cam_force_max_N=round(max(r["cam_force_max"] for r in rs), 1),
            robot_tilt_max_deg=round(max(r["robot_tilt_max"] for r in rs), 1),
        ))
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    trajs = {c.name: [r["traj"] for r in trials[c.name] if r["traj"]] for c in CONFIGS}
    for c in CONFIGS:
        trajs[c.name].insert(0, nominal[c.name]["traj"])
    with open(os.path.join(OUT, "trajectories.json"), "w") as f:
        json.dump(trajs, f)
    for r in rows:
        print(r)
