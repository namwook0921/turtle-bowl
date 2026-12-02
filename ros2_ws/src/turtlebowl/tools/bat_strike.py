"""Open-loop bat strikes with ground truth (no camera, no planner): what does a swing do?

  python tools/bat_strike.py balls          # launch speed / direction / roll distance per ball
  python tools/bat_strike.py radius         # ... against where along the bat the ball is struck
  python tools/bat_strike.py pins           # pins down against ball-to-head-pin distance
  python tools/bat_strike.py table OUT.json # the bias/speed table the planner uses

The robot stands with the ball `gap` in front of the bat's strike face at radius `hit_r`,
turns clockwise by `backswing_deg`, then spins counter-clockwise at the firmware's rate
limit. Angles are reported relative to the tangent at the ball: `launch_deg` is how far the
ball's path is rotated (counter-clockwise positive) from the direction "90 deg left of the
line from the robot's centre to the ball".
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from turtlebowl.sim.world import WorldSpec, Layout, MOUNTS, BALLS, PINS, BallSpec, rack_positions  # noqa: E402
from turtlebowl.sim.robot import SimRobot  # noqa: E402
from turtlebowl.sim.tb3_model import BatSpec, ball_address  # noqa: E402

FAR = (3.3, 0.2)          # where the rack is parked when a run has no pins in play
CURVE_X = [round(0.04 * k, 2) for k in range(1, 31)]     # where along the tangent the ball's path is sampled (m)
ROBOT = (1.0, 0.0)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def strike(ball: BallSpec = BALLS["billiard"], pins=PINS["print95"], bat: BatSpec | None = None, hit_r=None,
           gap=0.010, backswing_deg=150.0, w_swing=2.84, crr=0.05, seed=0, head_dist=None, aim_deg=0.0,
           aim_off=0.0, lateral=0.0, rack_yaw_deg=0.0, slope=(0.0, 0.0), t_max=14.0, trace=False, follow_deg=40.0, motor=None):
    """One swing. head_dist: put the head pin this far from the ball along the ball's expected
    free path: the line `aim_deg` off the tangent that passes `aim_off` to the left of the
    ball's start (both measured by earlier swings), then shifted sideways by `lateral`."""
    bat = bat or BatSpec()
    hit_r = hit_r or bat.hit_r
    bx, by = ball_address(bat, ball.radius, gap, hit_r)
    B = np.array([ROBOT[0] + bx, ROBOT[1] + by])
    phi = math.atan2(by, bx)
    tangent = phi + math.pi / 2
    if head_dist is None:
        head, ryaw = FAR, 0.0
    else:
        th = tangent + math.radians(aim_deg)
        u, n = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        head = tuple(B + head_dist * u + (aim_off + lateral) * n)
        ryaw = th + math.radians(rack_yaw_deg)
    ws = WorldSpec(ball=ball, pins=pins, mount=MOUNTS["bat"], bat=bat, crr=crr, slope=slope,
                   layout=Layout(robot_xy=ROBOT, robot_yaw=0.0, ball_xy=tuple(B), head_xy=head, rack_yaw=ryaw))
    sim = SimRobot(ws, seed=seed, render=False)
    for k, v in (motor or {}).items():          # e.g. dict(w_noload=6.39): the wheel motors' no-load speed in rad/s
        setattr(sim.motor_l, k, v)
        setattr(sim.motor_r, k, v)
    d = sim.d
    yaw_cum, last = 0.0, sim.true_pose()[2]

    def run(w, until, t_lim):
        nonlocal yaw_cum, last
        t_end = d.time + t_lim
        while d.time < t_end:
            sim.set_cmd(0.0, w, d.time)
            sim.step(2)
            y = sim.true_pose()[2]
            yaw_cum += wrap(y - last)
            last = y
            if until():
                return True
        return False

    run(0.0, lambda: False, 0.3)
    b0 = sim.ball_pos()[:2].copy()
    back = math.radians(backswing_deg)
    run(-1.5, lambda: yaw_cum <= -back + 0.06, 8.0)
    run(0.0, lambda: False, 0.5)
    disturbed = float(np.linalg.norm(sim.ball_pos()[:2] - b0))
    fouls_before = sim.standing_fouls
    # swing: full rate until 40 deg past the address heading, then stop
    w_at, v_peak, p5, p15, v5 = 0.0, 0.0, None, None, None
    w_max = w_rel = 0.0
    pa = pb = None
    d_peak = 0.0
    pts = [B.copy()]
    path = []
    t_end = d.time + t_max
    stop_at = math.radians(follow_deg)
    swinging = True
    while d.time < t_end:
        sim.set_cmd(0.0, w_swing if swinging else 0.0, d.time)
        sim.step(2)
        y = sim.true_pose()[2]
        yaw_cum += wrap(y - last)
        last = y
        if swinging and yaw_cum >= stop_at:
            swinging = False
        bp = sim.ball_pos()[:2]
        dist = float(np.linalg.norm(bp - b0))
        sp = sim.ball_speed()
        if dist < 0.0003:
            w_at = float(d.cvel[sim.base][2])            # yaw rate just before contact
        w_max = max(w_max, float(d.cvel[sim.base][2]))
        if sp > v_peak:
            v_peak, d_peak = sp, dist                    # the ball leaves the bat at its top speed
            w_rel = float(d.cvel[sim.base][2])
        if pa is None and dist >= 0.28:
            pa = bp.copy()
        if pb is None and dist >= 0.45:
            pb = bp.copy()
        if p5 is None and dist >= 0.05:
            p5, v5 = bp.copy(), sp
        if p15 is None and dist >= 0.15:
            p15 = bp.copy()
        if np.linalg.norm(bp - pts[-1]) > 0.004:
            pts.append(bp.copy())
        if trace:
            path.append((d.time, float(bp[0]), float(bp[1]), sp))
        if not swinging and sp < 0.004 and d.time > t_end - t_max + 1.5:
            if all(np.linalg.norm(d.cvel[b][3:6]) < 0.02 for b in sim.pins):
                break
    bp = sim.ball_pos()[:2]
    out = dict(ball=ball.name, hit_r=hit_r, w_contact=w_at, w_release=w_rel, w_max=w_max, v_peak=v_peak, v_5cm=v5, d_release=d_peak,
               roll=float(np.linalg.norm(bp - b0)), disturbed=disturbed, crr=crr,
               pins_down=len(sim.pins_down()) if head_dist is not None else 0,
               robot_touched_pin=sim.standing_fouls > 0, backswing_touched_pin=fouls_before > 0)
    if p5 is not None:
        q = p15 if p15 is not None else bp
        if np.linalg.norm(q - p5) > 0.01:
            out["launch_deg"] = math.degrees(wrap(math.atan2(q[1] - p5[1], q[0] - p5[0]) - tangent))
    if pa is not None:
        q = pb if pb is not None else bp
        if np.linalg.norm(q - pa) > 0.03:
            fd = math.atan2(q[1] - pa[1], q[0] - pa[0])
            out["free_deg"] = math.degrees(wrap(fd - tangent))
            # where the straight free path passes the ball's starting point (left positive)
            out["free_off"] = float(-(pa[0] - B[0]) * math.sin(fd) + (pa[1] - B[1]) * math.cos(fd))
    if head_dist is None and len(pts) > 3:
        # the path in the tangent frame: x along the tangent from the ball's start, y to the left
        rel = np.array(pts) - B
        px = rel @ np.array([math.cos(tangent), math.sin(tangent)])
        py = rel @ np.array([-math.sin(tangent), math.cos(tangent)])
        keep = np.concatenate([[True], np.diff(np.maximum.accumulate(px)) > 0])
        out["curve"] = [float(np.interp(x, px[keep], py[keep])) if x <= px.max() else None for x in CURVE_X]
    if trace:
        out["path"] = path
    return out


# ----------------------------------------------------------------------------- sweeps
CANDIDATES = {
    # name: (radius m, mass kg, hollow)   masses of the non-billiard balls are catalogue-typical, UNMEASURED
    "billiard 57 mm 168 g": (0.0286, 0.168, False),
    "lacrosse 63 mm 145 g": (0.0315, 0.145, False),
    "hard plastic 2in 70 g": (0.0254, 0.070, False),
    "golf 43 mm 46 g": (0.02135, 0.0459, False),
    "wood 2in 45 g": (0.0254, 0.045, False),
    "street hockey 65 mm 50 g": (0.0325, 0.050, True),
    "hollow toy 70 mm 12 g": (0.035, 0.012, True),
}


def ball_spec(name):
    r, m, hollow = CANDIDATES[name]
    return replace(BALLS["billiard"], name=name, radius=r, mass=m, shell=hollow)


def _job(kw):
    return strike(**kw)


def sweep(jobs, procs=None):
    with Pool(procs or min(8, os.cpu_count() or 2)) as pool:
        return pool.map(_job, jobs)


def mean_sd(vals):
    v = [x for x in vals if x is not None]
    return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"), float("nan"))


def cmd_balls():
    print(f"{'ball':28s} {'bat yaw rate':>12s} {'v at 5 cm':>10s} {'launch deg':>11s} {'roll crr .035':>13s} {'.05':>6s} {'.065':>6s}")
    for name in CANDIDATES:
        b = ball_spec(name)
        res = sweep([dict(ball=b, crr=c, seed=s) for c in (0.035, 0.05, 0.065) for s in range(4)])
        by = {c: [r for r in res if r["crr"] == c] for c in (0.035, 0.05, 0.065)}
        v, vs = mean_sd([r["v_5cm"] for r in res])
        a, as_ = mean_sd([r.get("launch_deg") for r in res])
        w, _ = mean_sd([r["w_contact"] for r in res])
        rolls = [mean_sd([r["roll"] for r in by[c]])[0] for c in by]
        print(f"{name:28s} {w:9.2f} r/s {v:6.2f}±{vs:.2f} {a:+7.1f}±{as_:.1f} {rolls[0]:10.2f} m {rolls[1]:6.2f} {rolls[2]:6.2f}")


def cmd_radius(name="billiard 57 mm 168 g"):
    b = ball_spec(name)
    print(f"{name}: hit radius -> speed at 5 cm, launch direction")
    for hr in (0.14, 0.18, 0.22, 0.26, 0.30, 0.33):
        res = sweep([dict(ball=b, hit_r=hr, seed=s) for s in range(6)])
        v, vs = mean_sd([r["v_5cm"] for r in res])
        a, as_ = mean_sd([r.get("launch_deg") for r in res])
        print(f"  r = {hr:.2f} m   v = {v:.2f} ± {vs:.2f} m/s   launch {a:+.1f} ± {as_:.1f} deg")
    print("backswing angle (r = 0.30):")
    for bs in (40, 90, 150, 240, 320):
        res = sweep([dict(ball=b, backswing_deg=bs, seed=s) for s in range(4)])
        v, vs = mean_sd([r["v_5cm"] for r in res])
        a, as_ = mean_sd([r.get("launch_deg") for r in res])
        print(f"  backswing {bs:3d} deg   v = {v:.2f} ± {vs:.2f} m/s   launch {a:+.1f} ± {as_:.1f} deg")


def cmd_table(out, name):
    """What shot.py aims with, for one ball: the ball's path in the tangent frame (it hooks
    left while it is still skidding, so it is a curve, not a line), release speed and
    distance, each against hit radius. On the real robot, replace it with practice swings."""
    b = ball_spec(name) if name in CANDIDATES else BALLS[name]
    xb = BatSpec().face_x + b.radius + 0.010
    rows = []
    for hr in np.arange(0.22, 0.285, 0.02):
        res = sweep([dict(ball=b, hit_r=float(hr), seed=s, crr=c) for s in range(8) for c in (0.035, 0.05, 0.065)])
        ys = np.array([[np.nan if v is None else v for v in r["curve"]] for r in res])
        n_ok = (~np.isnan(ys)).sum(0)
        use = n_ok >= 0.75 * len(res)                    # distances most swings reach
        row = dict(hit_r=round(float(hr), 3), rho=round(math.hypot(float(hr), xb), 4),
                   y=[round(float(v), 4) for v in np.nanmean(ys[:, use], 0)],
                   y_sd=[round(float(v), 4) for v in np.nanstd(ys[:, use], 0)])
        for key, src in (("v_release", "v_peak"), ("d_release", "d_release")):
            mu, sd = mean_sd([r.get(src) for r in res])
            row[key], row[key + "_sd"] = round(mu, 4), round(sd, 4)
        rows.append(row)
        k30, k60 = CURVE_X.index(0.32), CURVE_X.index(0.6)
        print(f"hit r {hr:.2f}: {len(row['y'])} points to {CURVE_X[len(row['y'])-1]:.2f} m; left of the tangent by "
              f"{row['y'][k30]*100:+.1f} +- {row['y_sd'][k30]*100:.1f} cm at 0.32 m"
              + (f", {row['y'][k60]*100:+.1f} +- {row['y_sd'][k60]*100:.1f} cm at 0.60 m" if len(row['y']) > k60 else "")
              + f"; release {row['v_release']:.2f} m/s at {row['d_release']*100:.0f} cm")
    n = min(len(r["y"]) for r in rows)
    for r in rows:
        r["y"], r["y_sd"] = r["y"][:n], r["y_sd"][:n]
    json.dump(dict(ball=b.name, radius=b.radius, mass=b.mass, source="sim: tools/bat_strike.py table",
                   x=CURVE_X[:n], rows=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "balls"
    if what == "balls":
        cmd_balls()
    elif what == "radius":
        cmd_radius(*sys.argv[2:3])
    elif what == "table":
        cmd_table(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "hockey65")
