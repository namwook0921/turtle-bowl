"""Straight push-and-release into the rack, no camera, no planner: how many pins fall vs
ball, pins, carpet rolling resistance (Crr), the gap at which the robot stops, and
how far off-centre the ball arrives. Robot starts 0.6 m before the head pin, aimed
along the rack axis with the U's ball line offset by `dy` from the head pin.
usage: python tools/physics_sweep.py [out.json]"""
import sys, os, json, math, itertools
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dataclasses import replace
from turtlebowl.sim.world import WorldSpec, Layout, BALLS, PINS, MOUNTS, u_geometry
from turtlebowl.sim.robot import SimRobot


def run(args):
    ball, pins, crr, gap, dy, seed, mu = args
    pin = replace(PINS[pins], friction=mu)
    ws0 = WorldSpec(ball=BALLS[ball], pins=pin, crr=crr, mount=MOUNTS["side_u"])
    u = u_geometry(ws0)
    head = (1.0, 0.0)
    # robot so that the ball line (y = u_y in robot frame) passes dy off the head pin
    rx = head[0] - 0.6
    ry = head[1] - u["y"] + dy
    ws = WorldSpec(ball=BALLS[ball], pins=pin, crr=crr, mount=MOUNTS["side_u"],
                   layout=Layout(robot_xy=(rx, ry), robot_yaw=0.0, ball_xy=(rx + u["ball_x"] + 0.01, ry + u["y"]),
                                 head_xy=head, rack_yaw=0.0))
    s = SimRobot(ws, seed=seed, render=False)
    pin_r = PINS[pins].width / 2
    stop_x = head[0] - pin_r - gap - ws.ball.radius - u["ball_x"]   # robot x at which ball front is `gap` from the pin surface
    released = False
    v_rel = None
    while s.d.time < 9.0:
        x, y, yaw = s.true_pose()
        if not released and x >= stop_x:
            released, v_rel = True, s.ball_speed()
        s.set_cmd(0.0 if released else 0.22, 0.0, s.d.time)
        s.step(10)
    down = s.pins_down()
    return dict(ball=ball, pins=pins, crr=crr, gap=gap, dy=dy, seed=seed, mu=mu, down=len(down), v_release=v_rel,
                foul=s.fouls > 0, ball_end=[float(v) for v in s.ball_pos()[:2]])


if __name__ == "__main__":
    BALL_L, PIN_L = ("billiard", "toy70"), ("toy15", "toy15_slim", "paper15", "tube10")
    CRR, GAP, DY, MU = (0.02, 0.035, 0.05, 0.065), (0.0, 0.03, 0.06, 0.10), (-0.03, 0.0, 0.015, 0.03), (0.4, 0.8)
    jobs = list(itertools.product(BALL_L, PIN_L, CRR, GAP, DY, (0,), MU))
    with Pool(max(1, os.cpu_count() - 2)) as p:
        res = p.map(run, jobs, chunksize=4)
    out = sys.argv[1] if len(sys.argv) > 1 else "physics_sweep.json"
    json.dump(res, open(out, "w"), indent=1)
    for ball, pins in itertools.product(BALL_L, PIN_L):
        sel = [r for r in res if r["ball"] == ball and r["pins"] == pins]
        print(f"\n{ball} + {pins}: mean pins down (over dy, pin friction)   [rows: Crr, cols: stop gap cm]")
        print("        " + "".join(f"{g*100:7.0f}" for g in GAP))
        for crr in CRR:
            print(f"  {crr:.3f}" + "".join(f"{np.mean([r['down'] for r in sel if r['crr'] == crr and r['gap'] == g]):7.1f}" for g in GAP))
    print("robot touched a pin in", sum(r["foul"] for r in res), "/", len(res), "runs")
