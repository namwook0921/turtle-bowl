"""Side-by-side comparison of pin setups: for each (pins, rack spacing, stop distance)
the robot pushes the ball straight at the head pin and stops, as the full pipeline does
at the end of a throw. No camera or planner here: this isolates the physics.

For each setting it writes
  - one video (spectator view + robot-camera inset), centred aim, mid carpet: <key>.mp4 / <key>.jpg
  - pins down for 9 variations: aim offset {-1.5, 0, +1.5} cm x carpet Crr {0.035, 0.05, 0.065}
and a gallery.json with everything.

"stop" is where the robot actually comes to rest: the gap between the front of the ball
(as it sits in the U) and the head pin. The stop command is issued early by the measured
coast distance, as game.py does with stop_latency/stop_bias.

usage: MUJOCO_GL=osmesa python tools/throw_gallery.py OUT_DIR [--pins marker,toy15] [--spacing 5,6.5,8,10]
                                                       [--stop 0.5,1.5,2.5,4] [--jobs 8] [--no-video]"""
import argparse
import itertools
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from turtlebowl.sim.world import WorldSpec, Layout, BALLS, PINS, MOUNTS, u_geometry  # noqa: E402
from turtlebowl.sim.robot import SimRobot  # noqa: E402

HEAD = (1.0, 0.0)
V_PUSH = 0.22
FPS = 20
T_AFTER = 3.5            # seconds filmed after the stop command
COAST = {}               # robot travel after the stop command, measured once per process


def make_world(pins, spacing, dy, crr):
    pin = replace(PINS[pins], spacing=spacing)
    ws0 = WorldSpec(ball=BALLS["billiard"], pins=pin, crr=crr, mount=MOUNTS["side_u"])
    u = u_geometry(ws0)
    stop_rest = HEAD[0] - pin.width / 2 - ws0.ball.radius - u["ball_x"]      # robot x with the ball touching the pin
    rx = stop_rest - 0.32
    ry = HEAD[1] - u["y"] + dy
    lay = Layout(robot_xy=(rx, ry), robot_yaw=0.0, ball_xy=(rx + u["ball_x"] + 0.01, ry + u["y"]),
                 head_xy=HEAD, rack_yaw=0.0)
    return replace(ws0, layout=lay), stop_rest


def coast_distance():
    """How far the robot rolls after a stop command from full speed (with the ball in the U)."""
    if "d" not in COAST:
        ws, _ = make_world("toy15", 0.30, 0.0, 0.05)      # pins far away: nothing in the way
        s = SimRobot(ws, seed=0, render=False)
        x_cmd = None
        while s.d.time < 6.0:
            x = s.true_pose()[0]
            if x_cmd is None and s.d.time > 1.5:
                x_cmd = x
            s.set_cmd(0.0 if x_cmd is not None else V_PUSH, 0.0, s.d.time)
            s.step(10)
        COAST["d"] = s.true_pose()[0] - x_cmd
        s.close()
    return COAST["d"]


def throw(pins, spacing, stop, dy, crr, video=None):
    import mujoco
    ws, stop_rest = make_world(pins, spacing, dy, crr)
    s = SimRobot(ws, seed=0, render=video is not None)
    x_cmd = stop_rest - stop - coast_distance()
    t_cmd, v_rel, frames = None, None, []
    if video:
        spec = mujoco.Renderer(s.m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (HEAD[0] + 0.0, 0.0, 0.02)
        cam.distance, cam.azimuth, cam.elevation = 0.62, 75.0, -34.0
    next_frame = 0.0
    while True:
        t = s.d.time
        x = s.true_pose()[0]
        if t_cmd is None and x >= x_cmd:
            t_cmd, v_rel = t, s.ball_speed()
        if t_cmd is not None and t > t_cmd + T_AFTER:
            break
        if t > 8.0:
            break
        s.set_cmd(0.0 if t_cmd is not None else V_PUSH, 0.0, t)
        s.step(10)
        if video and s.d.time >= next_frame:
            next_frame += 1.0 / FPS
            if s.d.time > (t_cmd if t_cmd is not None else 99) - 1.4 or x > x_cmd - 0.31:
                spec.update_scene(s.d, camera=cam)
                im = spec.render().copy()
                rc = s.render_camera()
                import cv2
                inset = cv2.resize(rc, (224, 168), interpolation=cv2.INTER_AREA)
                im[480 - 168 - 10:480 - 10, 10:10 + 224] = inset
                cv2.rectangle(im, (9, 480 - 168 - 11), (10 + 224, 480 - 10), (255, 255, 255), 1)
                frames.append(im)
    # where the robot came to rest, as a gap from the ball's spot in the U to the head pin
    u = u_geometry(ws)
    ball_front = s.true_pose()[0] + u["ball_x"] + ws.ball.radius
    stop_true = HEAD[0] - ws.pins.width / 2 - ball_front
    down = s.pins_down()
    out = dict(pins=pins, spacing=spacing, stop=stop, dy=dy, crr=crr, down=len(down), which=sorted(int(i) for i in down),
               stop_true=float(stop_true), v_release=float(v_rel or 0), touch=bool(s.fouls > 0))
    if video:
        spec.close()
        write_video(frames, video)
    s.close()
    return out


def write_video(frames, path):
    import cv2
    h, w = frames[0].shape[:2]
    cv2.imwrite(path[:-4] + ".jpg", cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 78])
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "30",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def key(pins, spacing, stop):
    return f"{pins}_sp{round(spacing * 1000)}_st{round(stop * 1000)}"


def job(a):
    kind, pins, spacing, stop, dy, crr, out = a
    if kind == "video":
        return throw(pins, spacing, stop, dy, crr, video=os.path.join(out, key(pins, spacing, stop) + ".mp4"))
    return throw(pins, spacing, stop, dy, crr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--pins", default="marker,toy15,toy15_slim")
    ap.add_argument("--spacing", default="5,6.5,8,10", help="cm")
    ap.add_argument("--stop", default="0.5,1.5,2.5,4", help="cm")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pins = a.pins.split(",")
    sps = [float(x) / 100 for x in a.spacing.split(",")]
    stops = [float(x) / 100 for x in a.stop.split(",")]
    jobs = []
    for p, sp, st in itertools.product(pins, sps, stops):
        if not a.no_video:
            jobs.append(("video", p, sp, st, 0.0, 0.05, a.out))
        for dy, crr in itertools.product((-0.015, 0.0, 0.015), (0.035, 0.05, 0.065)):
            jobs.append(("stat", p, sp, st, dy, crr, a.out))
    jobs.sort(key=lambda j: j[0] != "video")       # videos first: the slow ones
    with Pool(a.jobs) as pool:
        res = pool.map(job, jobs, chunksize=1)
    print(f"coast after stop command: {coast_distance() * 100:.1f} cm")
    gal = {}
    for j, r in zip(jobs, res):
        g = gal.setdefault(key(r["pins"], r["spacing"], r["stop"]), dict(pins=r["pins"], spacing=r["spacing"], stop=r["stop"],
                                                                       runs=[], video=None))
        if j[0] == "video":
            g["video"] = r
        else:
            g["runs"].append(r)
    for g in gal.values():
        g["mean"] = float(np.mean([r["down"] for r in g["runs"]]))
        g["stop_true"] = float(np.median([r["stop_true"] for r in g["runs"]]))
        g["touch"] = int(sum(r["touch"] for r in g["runs"]))
        print(f"{g['pins']:11s} spacing {g['spacing']*100:4.1f} cm  stop {g['stop']*100:3.1f} cm (true {g['stop_true']*100:4.1f})"
              f"  mean {g['mean']:.1f}  runs {[r['down'] for r in g['runs']]}  video {g['video'] and g['video']['down']}"
              f"  touch {g['touch']}")
    json.dump(dict(coast=coast_distance(), pins={p: dict(height=PINS[p].height, width=PINS[p].width, mass=PINS[p].mass,
                                                         note=PINS[p].note) for p in pins},
                   settings=list(gal.values())), open(os.path.join(a.out, "gallery.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
