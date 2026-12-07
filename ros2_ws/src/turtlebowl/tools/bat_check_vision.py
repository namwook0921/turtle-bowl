"""Perception against ground truth for the bat setup: rendered webcam frames (JPEG, lens
distortion, noise) from random poses, with a deliberately mis-measured camera mount.

usage: python tools/bat_check_vision.py [n] [pitch_err_deg] [z_err_m] [out_dir]
env:   SPACING (rack spacing in m, default the pin preset's), BALL (hockey65|blue71|...), PINS (print95|print685|print685_red|...),
       VP='{"pin_solid": true}' extra VisionParams overrides (JSON), e.g. the ones the real robot's yaml sets.
The blue ball gets its hsv range as in sim/presets.py; print685_red is evaluated with pin_solid on.
"""
import json
import math
from dataclasses import replace
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from turtlebowl.sim.bat_setup import bat_world, bat_node_params  # noqa: E402
from turtlebowl.sim.robot import SimRobot  # noqa: E402
from turtlebowl.sim.world import rack_positions  # noqa: E402
from turtlebowl.vision import Vision, VisionParams  # noqa: E402
from turtlebowl.rack import fit_rack  # noqa: E402


GHOST = 0.05     # a detection further than this from every pin is a false positive (the pin spacing is 5-8 cm)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    perr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    zerr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    out = sys.argv[4] if len(sys.argv) > 4 else None
    ball_name = os.environ.get("BALL", "hockey65")
    pins_name = os.environ.get("PINS", "print95")
    extra = json.loads(os.environ.get("VP", "{}"))
    bands = [(0.0, 0.8), (0.8, 1.0), (1.0, 1.2), (1.2, 1.4), (1.4, 1.6), (1.6, 9.0)]
    band_n = np.zeros(len(bands), int)
    band_hit = np.zeros(len(bands), int)
    band_err = [[] for _ in bands]
    rng = np.random.default_rng(11)
    ball_e, pin_e, head_e, rack_e, px_bias = [], [], [], [], []
    n_head = n_head_hit = n_clear = n_clear_hit = n_precise = 0
    n_ball_vis = n_ball = n_pins_seen = n_pins_vis = n_false = n_rack = 0
    for k in range(n):
        ws = bat_world(ball_name, pins_name, seed=k, spacing=float(os.environ.get("SPACING", -1)))
        lay = ws.layout
        if os.environ.get("FX"):          # try another focal length (px at 640x480; the sim's calibrated webcam has 663)
            ws.camera = replace(ws.camera, fx=float(os.environ["FX"]), fy=float(os.environ["FX"]))
        # look at the scene from where the robot observes it: 0.6-1.3 m back, roughly facing it
        mid = (np.array(lay.ball_xy) + np.array(lay.head_xy)) / 2
        ang = math.atan2(lay.ball_xy[1] - lay.head_xy[1], lay.ball_xy[0] - lay.head_xy[0]) + rng.uniform(-0.7, 0.7)
        dist = rng.uniform(0.6, 1.3)
        pos = mid + dist * np.array([math.cos(ang), math.sin(ang)])
        lay.robot_xy = (float(pos[0]), float(pos[1]))
        lay.robot_yaw = math.atan2(mid[1] - pos[1], mid[0] - pos[0]) + rng.uniform(-0.2, 0.2)
        sim = SimRobot(ws, seed=k)
        sim.step(60)
        img = cv2.cvtColor(sim.render_camera(), cv2.COLOR_RGB2BGR)
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)
        perc, _ = bat_node_params(ws, dict(cam_pitch_up_deg=perr, cam_z=zerr))
        if ball_name in ("blue71", "toy70"):
            perc["ball_hsv"] = [[100, 120, 50, 130, 255, 255]]
        if pins_name.endswith("_red"):
            perc["pin_solid"] = True
        perc.update(extra)
        vis = Vision(VisionParams(**perc))
        cs = ws.camera
        vis.set_camera(cs.K(), cs.dist, cs.width, cs.height)
        res = vis.process(img)
        x, y, th = sim.true_pose()
        c, s = math.cos(th), math.sin(th)
        to_base = lambda p: ((p[0] - x) * c + (p[1] - y) * s, -(p[0] - x) * s + (p[1] - y) * c)
        bb = to_base(sim.ball_pos())
        pins_b = [to_base(p) for p in rack_positions(lay.head_xy, lay.rack_yaw, ws.pins.spacing)]
        hf = math.atan(cs.width / 2 / cs.fx) * 0.92
        vis_ok = lambda q: q[0] > 0.2 and abs(math.atan2(q[1], q[0] - ws.mount.cam_x)) < hf
        if vis_ok(bb):
            n_ball_vis += 1
            if res["ball"] is not None:
                n_ball += 1
                rb, rt = math.hypot(res["ball"].x, res["ball"].y), math.hypot(*bb)
                ball_e.append((rb - rt, math.degrees(math.atan2(res["ball"].y, res["ball"].x) - math.atan2(bb[1], bb[0])), rt))
                # how many px too large the mask reads the ball (on top of any correction already applied)
                D = math.sqrt((bb[0] - ws.mount.cam_x) ** 2 + bb[1] ** 2 + (ws.ball.radius - ws.mount.cam_z) ** 2)
                a = math.asin(ws.ball.radius / D)
                ct = 1.0 / math.sqrt(1 + ((res["ball"].u - cs.cx) / cs.fx) ** 2 + ((res["ball"].v - cs.cy) / cs.fy) ** 2)
                den = ct * ct - math.sin(a) ** 2
                r_ideal = cs.fx * 0.5 * (math.sin(a) * math.cos(a) / den + math.sin(a) / math.sqrt(den))
                px_bias.append(res["ball"].size_px - r_ideal)
        n_pins_vis += sum(vis_ok(q) for q in pins_b)
        matched = set()
        for d in res["pins"]:
            e, q = min((math.hypot(d.x - q[0], d.y - q[1]), q) for q in pins_b)
            if e < GHOST:
                n_pins_seen += 1
                matched.add(q)
                n_precise += e < 0.025
                pin_e.append((math.hypot(d.x, d.y) - math.hypot(*q), math.degrees(math.atan2(d.y, d.x) - math.atan2(q[1], q[0]))))
            else:
                n_false += 1       # a ghost: no pin within GHOST of it
        # a pin whose top is hidden behind a nearer pin cannot be seen: leave it out of "clear" recall
        def clear(q):
            dq = math.hypot(q[0] - ws.mount.cam_x, q[1])
            for o in pins_b:
                do = math.hypot(o[0] - ws.mount.cam_x, o[1])
                if do < dq - 0.01:
                    dang = abs(math.atan2(q[1], q[0] - ws.mount.cam_x) - math.atan2(o[1], o[0] - ws.mount.cam_x))
                    if dang < (ws.pins.width / 2 + 0.5 * ws.pins.band_d) / do:
                        return False
            return True
        head_q = min(pins_b, key=lambda q: math.hypot(*q))
        if vis_ok(head_q):
            n_head += 1
            n_head_hit += head_q in matched
        for q in pins_b:
            if vis_ok(q) and clear(q):
                n_clear += 1
                n_clear_hit += q in matched
                rq = math.hypot(q[0] - ws.mount.cam_x, q[1])
                bi = next(i for i, (a, b) in enumerate(bands) if a <= rq < b)
                band_n[bi] += 1
                band_hit[bi] += q in matched
        fit = fit_rack([(d.x, d.y) for d in res["pins"]], ws.pins.spacing, toward=(0.0, 0.0))
        if fit is not None:
            n_rack += 1
            # the triangle has three equivalent corners: compare as sets, not by label
            e = np.array([min(math.dist(q, t) for t in pins_b) for q in fit.spots])
            rack_e.append((float(e.mean()), float(e.max()), fit.n_inliers))
            head_e.append(float(min(math.dist(pins_b[0], q) for q in fit.spots)))
        if out and k < 16:
            os.makedirs(out, exist_ok=True)
            cv2.imwrite(f"{out}/v{k:02d}.png", Vision.draw(res))
        sim.close()
    be, pe, re_ = np.array(ball_e), np.array(pin_e).reshape(-1, 2), np.array(rack_e)
    if not len(be):
        be = np.zeros((1, 3))
        px_bias = [0.0]
    if not len(pe):
        print(f"  pins: none detected ({n_false} false) of {n_pins_vis} in view; pins={pins_name}")
        return
    print(f"mount error: pitch {perr:+.1f} deg, height {zerr*100:+.1f} cm   ({n} views, {ball_name})")
    print(f"  ball: seen {n_ball}/{n_ball_vis} in view; range error median {np.median(np.abs(be[:,0]))*100:.1f} cm "
          f"(90% {np.percentile(np.abs(be[:,0]),90)*100:.1f}), bias {np.mean(be[:,0])*100:+.1f} cm; bearing error "
          f"median {np.median(np.abs(be[:,1])):.2f} deg (90% {np.percentile(np.abs(be[:,1]),90):.2f}); "
          f"mask reads the ball {np.median(px_bias):.2f} px too large (ball_r_bias_px is {perc['ball_r_bias_px']})")
    print(f"  pins: {n_pins_seen} detections of {n_pins_vis} pins in view ({n_pins_seen/max(n_pins_vis,1):.0%}; {n_precise} within 2.5 cm), "
          f"{n_false} false (further than {GHOST*100:.0f} cm from any pin); range error median {np.median(np.abs(pe[:,0]))*100:.1f} cm (90% {np.percentile(np.abs(pe[:,0]),90)*100:.1f}), "
          f"bias {np.mean(pe[:,0])*100:+.1f} cm; bearing median {np.median(np.abs(pe[:,1])):.2f} deg")
    print(f"  pins not hidden behind another: {n_clear_hit}/{n_clear} ({n_clear_hit/max(n_clear,1):.0%}) detected")
    print("  ... by true range: " + ", ".join(
        f"{a:.1f}-{b:.1f} m {band_hit[i]}/{band_n[i]} ({band_hit[i]/max(band_n[i],1):.0%})" for i, (a, b) in enumerate(bands) if band_n[i]))
    print(f"  head (nearest) pin recall {n_head_hit}/{n_head}; pin position error (axis, m): "
          f"median {np.median(np.abs(pe[:,0]))*100:.1f} cm range, {np.median(np.abs(pe[:,1])):.2f} deg bearing; pins={pins_name}")
    if len(re_):
        print(f"  rack fit: {n_rack}/{n} views; spot error mean {np.median(re_[:,0])*100:.1f} cm median over views "
              f"(90% {np.percentile(re_[:,0],90)*100:.1f}), worst spot 90% {np.percentile(re_[:,1],90)*100:.1f} cm; "
              f"head-pin spot error median {np.median(head_e)*100:.1f} cm; inliers median {np.median(re_[:,2]):.0f}")


if __name__ == "__main__":
    main()
