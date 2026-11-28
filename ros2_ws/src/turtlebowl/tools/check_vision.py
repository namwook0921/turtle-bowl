"""Perception vs ground truth on rendered sim frames from random poses.
usage: python tools/check_vision.py [mount] [n] [pitch_err_deg] [out_dir]"""
import sys, os, math
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from turtlebowl.sim.world import WorldSpec, Layout, MOUNTS, BALLS, PINS, sample_layout, rack_positions
from turtlebowl.sim.robot import SimRobot
from turtlebowl.vision import Vision, VisionParams

mount = sys.argv[1] if len(sys.argv) > 1 else "side_u"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
perr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
zerr = float(os.environ.get('ZERR', '0'))
pin_name = os.environ.get('PINS', 'toy15')
from turtlebowl.sim.presets import band_width
out = sys.argv[4] if len(sys.argv) > 4 else None
rng = np.random.default_rng(3)
eb, ep, nb, npn, fb, fp_, tb, tp = [], [], 0, 0, 0, 0, 0, 0
for k in range(N):
    lay = sample_layout(rng)
    # point the robot roughly at the ball or the rack (or anywhere)
    tgt = [lay.ball_xy, lay.head_xy, None][k % 3]
    yaw = math.atan2(tgt[1] - lay.robot_xy[1], tgt[0] - lay.robot_xy[0]) + rng.uniform(-0.35, 0.35) if tgt else rng.uniform(-math.pi, math.pi)
    lay.robot_yaw = yaw
    ws = WorldSpec(mount=MOUNTS[mount], pins=PINS[pin_name], layout=lay, carpet_seed=k % 6, light_gain=rng.uniform(0.75, 1.3))
    s = SimRobot(ws, seed=k)
    for _ in range(5): s.step(10)
    img = cv2.cvtColor(s.render_camera(), cv2.COLOR_RGB2BGR)
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)   # as over ROS
    m = ws.mount
    v = Vision(VisionParams(cam_x=m.cam_x, cam_y=m.cam_y, cam_z=m.cam_z + zerr, cam_pitch_up_deg=m.cam_pitch_up_deg + perr,
                            cam_roll_deg=m.cam_roll_deg, ball_radius=ws.ball.radius, pin_height=ws.pins.height, pin_width=ws.pins.width,
                            band_z=ws.pins.band_z, band_width=band_width(ws.pins)))
    cs = ws.camera
    v.set_camera(cs.K(), cs.dist, cs.width, cs.height)
    res = v.process(img)
    x, y, th = s.true_pose()
    c, sn = math.cos(th), math.sin(th)
    to_base = lambda p: ((p[0] - x) * c + (p[1] - y) * sn, -(p[0] - x) * sn + (p[1] - y) * c)
    bb = to_base(s.ball_pos())
    pins_b = [to_base(p) for p in rack_positions(lay.head_xy, lay.rack_yaw, ws.pins.spacing)]
    # visibility truth: ball in FOV (bearing within hfov) and range < 3 m
    hf = math.atan(cs.width / 2 / cs.fx)
    b_vis = bb[0] > 0.1 and abs(math.atan2(bb[1] - m.cam_y, bb[0] - m.cam_x)) < hf * 0.95
    p_vis = any(pb[0] > 0.2 and abs(math.atan2(pb[1] - m.cam_y, pb[0] - m.cam_x)) < hf * 0.9 for pb in pins_b)
    tb += b_vis; tp += p_vis
    if res["ball"] is not None:
        e = math.hypot(res["ball"].x - bb[0], res["ball"].y - bb[1])
        if e < 0.3: nb += 1; eb.append((e, math.hypot(*bb)))
        else: fb += 1
    if res["head"] is not None:
        hd = res["head"]
        e = min(math.hypot(hd.x - pb[0], hd.y - pb[1]) for pb in pins_b)
        if e < 0.3: npn += 1; ep.append((e, hd.range))
        else:
            fp_ += 1
            if out:
                os.makedirs(out, exist_ok=True); cv2.imwrite(f"{out}/wrong{k:02d}.png", Vision.draw(res))
                print("wrong head", k, hd.as_dict(), "nearest true", min(pins_b, key=lambda pb: math.hypot(hd.x - pb[0], hd.y - pb[1])))
    if out and k < 12:
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(f"{out}/v{k:02d}.png", Vision.draw(res))
    s.close()
eb, ep = np.array(eb), np.array(ep)
print(f"[{mount}, pitch err {perr:+.1f} deg] ball: found {nb} (truth in view {tb}/{N}), wrong {fb}; err median {np.median(eb[:,0])*100:.1f} cm, 90% {np.percentile(eb[:,0],90)*100:.1f} cm, at mean range {eb[:,1].mean():.2f} m")
if len(ep):
    print(f"   head pin: found {npn} (rack in view {tp}/{N}), wrong {fp_}; err median {np.median(ep[:,0])*100:.1f} cm, 90% {np.percentile(ep[:,0],90)*100:.1f} cm, at mean range {ep[:,1].mean():.2f} m")
