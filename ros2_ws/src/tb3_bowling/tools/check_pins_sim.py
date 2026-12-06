"""Pin detector vs MuJoCo ground truth from random robot poses (no ROS).

  python3 tools/check_pins_sim.py [basic|realistic] [N] [name=value ...]
env: PITCH_ERR=2   mis-measure cam_pitch_deg by this much (deg) to test the pitch fit
     TAPE=top      give the sim pins a 3 cm red tape band round the top (realistic room),
                   to test pin_color=hsv: e.g.
  TAPE=top python3 tools/check_pins_sim.py realistic 30 pin_color=hsv "pin_hsv_lo=(170,120,40)" \\
      "pin_hsv_hi=(8,255,255)" pin_mark_top=0.185 pin_s_max=40 pin_v_min=90
Prints how often the nearest detection is within 5 cm of the true nearest pin, the
per-detection error, and false pins (> 6 cm from any pin). Debug images in /tmp/check_pins.
"""
import ast, math, os, re, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tb3_bowling.sim.scene as scene
from tb3_bowling.sim.robot_sim import SimRobot
from tb3_bowling.core.perception import Detector, PerceptionParams

if os.environ.get("TAPE") == "top":         # band moved to the top of the neck, made 3 cm tall
    _orig = scene._pin_xml
    def _taped(*a, **k):
        return re.sub(r'(<geom type="cylinder" size=")([0-9.]+) ([0-9.]+)(" pos="0 0 )([0-9.]+)',
                      lambda m: f"{m.group(1)}0.0190 0.0150{m.group(4)}0.1700", _orig(*a, **k))
    scene._pin_xml = _taped

visual = sys.argv[1] if len(sys.argv) > 1 else "basic"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
over = {}
for a in sys.argv[3:]:
    k, v = a.split("=", 1)
    try:
        over[k] = ast.literal_eval(v)
    except (ValueError, SyntaxError):
        over[k] = v
os.makedirs("/tmp/check_pins", exist_ok=True)
rng = np.random.default_rng(1)
errs, head_ok, seen, false_, total = [], 0, 0, 0, 0
for k in range(N):
    rx, ry = rng.uniform(-0.9, -0.3), rng.uniform(-0.3, 0.3)
    bx, by = 0.0, rng.uniform(-0.1, 0.1)
    yaw = math.atan2(-ry, 1.0 - rx) + rng.uniform(-0.4, 0.4)
    sp = scene.SceneParams(lane_distance=1.0, visual=visual, visual_seed=k)
    sim = SimRobot(scene.RobotParams(camera_mode="cover"), sp, robot_xy=(rx, ry), robot_yaw=yaw, ball_xy=(bx, by))
    ci, ex = sim.camera_info(), sim.camera_extrinsics()
    p = PerceptionParams(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"], cam_x=ex["x"], cam_y=ex["y"],
                         cam_z=ex["z"], cam_pitch_deg=ex["pitch_deg"] + float(os.environ.get("PITCH_ERR", 0)))
    for kk, v in over.items():
        setattr(p, kk, v)
    det = Detector(p)
    img = sim.camera_rgb()
    d = det.detect(img)
    x, y, th = sim.true_pose()
    c, s = math.cos(th), math.sin(th)
    world = [(x + c * q[0] - s * q[1], y + s * q[0] + c * q[1]) for q in sorted(d.pins, key=lambda q: math.hypot(*q))]
    pins = scene.pin_positions(sp)
    for w in world:
        e = min(math.hypot(w[0] - a, w[1] - b) for a, b in pins)
        errs.append(e)
        false_ += e > 0.06
    total += len(world)
    if world:
        seen += 1
        tp = min(pins, key=lambda q: math.hypot(q[0] - x, q[1] - y))
        head_ok += math.hypot(world[0][0] - tp[0], world[0][1] - tp[1]) < 0.05
    if k < 10:
        cv2.imwrite(f"/tmp/check_pins/{visual}{k}.png", det.debug_image(img, d))
    sim.close()
e = np.array(errs) if errs else np.array([np.nan])
print(f"{visual}, pitch error {os.environ.get('PITCH_ERR', '0')} deg: pins seen in {seen}/{N} views, "
      f"head pin within 5 cm in {head_ok}/{N}; per-pin error median {np.nanmedian(e) * 100:.1f} cm, "
      f"90% {np.nanpercentile(e, 90) * 100:.1f} cm; false pins {false_}/{total}")
