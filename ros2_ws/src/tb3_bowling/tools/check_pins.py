"""Run the pin + ball detector on a saved frame with config/real.yaml, without ROS.

  python3 tools/save_frame.py /kiwi/image_raw frame.png        # on the class PC, robot up
  python3 tools/check_pins.py frame.png [config/real.yaml] [name=value ...]

Uses frame.json (written by save_frame.py) for the intrinsics if it exists. name=value
overrides any detector parameter for this run, e.g. pin_v_min=150 pin_color=hsv.
Writes frame_pins.png (detections, pin mask in magenta, rejected candidates as grey x
with the reason printed below) and frame_mask.png (the raw pin mask).
"""
import ast, json, os, sys
import cv2
import yaml
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tb3_bowling.core.perception import Detector, PerceptionParams

here = os.path.dirname(os.path.abspath(__file__))
img_path = sys.argv[1]
args = sys.argv[2:]
cfg = os.path.join(here, "..", "config", "real.yaml")
if args and args[0].endswith((".yaml", ".yml")):
    cfg, args = args[0], args[1:]
params = yaml.safe_load(open(cfg))["bowling_perception"]["ros__parameters"]
for a in args:
    k, v = a.split("=", 1)
    try:
        params[k] = ast.literal_eval(v)
    except (ValueError, SyntaxError):
        params[k] = v
p = PerceptionParams()
for k, v in params.items():
    if hasattr(p, k):
        setattr(p, k, tuple(v) if isinstance(v, list) else v)
js = img_path.rsplit(".", 1)[0] + ".json"
if os.path.exists(js):
    i = json.load(open(js))
    p.fx, p.fy, p.cx, p.cy = i["fx"], i["fy"], i["cx"], i["cy"]
    if i.get("dist"):
        p.dist = tuple(i["dist"][:5])
    print(f"intrinsics from {js}: fx={p.fx:.1f} cx={p.cx:.1f} cy={p.cy:.1f}")
else:
    print(f"no {js}: using fx={p.fx} cx={p.cx} cy={p.cy} from the config")
bgr = cv2.imread(img_path)
if bgr is None:
    sys.exit(f"can't read {img_path}")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
det = Detector(p)
d = det.detect(rgb)
print(f"mode {p.pin_color}, pin height {p.pin_height} m, camera pitch {p.cam_pitch_deg} deg, z {p.cam_z} m")
print("ball:", d.ball and tuple(round(v, 3) for v in d.ball))
print(f"pins: {len(d.pins)} (x forward, y left, m from the wheel axle; nearest first)")
for k, ((x, y), (u, v)) in enumerate(zip(d.pins, d.pins_px)):
    print(f"  {'HEAD' if k == 0 else '    '} x={x:.3f} y={y:+.3f}   pixel u={u:.0f} v={v:.0f}")
print(f"pitch correction from the pins this frame: {d.pitch_fix_deg:+.2f} deg"
      + (f"  -> cam_pitch_deg {p.cam_pitch_deg + d.pitch_fix_deg:.1f} would remove it" if abs(d.pitch_fix_deg) > 0.3 else ""))
if d.pins_rejected:
    from collections import Counter
    why = Counter(r[2].split()[0] for r in d.pins_rejected)
    print("rejected candidates:", dict(why))
    print("  short = mask covers too little of a pin's height (pin_v_min too high? shaded pin?)")
    print("  tall/wide = bigger than a pin (wall, box, floor glare); far = beyond pin_max_range")
base = img_path.rsplit(".", 1)[0]
dbg = det.debug_image(rgb, d)
for (u, v, why) in d.pins_rejected[:40]:
    cv2.putText(dbg, why, (int(u) - 12, int(v) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (160, 160, 160), 1)
cv2.imwrite(base + "_pins.png", dbg)
cv2.imwrite(base + "_mask.png", d.pin_mask)
print(f"wrote {base}_pins.png and {base}_mask.png")
