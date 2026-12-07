"""Run the real perception code on saved webcam frames, offline: what would the robot see?

  python tools/check_frames.py FRAMES_DIR [--params config/robot_bat.yaml] [--out annotated]

FRAMES_DIR holds frame_*.jpg and camera_info.json, as written by
`ros2 run turtlebowl grab_frame --ros-args -p out_dir:=FRAMES_DIR -p n:=5`. For each frame it
prints the ball and the pins it found (range, bearing, position in base_footprint) and writes
an annotated copy to --out. Use it to tune `ball_hsv` / `band_hsv` / `ball_r_bias_px` without the
robot: change the yaml, rerun, look at the pictures.
"""
import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from turtlebowl.vision import Vision, VisionParams  # noqa: E402


def vision_params(path: str) -> VisionParams:
    """VisionParams from the bowl_perception section of a ROS parameter file (flat HSV lists as in perception_node)."""
    with open(path) as f:
        d = yaml.safe_load(f)["bowl_perception"]["ros__parameters"]
    fields = VisionParams.__dataclass_fields__
    kw = {k: v for k, v in d.items() if k in fields and k not in ("ball_hsv", "band_hsv")}
    for k in ("ball_hsv", "band_hsv"):
        if k in d:
            kw[k] = [list(d[k][i:i + 6]) for i in range(0, len(d[k]), 6)]
    return VisionParams(**kw)


def load_vision(frames_dir: str, params: str) -> Vision:
    v = Vision(vision_params(params))
    with open(os.path.join(frames_dir, "camera_info.json")) as f:
        ci = json.load(f)
    v.set_camera(np.array(ci["K"]).reshape(3, 3), np.array(ci["D"]), ci["width"], ci["height"])
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir")
    ap.add_argument("--params", default=os.path.join(os.path.dirname(__file__), "..", "config", "robot_bat.yaml"))
    ap.add_argument("--out", default="annotated")
    a = ap.parse_args()
    vis = load_vision(a.frames_dir, a.params)
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.frames_dir, "*.jpg")))
    if not files:
        sys.exit(f"no .jpg frames in {a.frames_dir}")
    for fn in files:
        res = vis.process(cv2.imread(fn))
        b = res["ball"]
        print(f"\n{os.path.basename(fn)}")
        print("  ball:", "none" if b is None else f"{b.range:.2f} m, bearing {math.degrees(b.bearing):+.1f} deg, "
              f"x={b.x:.3f} y={b.y:.3f}, radius {b.size_px:.1f} px" + (" (truncated)" if b.extra.get("truncated") else ""))
        print(f"  pins: {len(res['pins'])}")
        for p in res["pins"]:
            print(f"    {p.range:.2f} m, bearing {math.degrees(p.bearing):+.1f} deg, x={p.x:.3f} y={p.y:.3f} ({p.extra.get('how')})")
        img = Vision.draw(res)
        # the colour masks next to the picture, so a threshold that is too tight or too loose is obvious
        m = np.hstack([cv2.cvtColor(res["ball_mask"], cv2.COLOR_GRAY2BGR), cv2.cvtColor(res["pin_mask"], cv2.COLOR_GRAY2BGR)])
        m = cv2.resize(m, (img.shape[1], int(m.shape[0] * img.shape[1] / m.shape[1])))
        cv2.imwrite(os.path.join(a.out, os.path.basename(fn)), np.vstack([img, m]))
    print(f"\nannotated frames (picture on top, ball mask | pin mask below) in {a.out}/")


if __name__ == "__main__":
    main()
