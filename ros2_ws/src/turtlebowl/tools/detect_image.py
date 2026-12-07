"""Run ball + red-pin detection on saved images and draw the local map. No ROS needed.

  python3 tools/detect_image.py frame.png [more.png ...] --calib ../../../lab_ref/calibration/calibration.json \
      --cam-z 0.045 --pin-height 0.10 --pin-width 0.055 --ball-radius 0.035 --out /tmp/detect

Writes <out>/<name>_map.png (annotated frame | top-down map) and <name>_masks.png (red | blue
masks), and prints the ball, every pin and the target in base_footprint (x fwd, y left, m).
If an image is smaller than the calibration (a screenshot/thumbnail), K is scaled to it;
positions are then only approximate.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from turtlebowl.local_map import draw_local_map, side_by_side   # noqa: E402
from turtlebowl.vision import Vision, VisionParams              # noqa: E402


def hsv_list(s):
    v = [int(x) for x in s.split(",")]
    assert len(v) % 6 == 0, "HSV ranges come in groups of 6: h,s,v,h,s,v"
    return [v[i:i + 6] for i in range(0, len(v), 6)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--calib", default=os.path.join(os.path.dirname(__file__), "../../../../lab_ref/calibration/calibration.json"))
    ap.add_argument("--no-dist", action="store_true", help="ignore the calibration's distortion")
    ap.add_argument("--cam-x", type=float, default=0.044)
    ap.add_argument("--cam-y", type=float, default=0.0)
    ap.add_argument("--cam-z", type=float, default=0.045)
    ap.add_argument("--pitch-up", type=float, default=8.12)
    ap.add_argument("--pin-height", type=float, default=0.0646)
    ap.add_argument("--pin-width", type=float, default=0.0204)
    ap.add_argument("--knob-height", type=float, default=0.0082, help="0 for plain cups without a knob")
    ap.add_argument("--knob-width", type=float, default=0.0095)
    ap.add_argument("--foot-width", type=float, default=0.0136)
    ap.add_argument("--ball-radius", type=float, default=0.03556)
    ap.add_argument("--ball-hsv", type=hsv_list, default=[[98, 90, 40, 124, 255, 255], [95, 25, 130, 125, 255, 255]])
    ap.add_argument("--pin-hsv", type=hsv_list, default=[[0, 100, 50, 7, 255, 255], [172, 100, 50, 180, 255, 255]])
    ap.add_argument("--out", default="detect_out")
    a = ap.parse_args()

    with open(a.calib) as f:
        c = json.load(f)
    K0 = np.array(c["K"], float)
    D0 = np.zeros(5) if a.no_dist else np.array(c["dist"], float).ravel()
    w0, h0 = c["image_size"]
    os.makedirs(a.out, exist_ok=True)
    p = VisionParams(cam_x=a.cam_x, cam_y=a.cam_y, cam_z=a.cam_z, cam_pitch_up_deg=a.pitch_up,
                     ball_radius=a.ball_radius, ball_hsv=a.ball_hsv, pin_height=a.pin_height,
                     pin_width=a.pin_width, pin_mode="solid", pin_hsv=a.pin_hsv, knob_height=a.knob_height,
                     knob_width=a.knob_width, foot_width=a.foot_width)
    for path in a.images:
        img = cv2.imread(path)
        if img is None:
            print(f"{path}: cannot read")
            continue
        h, w = img.shape[:2]
        K, D = K0.copy(), D0
        if (w, h) != (w0, h0):
            s = w / w0
            if abs(h / h0 - s) > 0.02:
                print(f"{path}: {w}x{h} has a different aspect than the {w0}x{h0} calibration (cropped?); "
                      f"scaling K by {s:.3f} anyway, positions are approximate")
            K[:2] *= s
            D = np.zeros(5)              # distortion does not survive an unknown crop/resize
        v = Vision(p)
        v.set_camera(K, D, w, h)
        res = v.process(img)
        name = os.path.splitext(os.path.basename(path))[0]
        b = res["ball"]
        print(f"== {path} ({w}x{h})")
        print(f"ball: {'none' if b is None else f'x={b.x:.3f} y={b.y:+.3f} range={b.range:.3f} r_px={b.size_px:.1f}'}")
        for i, q in enumerate(res["pins"]):
            tag = "  <- target" if q is res["target"] else ""
            print(f"pin {i}: x={q.x:.3f} y={q.y:+.3f} range={q.range:.3f} bearing={math.degrees(q.bearing):+.1f} deg "
                  f"height_px={q.size_px:.1f} width_px={q.extra['width_px']:.1f}{tag}")
        m = draw_local_map(b, res["pins"], res["target"], K=K, image_width=w, cam=(a.cam_x, a.cam_y),
                           ball_radius=a.ball_radius, pin_radius=a.pin_width / 2)
        frame = Vision.draw(res)
        if h < 300:                       # small screenshots: enlarge so the overlay is readable
            f = 480 / h
            frame = cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(a.out, f"{name}_map.png"), side_by_side(frame, m))
        masks = np.hstack([res["pin_mask"], res["ball_mask"]])
        cv2.imwrite(os.path.join(a.out, f"{name}_masks.png"), masks)
        print(f"wrote {a.out}/{name}_map.png and {name}_masks.png")


if __name__ == "__main__":
    main()
