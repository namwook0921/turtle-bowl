"""Tune the ball and pin colour ranges on a real frame, with sliders.

  python tools/hsv_tune.py frame_0.jpg ball          # blue ball:  tune until only the ball is white in the mask
  python tools/hsv_tune.py frame_0.jpg pin           # red pins:   the red range wraps hue 0, so two ranges are tuned
  python tools/hsv_tune.py frame_0.jpg ball --start "100,120,50,130,255,255"

Keys: s = print the yaml line, q = quit. OpenCV hue runs 0-179. Take the frame with
`ros2 run turtlebowl grab_frame` under the lights you will play in, with the ball and pins in view,
and tune on a few frames. Then paste the printed line into config/robot_bat.yaml and check with
tools/check_frames.py. Tips: keep S and V minimums as high as the ball allows (the carpet is dark
and unsaturated); a blue ball is H about 100-130; red is H 0-8 and 170-179.
"""
import argparse
import sys

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("what", choices=["ball", "pin"])
    ap.add_argument("--start", default="")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"cannot read {a.image}")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    default = "100,120,50,130,255,255" if a.what == "ball" else "0,110,60,4,255,255,172,110,60,180,255,255"
    vals = [int(x) for x in (a.start or default).split(",")]
    ranges = [vals[i:i + 6] for i in range(0, len(vals), 6)]
    win = "hsv_tune"
    cv2.namedWindow(win)
    names = ["H lo", "S lo", "V lo", "H hi", "S hi", "V hi"]
    for k, r in enumerate(ranges):
        for j, n in enumerate(names):
            cv2.createTrackbar(f"{k}:{n}", win, r[j], 179 if "H" in n else 255, lambda _: None)
    while True:
        mask = np.zeros(hsv.shape[:2], np.uint8)
        cur = []
        for k in range(len(ranges)):
            r = [cv2.getTrackbarPos(f"{k}:{n}", win) for n in names]
            cur.append(r)
            mask |= cv2.inRange(hsv, tuple(r[:3]), tuple(r[3:]))
        shown = img.copy()
        shown[mask > 0] = (0, 255, 0)
        cv2.imshow(win, np.hstack([img, shown, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
        k = cv2.waitKey(50) & 0xFF
        if k == ord("s"):
            flat = [x for r in cur for x in r]
            print(f"    {'ball_hsv' if a.what == 'ball' else 'band_hsv'}: {flat}")
        elif k in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
