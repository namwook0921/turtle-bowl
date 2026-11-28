"""Find the camera pitch on the real robot.

Put the ball on the floor straight ahead of the robot at a measured distance
(e.g. 0.50 m from the wheel axle to the ball centre), save a frame
(tools/save_frame.py), then:
  python3 tools/calibrate_pitch.py frame.png 0.50 [fx fy cx cy cam_x cam_z ball_radius] [hsv lo..hi]
It runs the same ball detector and searches pitch so the detected range matches.
Put the result in config/real.yaml (cam_pitch_deg).
"""
import sys, os
import numpy as np
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tb3_bowling.core.perception import Detector, PerceptionParams

img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
true_x = float(sys.argv[2])
p = PerceptionParams()
if len(sys.argv) >= 10:
    p.fx, p.fy, p.cx, p.cy, p.cam_x, p.cam_z, p.ball_radius = map(float, sys.argv[3:10])
if len(sys.argv) >= 16:
    v = list(map(int, sys.argv[10:16])); p.ball_hsv_lo, p.ball_hsv_hi = tuple(v[:3]), tuple(v[3:])
best = None
for pitch in np.arange(-30.0, 35.0, 0.1):   # negative = camera tilted up
    p.cam_pitch_deg = float(pitch)
    d = Detector(p).detect(img)
    if d.ball is None:
        continue
    err = abs(d.ball[0] - true_x)
    if best is None or err < best[0]:
        best = (err, pitch, d.ball)
if best is None:
    sys.exit("ball not detected: tune the HSV range first (tools/tune_hsv.py)")
print(f"cam_pitch_deg: {best[1]:.1f}   (detected ball at x={best[2][0]:.3f} y={best[2][1]:.3f}, error {best[0]*100:.1f} cm)")
if abs(best[2][1]) > 0.03:
    print("ball y is off by >3 cm: camera may be yawed, or the ball isn't straight ahead")
