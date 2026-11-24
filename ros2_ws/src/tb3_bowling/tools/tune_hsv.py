"""Pick HSV thresholds for your real ball from a saved camera frame.

1. Save a frame from the robot:   ros2 run tb3_bowling ... or
   python3 tools/save_frame.py  (subscribes to /camera/image_raw and writes frame.png)
2. Find the ball's bounding box in the image (any image viewer shows pixel coords).
3. python3 tools/tune_hsv.py frame.png X0 Y0 X1 Y1
Prints ball_hsv_lo / ball_hsv_hi for config/real.yaml and writes mask.png to check.
"""
import sys
import numpy as np
import cv2

img = cv2.imread(sys.argv[1])
x0, y0, x1, y1 = map(int, sys.argv[2:6])
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
roi = hsv[y0:y1, x0:x1].reshape(-1, 3)
# central 60% of the box is (almost) all ball
cy, cx = (y1 - y0) // 2, (x1 - x0) // 2
inner = hsv[y0 + cy // 2: y1 - cy // 2, x0 + cx // 2: x1 - cx // 2].reshape(-1, 3)
lo = np.percentile(inner, 3, axis=0).astype(int)
hi = np.percentile(inner, 97, axis=0).astype(int)
lo = [max(0, lo[0] - 5), max(0, lo[1] - 30), max(0, lo[2] - 40)]
hi = [min(180, hi[0] + 5), 255, 255]
print(f"ball_hsv_lo: {lo}\nball_hsv_hi: {hi}")
if lo[0] < 10 or hi[0] > 170:
    print("NOTE: red/orange ball wraps around hue 0/180; this simple range may miss part of it.")
mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
cv2.imwrite("mask.png", mask)
frac = (mask > 0).mean()
print(f"mask covers {100*frac:.1f}% of the image (should be about the ball's area); see mask.png")
