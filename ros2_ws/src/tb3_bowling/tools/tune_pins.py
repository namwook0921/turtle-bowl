"""Pick pin colour thresholds from a saved camera frame (tools/save_frame.py).

Open the frame in any image viewer and read off a box around ONE pin (whole pin,
top to foot), then:
  python3 tools/tune_pins.py frame.png X0 Y0 X1 Y1                  # white pins
  python3 tools/tune_pins.py frame.png X0 Y0 X1 Y1 --mark MX0 MY0 MX1 MY1   # coloured tape/mark
For --mark, give a second box tightly inside the coloured tape on the same pin.
Prints the real.yaml lines, says how much of the floor and the background would also pass
(those must be ~0), and writes tune_mask.png. Then run tools/check_pins.py on the frame.
"""
import sys
import numpy as np
import cv2

a = sys.argv[1:]
img = cv2.imread(a[0])
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
H, W = hsv.shape[:2]
x0, y0, x1, y1 = map(int, a[1:5])
mark = list(map(int, a[a.index("--mark") + 1:a.index("--mark") + 5])) if "--mark" in a else None
pin = hsv[y0:y1, x0:x1]
# reference regions: floor = band below the pin's foot, background = band above its top
floor = hsv[min(H - 1, y1 + 5):min(H, y1 + 40)].reshape(-1, 3)
back = hsv[max(0, y0 - 60):max(1, y0 - 5)].reshape(-1, 3)

def frac(m_fn, region):
    return 100.0 * m_fn(region).mean() if len(region) else float("nan")

if mark is None:
    # the middle third of the box's width is (nearly) all pin
    w = x1 - x0
    core = pin[:, w // 3: 2 * w // 3].reshape(-1, 3)
    s_max = int(min(255, np.percentile(core[:, 1], 90) + 12))
    v_min = int(max(0, np.percentile(core[:, 2], 15) - 15))
    fn = lambda r: (r[:, 1] <= s_max) & (r[:, 2] >= v_min)
    print(f"pin_color: white\npin_s_max: {s_max}\npin_v_min: {v_min}")
    cover = fn(core).mean() * 100
    print(f"covers {cover:.0f}% of the pin's middle column (want > 70; the shaded bottom may drop out)")
    m = ((hsv[..., 1] <= s_max) & (hsv[..., 2] >= v_min)).astype(np.uint8) * 255
else:
    mx0, my0, mx1, my1 = mark
    mk = hsv[my0:my1, mx0:mx1].reshape(-1, 3)
    # keep the coloured pixels only (a loose box also catches grey/white ones)
    col = mk[mk[:, 1] >= max(60, np.percentile(mk[:, 1], 50))]
    if len(col) < 5:
        sys.exit("no saturated colour in the --mark box: is it on the tape?")
    mk = col
    h = mk[:, 0].astype(float) * 2 * np.pi / 180.0           # hue is circular (0..180)
    mean = np.arctan2(np.sin(h).mean(), np.cos(h).mean()) * 180.0 / (2 * np.pi)
    d = ((mk[:, 0] - mean + 90) % 180) - 90
    lo_h = int(round((mean + np.percentile(d, 3) - 4) % 180))
    hi_h = int(round((mean + np.percentile(d, 97) + 4) % 180))
    s_lo = int(max(0, np.percentile(mk[:, 1], 5) - 30))
    v_lo = int(max(0, np.percentile(mk[:, 2], 5) - 40))
    lo, hi = [lo_h, s_lo, v_lo], [hi_h, 255, 255]
    if lo_h <= hi_h:
        fn = lambda r: (r[:, 0] >= lo_h) & (r[:, 0] <= hi_h) & (r[:, 1] >= s_lo) & (r[:, 2] >= v_lo)
    else:
        fn = lambda r: ((r[:, 0] >= lo_h) | (r[:, 0] <= hi_h)) & (r[:, 1] >= s_lo) & (r[:, 2] >= v_lo)
    print(f"pin_color: hsv\npin_hsv_lo: {lo}\npin_hsv_hi: {hi}")
    if 95 <= mean <= 130:
        print("WARNING: that's the ball's blue: use another colour of tape")
    print(f"covers {fn(mk).mean() * 100:.0f}% of the mark box (want > 85)")
    # the body below the mark, for pin_follow_body
    body = hsv[my1 + 2:y1, x0 + (x1 - x0) // 3: x0 + 2 * (x1 - x0) // 3].reshape(-1, 3)
    if len(body):
        s_max = int(min(255, np.percentile(body[:, 1], 90) + 12))
        v_min = int(max(0, np.percentile(body[:, 2], 15) - 15))
        print(f"pin_s_max: {s_max}   # body under the mark, for pin_follow_body\npin_v_min: {v_min}")
    m = (fn(hsv.reshape(-1, 3)).reshape(H, W)).astype(np.uint8) * 255
print(f"also passes: {frac(fn, floor):.1f}% of the floor below the pin, {frac(fn, back):.1f}% of the background above it"
      " (both should be ~0; if not, the pins need more contrast: tape, a backdrop, or a darker floor)")
cv2.imwrite("tune_mask.png", m)
print("wrote tune_mask.png")
