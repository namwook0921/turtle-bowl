"""Pin detection from one RGB camera (real robot or MuJoCo), no ROS.

Steps
  1. Mask: "white" (low saturation, high value) or "hsv" (a hue range, for
     coloured pins or a band of coloured tape; lo hue > hi hue wraps through
     180 for red).
  2. Connected blobs. A blob touching the top of the image (wall, table) or
     whose bottom is cut off by the image edge is dropped.
  3. In each blob, every pin head is a local peak of the blob's top outline,
     so a merged blob of several pins still gives one detection per pin.
  4. Distance to each pin, using the KNOWN PIN HEIGHT:
       top  : ray through the head pixel meets the plane z = pin_height
       foot : ray through the lowest mask pixel under the head meets z = 0
     If the mask reaches the expected foot (within pin_height_tol), both are
     averaged (weighted by how far each plane is from the camera's height): a
     camera pitch error moves them in opposite directions, so it mostly cancels. If the bottom of the pin is shaded and missing from the
     mask (common with white pins), the top alone is used. A blob much taller
     than a pin at that distance (wall edge, chair leg) or with less than
     pin_min_coverage of a pin's height in the mask is rejected.
  5. Detections closer than pin_merge_dist are merged.
Output: pin centres in base_footprint, nearest first (the head pin).
"""
from __future__ import annotations
import math
import numpy as np
import cv2


def white_mask(hsv, p):
    return ((hsv[..., 1] <= p.pin_s_max) & (hsv[..., 2] >= p.pin_v_min)).astype(np.uint8) * 255


def pin_mask(hsv, p):
    if p.pin_color == "hsv":
        lo, hi = list(p.pin_hsv_lo), list(p.pin_hsv_hi)
        if lo[0] <= hi[0]:
            m = cv2.inRange(hsv, np.array(lo), np.array(hi))
        else:                                # hue wraps through 180 (red)
            m = cv2.inRange(hsv, np.array(lo), np.array([180, hi[1], hi[2]])) | \
                cv2.inRange(hsv, np.array([0, lo[1], lo[2]]), np.array(hi))
    else:
        m = white_mask(hsv, p)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if p.pin_close_px > 0:                   # join a pin split by a band/label/neck
        kc = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * p.pin_close_px + 1))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
    return m


def _range(det, xy):
    return math.hypot(xy[0] - det.p.cam_x, xy[1] - det.p.cam_y)


def _ray(det, u, v):
    """Unit-free ray direction in base_footprint for pixel (u, v) at the nominal pitch."""
    xn, yn = det._normalized(u, v)
    return det.R @ np.array([xn, yn, 1.0])


def _hit(det, d, z, dpitch):
    """Ray d tilted a further dpitch (rad, + = down) about the camera's y axis, hits z."""
    p = det.p
    c, s = math.cos(dpitch), math.sin(dpitch)
    dx = c * d[0] + s * d[2]
    dz = -s * d[0] + c * d[2]
    if abs(dz) < 1e-9:
        return None
    t = (z - p.cam_z) / dz
    if t <= 0:
        return None
    return p.cam_x + t * dx, p.cam_y + t * d[1]


def _row_for(det, u, rng, z, dpitch, v_lo, v_hi):
    """Image row in column u whose ray meets the plane z at distance rng (bisection)."""
    above = z > det.p.cam_z                  # plane above the camera: lower rows hit it further away
    for _ in range(40):
        mid = 0.5 * (v_lo + v_hi)
        b = _hit(det, _ray(det, u, mid), z, dpitch)
        r = _range(det, b) if b is not None else float("inf")
        if b is None:
            far = True
        else:
            far = r > rng
        # move toward rows that give rng
        if (far and not above) or (not far and above):
            v_lo = mid
        else:
            v_hi = mid
    return 0.5 * (v_lo + v_hi)


def _fit_pitch(det, dt, db, z_top, z_bot, max_deg):
    """Extra camera pitch (rad) for which the top and bottom rays meet the same pin
    (top above and foot below the camera). Returns (residual m, pitch) or None."""
    def g(a):
        t, b = _hit(det, dt, z_top, a), _hit(det, db, z_bot, a)
        if t is None or b is None:
            return None
        return _range(det, t) - _range(det, b)
    grid = np.radians(np.arange(-max_deg, max_deg + 1e-9, 0.25))
    vals = [g(a) for a in grid]
    for k in range(len(grid) - 1):
        a0, a1, g0, g1 = grid[k], grid[k + 1], vals[k], vals[k + 1]
        if g0 is None or g1 is None or (g0 > 0) == (g1 > 0):
            continue
        for _ in range(30):
            am = 0.5 * (a0 + a1)
            gm = g(am)
            if gm is None:
                break
            if (gm > 0) == (g0 > 0):
                a0, g0 = am, gm
            else:
                a1 = am
        return abs(g0), 0.5 * (a0 + a1)
    return None


def detect_pins(det, hsv, ball_px=None):
    """det: core.perception.Detector (for its camera geometry).

    Returns (pins, pins_px, rejected, mask, pitch_fix_deg). pins: [(x, y)] pin
    centres in base_footprint, nearest first; pins_px: matching (u, v_top) head
    pixels; rejected: [(u, v, reason)] for the debug image; pitch_fix_deg: the
    pitch correction fitted from this frame's pins (0 if not enough pins).
    """
    p = det.p
    H, W = hsv.shape[:2]
    # heights of the top and bottom of the masked part: the whole pin, or a tape band
    z_top = p.pin_mark_top if p.pin_mark_top > 0 else p.pin_height
    z_bot = max(0.0, p.pin_mark_bottom)
    # coloured mark on a light body: find the mark, then follow the body down to the foot
    follow = p.pin_color == "hsv" and p.pin_follow_body
    if follow:
        z_bot = 0.0
        body = white_mask(hsv, p) > 0
    bot_off = p.pin_base_radius if z_bot == 0 else 0.0
    mask = pin_mask(hsv, p)
    if ball_px is not None:                  # the ball is never a pin
        u, v, r = ball_px
        cv2.circle(mask, (int(u), int(v)), int(r * 1.3 + 3), 0, -1)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    rejected, heads = [], []
    # ---- 1. pin heads: local peaks of each blob's top outline
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < p.pin_min_area or h < 2:
            continue
        if y <= 0:
            rejected.append((x + w / 2, y + h / 2, "cut-top")); continue
        blob = lab[y:y + h, x:x + w] == i
        has = blob.any(axis=0)
        top = np.where(has, blob.argmax(axis=0), 10 ** 6)                  # first row per column
        bot = np.where(has, h - 1 - blob[::-1].argmax(axis=0), -1)         # last row per column
        if follow:
            # mark only: neighbouring marks are kept apart by the gap between them
            w_pin, half = float(w), 1
        else:
            # rough distance from the blob's highest point (generous search pitch), to size a pin
            d0 = _ray(det, x + int(top.argmin()) + 0.5, y + top.min())
            t0 = _hit(det, d0, z_top, 0.0)
            if t0 is None or _range(det, t0) > p.pin_max_range * 1.5:
                t0 = _hit(det, d0, z_top, -math.radians(p.pin_pitch_search_deg))
            if t0 is None or _range(det, t0) > p.pin_max_range * 1.5:
                rejected.append((x + w / 2, y + h / 2, "far")); continue
            w_pin = max(3.0, p.fx * p.pin_width / max(_range(det, t0), 0.05))
            half = max(1, int(round(w_pin / 2)))
        tmin = np.array([top[max(0, j - half):j + half + 1].min() for j in range(w)])
        peaks = np.where(has & (top == tmin))[0]
        groups = np.split(peaks, np.where(np.diff(peaks) > 1)[0] + 1) if len(peaks) else []
        for g in groups:
            j = int(round(g.mean()))
            lo_, hi_ = max(0, j - half), min(w, j + half + 1)
            u, vt, vb = x + j + 0.5, y + top[j] - 0.5, y + bot[lo_:hi_].max() + 0.5
            if follow:
                # walk down the light body under the mark, bridging short gaps (shading, label)
                c0, c1 = max(0, int(u) - 1), min(W, int(u) + 2)
                r, last, gap = int(vb) + 1, int(vb), 0
                while r < H and gap <= p.pin_close_px + 2:
                    if body[r, c0:c1].any():
                        last, gap = r, 0
                    else:
                        gap += 1
                    r += 1
                vb = last + 0.5
            # mask width a little below the head (pins are narrow; walls/boxes are not)
            r3 = min(h - 1, top[j] + max(1, int((vb - vt) / 3)))
            row = blob[r3]
            wid = 0
            if row[j]:
                l = j
                while l > 0 and row[l - 1]:
                    l -= 1
                rr = j
                while rr < w - 1 and row[rr + 1]:
                    rr += 1
                wid = rr - l + 1
            if follow:
                wid = 0                      # the mark's width says nothing here
            # foot hidden behind the ball (or the image edge): only the top can be trusted
            hidden = vb >= H - 1.5
            if ball_px is not None:
                bu, bv, br = ball_px
                hidden |= math.hypot(u - bu, vb + 3 - bv) < br * 1.3 + 6
            heads.append(dict(blob=i, u=u, vt=vt, vb=vb, wid=wid, w_pin=w_pin, cut=hidden,
                              dt=_ray(det, u, vt), db=_ray(det, u, vb)))
    # ---- 2. camera pitch from pins whose whole marked part is visible: every pin
    # shares the camera, so the median pitch that makes top and bottom agree
    # corrects a mis-measured cam_pitch_deg (logged, so you can fix the config)
    fits = []
    # only well posed when the two edges are on opposite sides of the camera's height
    # (whole pin, foot visible): a band entirely above or below it can't tell
    # pitch from distance
    if p.pin_pitch_search_deg > 0 and min(z_top - p.cam_z, p.cam_z - z_bot) > 0.02:
        # per blob only the tallest-looking head: it is the front pin, whose foot is its
        # own (a pin behind another one shows the front pin's foot under its head)
        front = {}
        for hd in heads:
            if not hd["cut"] and (hd["blob"] not in front or hd["vt"] < front[hd["blob"]]["vt"]):
                front[hd["blob"]] = hd
        for hd in front.values():
            f = _fit_pitch(det, hd["dt"], hd["db"], z_top, z_bot, p.pin_pitch_search_deg)
            if f is not None and abs(math.degrees(f[1])) < p.pin_pitch_search_deg - 0.05:
                fits.append(f[1])
    if len(fits) >= p.pin_pitch_min_pins:
        dp = float(np.median(fits))
        # remembered for frames where every pin's foot is hidden (e.g. behind the ball)
        det.pitch_hint = dp if det.pitch_hint is None else 0.8 * det.pitch_hint + 0.2 * dp
    else:
        dp = det.pitch_hint or 0.0
    # ---- 3. locate each pin with that pitch, and check its size against a real pin.
    # Range it from the edge whose plane is further from the camera's height (a ray
    # that grazes its plane has a big error per pixel), then check the other edge.
    top_better = abs(z_top - p.cam_z) >= abs(z_bot - p.cam_z)
    found = []
    for hd in heads:
        u, vt, vb = hd["u"], hd["vt"], hd["vb"]
        top_ref = top_better
        if hd["cut"]:                        # foot hidden: the top, if it is usable at all
            if abs(z_top - p.cam_z) < 0.03:
                rejected.append((u, vt, "foot hidden")); continue
            top_ref = True
        ref = _hit(det, hd["dt"] if top_ref else hd["db"], z_top if top_ref else z_bot, dp)
        if ref is None or _range(det, ref) > p.pin_max_range:
            rejected.append((u, vt, "far")); continue
        if top_ref:
            v_other = _row_for(det, u, _range(det, ref), z_bot, dp, vt, H * 3)
            h_exp = v_other - vt
        else:
            v_other = _row_for(det, u, _range(det, ref), z_top, dp, -H * 2, vb)
            h_exp = vb - v_other
        if h_exp <= 1.5:
            continue
        cov = (vb - vt) / h_exp
        if cov < p.pin_min_coverage and not (hd["cut"] and top_ref):
            rejected.append((u, vt, f"short {cov:.2f}")); continue
        if cov > p.pin_max_coverage:
            rejected.append((u, vt, f"tall {cov:.2f}")); continue
        if hd["wid"] > p.pin_max_width_frac * hd["w_pin"]:
            rejected.append((u, vt, "wide")); continue
        tp = _hit(det, hd["dt"], z_top, dp)
        ft = _hit(det, hd["db"], z_bot, dp)
        if ft is not None:                   # foot edge -> pin axis
            d = _range(det, ft) + 1e-9
            ft = (ft[0] + bot_off * (ft[0] - p.cam_x) / d, ft[1] + bot_off * (ft[1] - p.cam_y) / d)
        if not hd["cut"] and abs(cov - 1) <= p.pin_height_tol and tp is not None and ft is not None:
            wt, wb = (z_top - p.cam_z) ** 2, (z_bot - p.cam_z) ** 2
            cx = (wt * tp[0] + wb * ft[0]) / (wt + wb + 1e-12)
            cy = (wt * tp[1] + wb * ft[1]) / (wt + wb + 1e-12)
        elif top_ref:
            cx, cy = tp                      # bottom hidden or shaded: the top alone
        else:
            rejected.append((u, vt, f"cov {cov:.2f}")); continue
        found.append(((cx, cy), (u, vt)))
    # ---- 4. merge duplicates (plateaus, a pin split in two blobs)
    merged = []
    for xy, px in sorted(found, key=lambda f: math.hypot(*f[0])):
        if all(math.hypot(m[0][0] - xy[0], m[0][1] - xy[1]) >= p.pin_merge_dist for m in merged):
            merged.append((xy, px))
    return ([(float(m[0][0]), float(m[0][1])) for m in merged],
            [(float(m[1][0]), float(m[1][1])) for m in merged], rejected, mask, math.degrees(dp))
