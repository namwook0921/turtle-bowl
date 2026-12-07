"""Classical-CV perception for TurtleBowl (no ROS, no ML; OpenCV 4.5 + numpy 1.21).

Designed around a LOW camera (4-10 cm) with only a 640x480 webcam:
  * Ranging from the floor plane is useless at a few cm of height (a 1 deg tilt error
    moves a 1 m estimate by tens of cm), so ranges come from KNOWN SIZES instead:
      - ball: apparent radius -> distance (pinhole), direction from the blob centre;
      - pins: the angle between a pin's top and its foot, with the known pin height:
        d = H / (tan(e_top) - tan(e_foot)). A pitch error shifts both angles by the
        same amount, so d barely changes.
  * Bearings (left/right angles) come from pixel columns and are robust.
  * The floor contact is used only as a sanity check (does this white blob stand on
    the floor at the distance its height implies?), which rejects walls, desks, bins.

All outputs are in base_footprint (x forward, y left, metres) at the image timestamp.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class VisionParams:
    # camera mount in base_footprint (MEASURE on the robot)
    cam_x: float = 0.044
    cam_y: float = 0.0
    cam_z: float = 0.045
    cam_pitch_up_deg: float = 8.12
    cam_roll_deg: float = 0.0
    # ball
    ball_radius: float = 0.0286
    ball_hsv: list = field(default_factory=lambda: [[7, 130, 70, 22, 255, 255]])   # orange; ranges (h,s,v lo, h,s,v hi); keep clear of the red pin bands (H 0-4)
    ball_min_area: int = 20
    ball_offaxis: bool = False         # correct the ball's apparent size for where it is in the image: away
                                       # from the image centre a sphere images as an ellipse, up to ~8 % larger.
                                       # Off by default: the U pusher's stop_bias was tuned without it.
    ball_r_bias_px: float = 0.0        # the colour mask reads the ball this many px too large (blur, JPEG);
                                       # taken off the fitted radius before ranging. tools/bat_check_vision.py
    # pins
    pin_height: float = 0.15
    pin_width: float = 0.040           # widest diameter
    band_z: float = 0.100              # height of the coloured band's centre above the floor
    band_width: float = 0.0194         # band diameter
    band_hsv: list = field(default_factory=lambda: [[0, 110, 60, 4, 255, 255], [172, 110, 60, 180, 255, 255]])  # red
    pin_s_max: int = 70
    pin_v_min: int = 100
    pin_foot_tol_deg: float = 4.0      # allowed mismatch between foot angle and band-implied distance
    max_range: float = 3.5
    # --- small printed pins (70 % scale: 66 mm tall, 10 mm knob). Both flags are off by default, which
    # leaves the detector exactly as validated for the 95 mm pins.
    pin_solid: bool = False            # the pin is coloured all over (no white body): a coloured blob is the WHOLE pin. Its
                                       # top (at pin_height) and its bottom row (the foot) range it; band_hsv is the pin's colour,
                                       # band_width the width of its narrow top knob, band_z is not used. Merged blobs of
                                       # neighbouring pins are split at their knobs, pins hidden behind another are dropped.
    pin_scaled: bool = False           # white pins with a small knob: size thresholds follow the knob's expected size in
                                       # pixels (band_width * f / range) instead of fixed pixels, a merged row of knobs is
                                       # split at its ends, and the foot is found to sub-pixel precision
    pin_knob_h: float = 0.0            # pin_solid: height of the narrow top knob; 0 = 0.85 * band_width
    pin_width_ratio: list = field(default_factory=lambda: [0.45, 1.7])   # pin_solid / pin_scaled: accepted knob width in
                                       # pixels relative to band_width * f / range (a knob hidden behind another is narrower)


@dataclass
class Detection:
    x: float
    y: float
    range: float
    bearing: float
    u: float
    v: float
    size_px: float
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        d = dict(x=self.x, y=self.y, range=self.range, bearing=self.bearing, u=self.u, v=self.v, size_px=self.size_px)
        d.update(self.extra)
        return d


def mount_rotation(pitch_up_deg, roll_deg):
    """Rotation taking optical-frame vectors (x right, y down, z forward) to base_footprint.
    Same construction as the sim camera (world.py), so sim and perception agree."""
    th = math.radians(pitch_up_deg)
    f = np.array([math.cos(th), 0.0, math.sin(th)])
    up = np.array([-math.sin(th), 0.0, math.cos(th)])
    right = np.cross(f, up)
    rl = math.radians(roll_deg)
    right, up = right * math.cos(rl) + up * math.sin(rl), up * math.cos(rl) - right * math.sin(rl)
    return np.stack([right, -up, f], 1)


class Vision:
    def __init__(self, p: VisionParams):
        self.p = p
        self.K = None
        self.R = mount_rotation(p.cam_pitch_up_deg, p.cam_roll_deg)
        self.t = np.array([p.cam_x, p.cam_y, p.cam_z])
        self._maps = None
        self.trace = None                  # set to a list to collect why candidates were dropped (debugging)

    # ------------------------------------------------------------------ camera model
    def set_camera(self, K, D, width, height):
        K = np.asarray(K, float).reshape(3, 3)
        D = np.asarray(D, float).ravel()
        if self.K is not None and np.allclose(K, self.K) and self._D is not None and np.allclose(D, self._D):
            return
        self.K, self._D = K, D
        self._maps = None
        if np.any(np.abs(D) > 1e-9):
            self._maps = cv2.initUndistortRectifyMap(K, D, None, K, (width, height), cv2.CV_16SC2)

    def ray(self, u, v):
        """Unit ray in base_footprint through undistorted pixel (u, v)."""
        K = self.K
        d = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        d = self.R @ d
        return d / np.linalg.norm(d)

    @staticmethod
    def elevation(d):
        return math.atan2(d[2], math.hypot(d[0], d[1]))

    # ------------------------------------------------------------------ main
    def process(self, bgr):
        if self._maps is not None:
            bgr = cv2.remap(bgr, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ball, bmask = self.detect_ball(hsv)
        pins, pmask = self.detect_pins(hsv, bmask)
        head = min(pins, key=lambda p: p.range) if pins else None
        return dict(ball=ball, pins=pins, head=head, image=bgr, ball_mask=bmask, pin_mask=pmask)

    # ------------------------------------------------------------------ ball
    def detect_ball(self, hsv):
        p = self.p
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for h0, s0, v0, h1, s1, v1 in p.ball_hsv:
            mask |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        H, W = mask.shape
        cands = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < p.ball_min_area:
                continue
            pts = c.reshape(-1, 2).astype(float)
            border = (pts[:, 0] <= 1) | (pts[:, 0] >= W - 2) | (pts[:, 1] <= 1) | (pts[:, 1] >= H - 2)
            trunc = bool(border.mean() > 0.05)
            fit = pts[~border] if trunc and (~border).sum() >= 8 else pts
            cx, cy, r = _circle_fit(fit)
            if not np.isfinite(r) or r < 2.5 or r > 2000:
                continue
            fill = area / (math.pi * r * r)
            if not trunc and fill < 0.55:
                continue
            score = area * (1.0 if not trunc else 0.5)
            cands.append((score, cx, cy, r, trunc))
        for _, cx, cy, r, trunc in sorted(cands, reverse=True):
            det = self._ball_3d(cx, cy, r, trunc)
            if det is not None:
                return det, mask
        return None, mask

    def _ball_3d(self, cx, cy, r, trunc):
        p = self.p
        d = self.ray(cx, cy)
        f = 0.5 * (self.K[0, 0] + self.K[1, 1])
        r = max(r - p.ball_r_bias_px, 1.0)
        if p.ball_offaxis:
            cos_t = 1.0 / math.sqrt(1.0 + ((cx - self.K[0, 2]) / self.K[0, 0]) ** 2 + ((cy - self.K[1, 2]) / self.K[1, 1]) ** 2)
            alpha = _sphere_half_angle(r / f, cos_t)
        else:
            alpha = math.atan(r / f)
        D = p.ball_radius / math.sin(alpha)                    # camera -> ball centre
        P = self.t + D * d
        rng = math.hypot(P[0], P[1])
        if rng > p.max_range:
            return None
        # a ball rests on the floor: its centre must be ~1 radius up (tolerance grows with range
        # for tilt error). Rejects pin bands / red-orange things on the pins or the walls.
        if abs(P[2] - p.ball_radius) > 0.02 + 0.035 * rng:
            return None
        return Detection(float(P[0]), float(P[1]), rng, math.atan2(P[1], P[0]), cx, cy, r,
                        dict(truncated=trunc, z=float(P[2])))

    # ------------------------------------------------------------------ pins
    def detect_pins(self, hsv, ball_mask):
        """Pins are found by their coloured band, then ranged from the angle between the
        band and the pin's foot (where the light pin body meets the dark carpet)."""
        p = self.p
        H, W = hsv.shape[:2]
        band = np.zeros((H, W), np.uint8)
        for h0, s0, v0, h1, s1, v1 in p.band_hsv:
            band |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
        band[cv2.dilate(ball_mask, np.ones((7, 7), np.uint8)) > 0] = 0
        band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        self._ball_near = cv2.dilate(ball_mask, np.ones((5, 5), np.uint8)) > 0   # a pin next to the ball is cut by it
        if p.pin_solid:
            return self._detect_solid(band, hsv[..., 1].astype(np.float32)), band
        white = None
        self._v = hsv[..., 2].astype(np.float32)
        self._s = hsv[..., 1].astype(np.float32)
        self._carpet_v = float(np.median(self._v[H - 25:, :]))
        self._carpet_s = float(np.median(self._s[H - 25:, :]))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(band, connectivity=8)
        f = 0.5 * (self.K[0, 0] + self.K[1, 1])
        out = []
        for i in range(1, n):
            x0, y0, w, h, area = stats[i]
            if area < 3 or w < 2:
                continue
            if p.pin_scaled:
                if x0 <= 0 or x0 + w >= W:
                    continue                               # cut by the image edge: the knob's width is not known
                out += self._knob_pin(x0, x0 + w, y0, y0 + h, f, H, W)
                continue
            # a merged row of bands from several pins: split by expected band width later
            for (xa, xb) in self._split_runs(lab[y0:y0 + h, x0:x0 + w] == i, h, w):
                d = self._pin_from_band(x0 + xa, x0 + xb, y0, y0 + h, white, f, H, W)
                if d is not None:
                    out.append(d)
        return self._dedupe(out), band

    # ------------------------------------------------------------------ small white pins with a knob
    def _knob_pin(self, xa, xb, ya, yb, f, H, W, split=True):
        """pin_scaled version of _pin_from_band for one knob blob [xa, xb) x [ya, yb): the foot is found
        to sub-pixel precision (half way between the body's and the carpet's brightness) and the blob's
        width is judged against the knob's expected width in pixels at the range the foot implies. A blob
        that is two or three knobs wide is cut into that many knobs, each judged on its own columns."""
        p = self.p
        uc = 0.5 * (xa + xb - 1)
        vb = 0.5 * (ya + yb - 1)
        w_px = xb - xa
        cw = max(1.0, 0.3 * w_px)
        c0, c1 = int(max(0, round(uc - cw))), int(min(W, round(uc + cw) + 1))
        vch = self._v[:, c0:c1].mean(1)
        body = float(np.median(vch[yb:min(H, yb + max(3, (yb - ya) * 2))])) if yb < H else 255.0
        carpet = self._carpet_v
        foot = None
        if body - carpet >= 25:
            thr = carpet + 0.5 * (body - carpet)
            for r in range(yb + 1, H - 1):
                if vch[r] < thr and vch[r + 1] < thr:
                    foot = (r - 1) + (vch[r - 1] - thr) / max(vch[r - 1] - vch[r], 1e-3)
                    break
        if foot is None:
            return self._drop("nofoot", uc, vb)
        if self._ball_near[yb:int(foot) + 2, max(0, c0 - 1):c1 + 1].any():
            return self._drop("ball", uc, vb)               # the ball is in front of the pin's body or its foot
        db = self.ray(uc, vb)
        eb = self.elevation(db)
        bearing = math.atan2(db[1], db[0])
        ef = self.elevation(self.ray(uc, foot))
        denom = math.tan(eb) - math.tan(ef)
        if denom <= 1e-4:
            return self._drop("denom", uc, vb)
        d = p.band_z / denom
        if not (0.06 < d < p.max_range):
            return self._drop("range", uc, vb, d)
        if abs(ef - math.atan2(-p.cam_z, d)) > math.radians(p.pin_foot_tol_deg):
            return self._drop("floor", uc, vb, d)
        w_exp = p.band_width * f / d * math.cos(bearing)
        lo, hi = p.pin_width_ratio
        if split and w_px > hi * w_exp:
            n = int(round(w_px / w_exp))
            if 2 <= n <= 4 and abs(w_px - n * w_exp) <= 0.4 * w_exp:
                cuts = [int(round(w_px * k / n)) for k in range(n + 1)]
                return [q for k in range(n) for q in self._knob_pin(xa + cuts[k], xa + cuts[k + 1], ya, yb, f, H, W, split=False)]
        if not (lo * w_exp <= w_px <= hi * w_exp):
            return self._drop("width", uc, vb, d, w_px, w_exp)
        dd = d + p.pin_width / 2
        x, y = self.t[0] + dd * math.cos(bearing), self.t[1] + dd * math.sin(bearing)
        return [Detection(float(x), float(y), float(math.hypot(x, y)), float(math.atan2(y, x)), float(uc), float(foot),
                          float(foot - vb), dict(how="foot", band_v=float(vb), knob_px=int(w_px)))]

    # ------------------------------------------------------------------ all-coloured pins
    def _detect_solid(self, mask, sat):
        """Pins printed in one colour. Seen from a camera at about their height they are red bars of
        different depth that overlap in the image, so a blob is NOT one pin. What separates pins is the
        narrow knob on top: every pin shows its knob as a plateau in the blob's top edge, and the
        pin's bottom row below the knob is its foot. A knob that is narrower than it should be is
        partly hidden behind another pin (its foot would be the other pin's): dropped, not mis-ranged."""
        H, W = mask.shape
        f = 0.5 * (self.K[0, 0] + self.K[1, 1])
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for i in range(1, n):
            x0, y0, w, h, area = stats[i]
            if area < 6 or w < 2 or h < 4:
                continue
            if x0 <= 0 or y0 <= 0 or x0 + w >= W or y0 + h >= H:
                continue                                   # clipped by the image: top or foot missing
            out += self._solid_from_blob(lab[y0:y0 + h, x0:x0 + w] == i, x0, y0, f, sat)
        return self._dedupe(out)

    def _solid_from_blob(self, comp, x0, y0, f, sat):
        p = self.p
        h, w = comp.shape
        r0 = comp.argmax(0) + y0
        r1 = h - 1 - comp[::-1].argmax(0) + y0
        # sub-pixel edges: where the saturation crosses the mask's threshold between the last pixel
        # outside and the first inside (the edge pixels are blends of pin and background)
        thr = float(min(r[1] for r in p.band_hsv))
        cols = np.arange(x0, x0 + w)
        sa, sb = sat[np.maximum(r0 - 1, 0), cols], sat[r0, cols]
        top = (r0 - 1) + np.clip((thr - sa) / np.maximum(sb - sa, 1.0), 0.0, 1.0)
        sa, sb = sat[r1, cols], sat[np.minimum(r1 + 1, sat.shape[0] - 1), cols]
        bot = r1 + np.clip((sa - thr) / np.maximum(sa - sb, 1.0), 0.0, 1.0)
        d0 = p.pin_height * f / h                          # rough range from the blob's height (nearest pin)
        wk0 = p.band_width * f / d0
        kh0 = (p.pin_knob_h if p.pin_knob_h > 0 else 0.85 * p.band_width) * f / d0
        K = int(math.ceil(1.2 * wk0)) + 1
        tol = max(0.6, 0.15 * kh0)
        # columns on a knob plateau: as high as anything within about a knob width around them
        peak = np.zeros(w, bool)
        for c in range(w):
            peak[c] = top[c] <= top[max(0, c - K):c + K + 1].min() + tol
        res = []
        c = 0
        while c < w:
            if not peak[c]:
                c += 1
                continue
            c1 = c
            while c1 + 1 < w and peak[c1 + 1]:
                c1 += 1
            res += self._solid_pin(top[c:c1 + 1], bot[c:c1 + 1], x0 + c, x0 + c1, f)
            c = c1 + 1
        return res

    def _solid_pin(self, top, bot, ua, ub, f, split=True):
        p = self.p
        wr = ub - ua + 1
        uc = 0.5 * (ua + ub)
        m = len(top)
        cc = slice(m // 4, m - m // 4) if m >= 4 else slice(0, m)
        r_a, r_b = int(top.min()), int(bot.max()) + 2
        if self._ball_near[r_a:r_b, max(0, ua - 1):ub + 2].any():
            return self._drop("ball", 0.5 * (ua + ub), r_a)  # the ball hides part of the pin
        vt = float(np.median(top[cc]))                     # top edge of the knob, in pixel-centre coordinates
        vf = float(np.median(bot[cc]))                     # bottom edge: the foot
        dt, df = self.ray(uc, vt), self.ray(uc, vf)
        et, ef = self.elevation(dt), self.elevation(df)
        denom = math.tan(et) - math.tan(ef)
        if denom <= 1e-4:
            return self._drop("denom", uc, vt)
        d = p.pin_height / denom
        if not (0.06 < d < p.max_range):
            return self._drop("range", uc, vt, d)
        if abs(ef - math.atan2(-p.cam_z, d)) > math.radians(p.pin_foot_tol_deg):
            return self._drop("floor", uc, vt, d, math.degrees(ef - math.atan2(-p.cam_z, d)))   # the bottom is not on the floor at that distance
        bearing = math.atan2(dt[1], dt[0])
        w_exp = p.band_width * f / d * math.cos(bearing)
        lo, hi = p.pin_width_ratio
        if split and wr > hi * w_exp:
            # two or three knobs side by side on one plateau (pins at the same depth whose knobs touch):
            # each one is judged on its own columns
            n = int(round(wr / w_exp))
            if 2 <= n <= 3 and abs(wr - n * w_exp) <= 0.4 * w_exp:
                cuts = [int(round(m * k / n)) for k in range(n + 1)]
                return [d for k in range(n) for d in self._solid_pin(top[cuts[k]:cuts[k + 1]], bot[cuts[k]:cuts[k + 1]],
                                                                     ua + cuts[k], ua + cuts[k + 1] - 1, f, split=False)]
        if not (lo * w_exp <= wr <= hi * w_exp):
            return self._drop("width", uc, vt, d, wr, w_exp)   # hidden behind another pin / two knobs fused / not a pin
        dd = d + p.pin_width / 2
        x, y = self.t[0] + dd * math.cos(bearing), self.t[1] + dd * math.sin(bearing)
        return [Detection(float(x), float(y), float(math.hypot(x, y)), float(math.atan2(y, x)), float(uc), float(vf),
                          float(vf - vt), dict(how="solid", band_v=float(vt), knob_px=int(wr)))]

    def _drop(self, why, *info):
        if self.trace is not None:
            self.trace.append((why,) + info)
        return []

    def _dedupe(self, dets):
        dets = sorted(dets, key=lambda d: d.range)
        keep = []
        for d in dets:
            if all(math.hypot(d.x - k.x, d.y - k.y) > 0.6 * self.p.pin_width for k in keep):
                keep.append(d)
        return keep

    @staticmethod
    def _split_runs(comp, h, w):
        """Split a band component where its column-wise thickness pinches (two pins
        side by side). Returns column ranges [xa, xb)."""
        thick = comp.sum(0).astype(float)
        if w < 6:
            return [(0, w)]
        runs, start = [], 0
        mx = thick.max()
        for c in range(1, w - 1):
            if thick[c] < 0.35 * mx and thick[c] <= thick[c - 1] and thick[c] <= thick[c + 1] and c - start >= 3:
                runs.append((start, c))
                start = c + 1
        runs.append((start, w))
        return [r for r in runs if r[1] - r[0] >= 2]

    def _pin_from_band(self, xa, xb, ya, yb, white, f, H, W):
        p = self.p
        uc = 0.5 * (xa + xb - 1)
        vb = 0.5 * (ya + yb - 1)
        band_w_px = xb - xa
        # walk down the pin body from the band to the foot. Adaptive: the body's brightness
        # just below the band vs the carpet's (bottom rows of the image); the foot is where
        # the column drops to the midpoint for 3 rows.
        c0, c1 = int(max(0, uc - max(1, 0.25 * band_w_px))), int(min(W, uc + max(1, 0.25 * band_w_px) + 1))
        vch = self._v[:, c0:c1].mean(1)
        sch = self._s[:, c0:c1].mean(1)
        body = float(np.median(vch[yb:min(H, yb + max(3, (yb - ya) * 2))])) if yb < H else 255.0
        thr = self._carpet_v + 0.3 * (body - self._carpet_v)
        foot = None
        dark_run = 0
        last = yb
        sc = self._carpet_s
        for v in range(yb, H):
            bright = vch[v] > thr and sch[v] < p.pin_s_max + 30
            grey = sc > 30 and sch[v] < 0.55 * sc and vch[v] > 0.5 * self._carpet_v
            if bright or grey:
                last, dark_run = v, 0
            else:
                dark_run += 1
                if dark_run >= 3:
                    foot = last + 0.5
                    break
        if body - self._carpet_v < 25:
            foot = None if foot is None else foot      # low contrast: keep, checks below will judge
        db = self.ray(uc, vb)
        eb = self.elevation(db)
        bearing = math.atan2(db[1], db[0])
        d_width = p.band_width * f / max(band_w_px, 1) * math.cos(bearing)   # coarse, from band width
        if foot is not None:
            df = self.ray(uc, foot)
            ef = self.elevation(df)
            denom = math.tan(eb) - math.tan(ef)
            if denom <= 1e-4:
                return self._drop("denom", uc, vb) or None
            d = p.band_z / denom
            # the foot must be on the floor at that distance, and the band's width must agree
            e_pred = math.atan2(-p.cam_z, d)
            if abs(ef - e_pred) > math.radians(p.pin_foot_tol_deg):
                return self._drop("floor", uc, vb, d) or None
            ratio = d_width / d
            if not (0.45 < ratio < 2.2):
                return self._drop("width", uc, vb, d, band_w_px, band_w_px * ratio) or None        # foot belongs to another (nearer) pin, or not a pin
            how = "foot"
        else:
            # foot below the image (very close): fall back to the band width
            if band_w_px < 10:
                return self._drop("nofoot", uc, vb, 0, band_w_px, band_w_px) or None
            d, how = d_width, "width"
        if not (0.06 < d < p.max_range):
            return None
        dd = d + p.pin_width / 2           # visible face -> pin axis (best fit vs ground truth in sim)
        x = self.t[0] + dd * math.cos(bearing)
        y = self.t[1] + dd * math.sin(bearing)
        size = (foot - vb) if foot is not None else band_w_px
        return Detection(float(x), float(y), float(math.hypot(x, y)), float(math.atan2(y, x)), float(uc),
                         float(foot if foot is not None else vb), float(size), dict(how=how, band_v=float(vb)))

    # ------------------------------------------------------------------ debug
    @staticmethod
    def draw(res, scale=1.0):
        img = res["image"].copy()
        b = res["ball"]
        if b is not None:
            cv2.circle(img, (int(b.u), int(b.v)), int(max(b.size_px, 2)), (0, 255, 0), 2)
            cv2.putText(img, f"ball {b.range:.2f}m {math.degrees(b.bearing):+.0f}", (int(b.u) - 40, int(b.v) - int(b.size_px) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        for k, pdt in enumerate(res["pins"]):
            col = (0, 0, 255) if pdt is res["head"] else (255, 160, 0)
            cv2.line(img, (int(pdt.u), int(pdt.v)), (int(pdt.u), int(pdt.extra.get("band_v", pdt.v))), col, 2)
            if pdt is res["head"]:
                cv2.putText(img, f"head {pdt.range:.2f}m {math.degrees(pdt.bearing):+.1f}", (int(pdt.u) - 50, int(pdt.extra.get("band_v", pdt.v)) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        return img


def _sphere_half_angle(r_over_f, cos_t):
    """Angular radius of a sphere whose image, centred cos_t off the optical axis, has a fitted
    circle of radius r (in focal lengths). The image is an ellipse: semi-axes
    sin(a)cos(a)/(cos^2 t - sin^2 a) along the radius from the image centre and
    sin(a)/sqrt(cos^2 t - sin^2 a) across it; a circle fit returns about their mean."""
    lo, hi = 0.0, math.asin(min(0.999, cos_t)) * 0.98
    for _ in range(40):
        a = 0.5 * (lo + hi)
        s, den = math.sin(a), cos_t * cos_t - math.sin(a) ** 2
        if 0.5 * (s * math.cos(a) / den + s / math.sqrt(den)) > r_over_f:
            hi = a
        else:
            lo = a
    return 0.5 * (lo + hi)


def _circle_fit(pts):
    """Algebraic (Kasa) least-squares circle fit."""
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack([x, y, np.ones_like(x)], 1)
    b = x * x + y * y
    try:
        c, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.nan
    cx, cy = c[0] / 2, c[1] / 2
    r2 = c[2] + cx * cx + cy * cy
    return cx, cy, math.sqrt(r2) if r2 > 0 else np.nan
