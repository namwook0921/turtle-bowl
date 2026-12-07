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

from .red_pins import RedPinDetector, RedPinParams, pick_target, red_blocks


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
    # pin_mode "band": light pins with a coloured band (sim markers/toy pins);
    # "solid": pins that are red all over (red cups), ranged from their full height (red_pins.py)
    pin_mode: str = "band"
    knob_height: float = 0.0           # solid mode: red knob above the rim (printed pins); 0 = no knob
    knob_width: float = 0.0095
    foot_width: float = 0.0136
    pin_hsv: list = field(default_factory=lambda: [[0, 100, 50, 7, 255, 255], [172, 100, 50, 180, 255, 255]])
    # coarse red blocks (a far rack, before single pins can be measured): looser than pin_hsv
    block_hsv: list = field(default_factory=lambda: [[0, 70, 40, 9, 255, 255], [168, 70, 40, 180, 255, 255]])
    block_min_area: int = 15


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

    # ------------------------------------------------------------------ camera model
    def set_camera(self, K, D, width, height):
        K = np.asarray(K, float).reshape(3, 3)
        D = np.asarray(D, float).ravel()
        if self.K is not None and np.allclose(K, self.K) and self._D is not None and np.allclose(D, self._D):
            return
        self.K, self._D = K, D
        self._maps = None
        self._red = None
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
        blocks = []
        if self.p.pin_mode == "solid":
            pins, pmask = self.detect_solid_pins(hsv, bmask, bgr)
            blocks = red_blocks(self._red, hsv, self.p.block_hsv, self.p.block_min_area)
        else:
            pins, pmask = self.detect_pins(hsv, bmask)
        head = min(pins, key=lambda p: p.range) if pins else None
        # the pin to send the ball at: the front of the rack as seen from the ball
        target = pick_target(pins, (ball.x, ball.y) if ball is not None else None)
        return dict(ball=ball, pins=pins, head=head, target=target, blocks=blocks, image=bgr, ball_mask=bmask,
                    pin_mask=pmask)

    # ------------------------------------------------------------------ solid red pins
    def detect_solid_pins(self, hsv, ball_mask, bgr=None):
        p = self.p
        if self._red is None:
            self._red = RedPinDetector(RedPinParams(pin_height=p.pin_height, pin_width=p.pin_width, hsv=p.pin_hsv,
                                                    knob_height=p.knob_height, knob_width=p.knob_width,
                                                    foot_width=p.foot_width,
                                                    foot_tol_deg=p.pin_foot_tol_deg, max_range=p.max_range),
                                       self.K, self.R, self.t)
        pins, mask, _ = self._red.detect(hsv, ball_mask, bgr)
        out = [Detection(q.x, q.y, q.range, q.bearing, q.u, q.v_foot, q.v_foot - q.v_top,
                         dict(how=q.how, band_v=q.v_top, width_px=q.width_px)) for q in pins]
        return out, mask

    # ------------------------------------------------------------------ ball
    def detect_ball(self, hsv):
        p = self.p
        # the FIRST range finds the ball (saturated colour); further ranges (e.g. the washed-out pale top)
        # only count within 1.35 ball radii of such a core, so pale background cannot merge with the ball
        h0, s0, v0, h1, s1, v1 = p.ball_hsv[0]
        mask = cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if len(p.ball_hsv) > 1:
            pale = np.zeros(hsv.shape[:2], np.uint8)
            for h0, s0, v0, h1, s1, v1 in p.ball_hsv[1:]:
                pale |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
            near = np.zeros_like(mask)
            core_cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in core_cnts:
                if cv2.contourArea(c) >= p.ball_min_area:
                    (ux, uy), r0 = cv2.minEnclosingCircle(c)
                    cv2.circle(near, (int(round(ux)), int(round(uy))), int(1.35 * r0 + 3), 255, -1)
            mask |= cv2.morphologyEx(pale & near, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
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
            # fit the ball's OUTER edge: drop outline points well inside the circle (a washed-out
            # highlight cut from the mask, a hole at the rim, something in front) and refit
            for _ in range(4):
                if not np.isfinite(r) or len(fit) < 12:
                    break
                dist = np.hypot(fit[:, 0] - cx, fit[:, 1] - cy)
                keep = dist > r - max(1.5, 0.04 * r)
                if keep.all() or keep.sum() < 12:
                    break
                fit = fit[keep]
                cx, cy, r = _circle_fit(fit)
            if not np.isfinite(r) or r < 2.5 or r > 2000:
                continue
            fill = area / (math.pi * r * r)
            if not trunc and fill < 0.55:
                continue
            score = area * (1.0 if not trunc else 0.5)
            cands.append((score, cx, cy, r, trunc, fit))
        for _, cx, cy, r, trunc, fit in sorted(cands, key=lambda c: -c[0]):
            det = self._ball_3d(cx, cy, r, trunc, fit)
            if det is not None:
                return det, mask
        return None, mask

    def _ball_3d(self, cx, cy, r, trunc, fit=None):
        p = self.p
        d, alpha = None, None
        if fit is not None and len(fit) >= 8:
            # exact for a sphere: the outline's rays form a circular cone around the ray to the
            # centre. rays . a = cos(alpha) for every outline ray -> linear least squares in
            # a / cos(alpha). (A circle fit in pixels reads the ellipse of an off-centre ball as
            # too big, i.e. too close: ~4 cm at 0.5-1 m for this low, tilted camera.)
            K = self.K
            q = np.stack([(fit[:, 0] - K[0, 2]) / K[0, 0], (fit[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(fit))], 1)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            a, *_ = np.linalg.lstsq(q, np.ones(len(q)), rcond=None)
            n = np.linalg.norm(a)
            if n > 1.0:
                # contour points are the centres of the outermost ball pixels: half a pixel inside the edge
                alpha = math.acos(1.0 / n) + 0.5 / K[0, 0]
                d = self.R @ (a / n)
        if d is None:
            d = self.ray(cx, cy)
            f = 0.5 * (self.K[0, 0] + self.K[1, 1])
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
            # a merged row of bands from several pins: split by expected band width later
            for (xa, xb) in self._split_runs(lab[y0:y0 + h, x0:x0 + w] == i, h, w):
                d = self._pin_from_band(x0 + xa, x0 + xb, y0, y0 + h, white, f, H, W)
                if d is not None:
                    out.append(d)
        out.sort(key=lambda d: d.range)
        keep = []
        for d in out:
            if all(math.hypot(d.x - k.x, d.y - k.y) > 0.6 * p.pin_width for k in keep):
                keep.append(d)
        return keep, band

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
                return None
            d = p.band_z / denom
            # the foot must be on the floor at that distance, and the band's width must agree
            e_pred = math.atan2(-p.cam_z, d)
            if abs(ef - e_pred) > math.radians(p.pin_foot_tol_deg):
                return None
            ratio = d_width / d
            if not (0.45 < ratio < 2.2):
                return None        # foot belongs to another (nearer) pin, or not a pin
            how = "foot"
        else:
            # foot below the image (very close): fall back to the band width
            if band_w_px < 10:
                return None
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
        for blk in res.get("blocks", []):           # coarse red blocks (used to drive toward far pins)
            cv2.drawMarker(img, (int(blk["u"]), int(blk["v"])), (0, 140, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
            cv2.putText(img, f"red block {blk['range']:.1f}m", (int(blk["u"]) - 40, int(blk["v"]) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 140, 255), 1)
        tg = res.get("target")
        if tg is not None:
            cv2.rectangle(img, (int(tg.u - tg.extra.get("width_px", 10) / 2) - 3, int(tg.extra.get("band_v", tg.v)) - 3),
                          (int(tg.u + tg.extra.get("width_px", 10) / 2) + 3, int(tg.v) + 3), (0, 230, 255), 2)
            cv2.putText(img, f"target {tg.range:.2f}m {math.degrees(tg.bearing):+.1f}",
                        (int(tg.u) - 50, int(tg.v) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1)
        for k, pdt in enumerate(res["pins"]):
            col = (255, 255, 255) if pdt is res["head"] else (255, 160, 0)   # white/blue: visible on red pins
            cv2.line(img, (int(pdt.u), int(pdt.v)), (int(pdt.u), int(pdt.extra.get("band_v", pdt.v))), col, 2)
            if pdt is res["head"]:
                cv2.putText(img, f"head {pdt.range:.2f}m {math.degrees(pdt.bearing):+.1f}", (int(pdt.u) - 50, int(pdt.extra.get("band_v", pdt.v)) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        return img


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
