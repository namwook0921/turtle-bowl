"""Solid red pins (e.g. red plastic cups) from the low RGB webcam. No ROS, no depth.

Why not floor ranging: with the lens ~5 cm above the floor, a 1 deg tilt error moves a
1 m floor-ray estimate by tens of cm. Instead each pin is ranged from its KNOWN HEIGHT:

    rho = H / (tan(e_top) - tan(e_foot))

e_top / e_foot are the elevation angles of the pin's top and foot in the same image
column. A pitch error shifts both by the same amount, so rho barely changes.

Per image column, the LOWEST red run belongs to the nearest pin in that column: its foot
is lowest (floor below the lens) and, as long as the lens is below the pin tops, its top
is highest too, so pins behind it are nested inside the run and do not corrupt it.
Columns are then grouped into pins by range, and groups wider than one pin are split by
the expected pixel width.

Knob mode (knob_height > 0, the printed pins of cad/pins): the pin is a cone body with a narrow
knob on top, all red. Only the knob columns reach the full height, and they are the only
columns that are always measured right: beside the knob, pins standing behind can show above
the rim and stretch the red run. So each pin is found by its knob (a narrow bump in the run's
top edge) and ranged from the knob columns with the full height.

Rejections: columns whose run touches the image border (cannot measure), columns where
the ball sits right under the red run (the ball hides the foot), and pins whose foot is
not on the floor at the distance the height implies (red things on chairs, bags, walls).

Positions are in base_footprint (x forward, y left, metres), pin axis (not its face).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class RedPinParams:
    pin_height: float = 0.0646         # foot to the very top (knob top if there is a knob) (m)
    pin_width: float = 0.0204          # widest diameter (m)
    knob_height: float = 0.0082        # knob above the rim; 0 = plain cylinder/cup, no knob
    knob_width: float = 0.0095         # knob diameter
    foot_width: float = 0.0136         # foot diameter
    # red wraps around hue 0/180. Measured on a lab photo: pins H -5..+7, orange cart H 10..19
    hsv: list = field(default_factory=lambda: [[0, 100, 50, 7, 255, 255], [172, 100, 50, 180, 255, 255]])
    min_px_height: int = 6             # a column's red run must be at least this tall
    gap_rows: int = 3                  # allowed gap inside a run (glare, printed text)
    foot_tol_deg: float = 4.0          # foot elevation vs the one the height-range implies
    group_tol: float = 0.06            # relative range jump that starts a new pin
    bridge_cols: int = 3               # bridge this many invalid columns inside a pin (glare stripes)
    min_width_frac: float = 0.3        # drop slivers narrower than this x expected width
    min_width_px: float = 6.0          # ...and narrower than this (at 640 px wide; scaled to the image):
                                       # blur leaks red into narrow gaps between pins
    max_range: float = 3.0


@dataclass
class Pin:
    x: float
    y: float
    range: float
    bearing: float
    u: float                           # centre column (undistorted px)
    v_foot: float
    v_top: float
    width_px: float
    n_cols: int
    how: str = "foot"

    def as_dict(self):
        return dict(x=self.x, y=self.y, range=self.range, bearing=self.bearing, u=self.u, v=self.v_foot,
                    size_px=self.v_foot - self.v_top, how=self.how, band_v=self.v_top,
                    width_px=self.width_px)


class RedPinDetector:
    """K: 3x3 intrinsics of the (undistorted) image. R: optical -> base_footprint rotation.
    t: lens position in base_footprint. Use the same R, t as vision.Vision."""

    def __init__(self, p: RedPinParams, K, R, t):
        self.p = p
        self.K = np.asarray(K, float)
        self.R = np.asarray(R, float)
        self.t = np.asarray(t, float)

    # ------------------------------------------------------------------ geometry
    def _rays(self, u, v):
        K = self.K
        d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=float)], 0)
        return self.R @ d                                    # 3 x N, base_footprint

    @staticmethod
    def _tan_elev(d):
        return d[2] / np.hypot(d[0], d[1])

    # ------------------------------------------------------------------ mask
    def mask(self, hsv):
        m = np.zeros(hsv.shape[:2], np.uint8)
        for h0, s0, v0, h1, s1, v1 in self.p.hsv:
            m |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
        # odd (symmetric) kernel only: OpenCV does not mirror even kernels between erode and
        # dilate, so a 2x2 open shifts the mask by a pixel and every range comes out short
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # close narrow vertical glare stripes on the cups (horizontal kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
        return m

    def redness(self, hsv, bgr=None):
        """Continuous edge signal. R - max(G, B) is linear in how much of a pixel the pin covers
        (saturation is not), so its half-level crossing is the true edge for any blur width."""
        if bgr is not None:
            b = bgr.astype(np.int16)
            return np.maximum(b[..., 2] - np.maximum(b[..., 1], b[..., 0]), 0).astype(np.float32)
        h = hsv[..., 0]
        hue = np.zeros(h.shape, bool)
        for h0, s0, v0, h1, s1, v1 in self.p.hsv:
            hue |= (h >= h0) & (h <= h1) & (hsv[..., 2] >= v0)
        return np.where(hue, hsv[..., 1], 0).astype(np.float32)

    @staticmethod
    def _edges(col, tp, b):
        """Sub-pixel top/bottom edges of a run [tp, b] in one column: where the redness crosses
        half the run's interior level (pixel centres are integers). A thresholded mask grows
        with blur and with how low the threshold is; the half-level crossing does not."""
        n = len(col)
        lo, hi = tp + (b - tp) // 4, b - (b - tp) // 4 + 1
        L = float(np.median(col[lo:hi])) if hi > lo else float(col[tp:b + 1].max())
        # background level just outside each end (carpet below, whatever is above)
        bg_t = float(np.median(col[max(0, tp - 6):max(0, tp - 2)])) if tp >= 3 else 0.0
        bg_b = float(np.median(col[min(n, b + 3):min(n, b + 7)])) if b + 3 < n else 0.0
        half_t, half_b = 0.5 * (L + bg_t), 0.5 * (L + bg_b)

        def cross(v0, step, half):
            # walk from inside (v0) outward until redness drops below half
            v = v0
            for _ in range(6):
                w = v + step
                if w < 0 or w >= n:
                    return v + 0.5 * step
                if col[w] < half:
                    a, c = col[v], col[w]
                    f = (a - half) / max(a - c, 1e-6)
                    return v + step * min(max(f, 0.0), 1.0)
                v = w
            return v0 + 0.5 * step
        inner_t = tp if col[tp] >= half_t else min(tp + 1, b)
        inner_b = b if col[b] >= half_b else max(b - 1, tp)
        return cross(inner_t, -1, half_t), cross(inner_b, +1, half_b)

    # ------------------------------------------------------------------ main
    def detect(self, hsv, ball_mask=None, bgr=None):
        """Returns (pins sorted by range, red mask, per-column debug dict). Pass the BGR image too
        for the most accurate (blur-independent) edges."""
        p = self.p
        H, W = hsv.shape[:2]
        m = self.mask(hsv) > 0
        red = self.redness(hsv, bgr)
        near_ball = None
        if ball_mask is not None and ball_mask.any():
            near_ball = cv2.dilate(ball_mask, np.ones((5, 5), np.uint8)) > 0     # blur margin
        cols = np.nonzero(m.any(0))[0]
        top = np.full(W, np.nan)
        bot = np.full(W, np.nan)
        for c in cols:
            rows = np.nonzero(m[:, c])[0]
            # lowest run, allowing small gaps
            b = rows[-1]
            k = len(rows) - 1
            while k > 0 and rows[k] - rows[k - 1] <= p.gap_rows + 1:
                k -= 1
            tp = rows[k]
            if b - tp + 1 < p.min_px_height:
                continue
            if tp <= 0 or b >= H - 1:
                continue                                      # cut off by the image border
            if near_ball is not None and near_ball[min(H - 1, b + 1):min(H, b + 7), c].any():
                continue                                      # the ball hides this column's foot
            top[c], bot[c] = self._edges(red[:, c], tp, b)
        ok = np.isfinite(top)
        rng = np.full(W, np.nan)
        e_foot = np.full(W, np.nan)
        knob = np.zeros(W, bool)
        if ok.any() and p.knob_height > 0:
            knob = self._knob_columns(top, bot)
            ok &= knob                                         # only knob columns are ranged
        if ok.any():
            u = np.nonzero(ok)[0].astype(float)
            dt = self._rays(u, top[ok])
            db = self._rays(u, bot[ok])
            den = self._tan_elev(dt) - self._tan_elev(db)
            r = np.where(den > 1e-4, p.pin_height / np.maximum(den, 1e-4), np.nan)
            # the foot must be on the floor at that range (rejects red things off the floor)
            ef = np.arctan(self._tan_elev(db))
            ep = np.arctan2(-self.t[2], r)
            good = np.isfinite(r) & (np.abs(ef - ep) < math.radians(p.foot_tol_deg)) & (r < p.max_range) & (r > 0.05)
            rng[ok] = np.where(good, r, np.nan)
            e_foot[ok] = ef
        pins = self._group_knobs(rng, top, bot) if p.knob_height > 0 else self._group(rng, top, bot)
        pins.sort(key=lambda q: q.range)
        return pins, m.astype(np.uint8) * 255, dict(range=rng, top=top, bot=bot, knob=knob)

    # ------------------------------------------------------------------ knobs
    def _knob_columns(self, top, bot):
        """Columns whose top edge stands up out of the rim line around them by about the knob's
        height: the knob of the nearest pin in that column. Sizes in pixels come from a coarse
        range taken from the body height (rim columns) at each column."""
        p = self.p
        f = 0.5 * (self.K[0, 0] + self.K[1, 1])
        W = len(top)
        valid = np.isfinite(top)
        idx = np.nonzero(valid)[0]
        if len(idx) == 0:
            return np.zeros(W, bool)
        u = idx.astype(float)
        den = self._tan_elev(self._rays(u, top[idx])) - self._tan_elev(self._rays(u, bot[idx]))
        r_knob = np.full(W, np.nan)       # range IF this column is a knob column (sizes the test)
        r_knob[idx] = np.where(den > 1e-4, p.pin_height / np.maximum(den, 1e-4), np.nan)
        knob = np.zeros(W, bool)
        for c in idx:
            r = r_knob[c]
            if not np.isfinite(r) or r <= 0.05:
                continue
            kw = 0.5 * p.knob_width * f / r                  # knob half width (px)
            pw = 0.5 * p.pin_width * f / r                   # rim half width (px)
            # the knob stands above its own rim. In a dense rack another pin's rim can sit almost
            # level with it on one side, so: a clear drop on at least one side (the LOWEST top
            # edge within a pin's width), and on the other side nothing higher than the knob
            rises = []
            for sgn in (-1, 1):
                ks = [c + sgn * k for k in range(int(kw + 0.5) + 1, int(math.ceil(pw + 1.5)) + 1)]
                vals = [top[k] for k in ks if 0 <= k < W and valid[k]]
                if vals:
                    rises.append(max(vals) - top[c])         # larger row = lower in the image
            if not rises:
                continue
            need = max(0.7, 0.25 * p.knob_height * f / r)    # a quarter of the knob's expected height in px
            if max(rises) >= need and min(rises) >= 0.15:
                knob[c] = True
        return knob

    def _group_knobs(self, rng, top, bot):
        """One pin per run of knob columns (allowing one missing column inside a run)."""
        p = self.p
        f = 0.5 * (self.K[0, 0] + self.K[1, 1])
        W = len(rng)
        runs, cur, last = [], [], -9
        for c in range(W):
            if not np.isfinite(rng[c]):
                continue
            jump = bool(cur) and abs(rng[c] - float(np.median(rng[cur]))) > 0.08 * rng[c] + 0.01
            if cur and (c - last > 2 or jump):              # more than one missing column, or another depth
                runs.append(cur)
                cur = []
            cur.append(c)
            last = c
        if cur:
            runs.append(cur)
        pins = []
        for g in runs:
            g = np.array(g)
            rho = float(np.median(rng[g]))
            kw_px = p.knob_width * f / rho
            if len(g) < max(2, 0.4 * kw_px) or len(g) > 2.5 * kw_px + 2:
                continue                                      # too narrow (noise) or too wide (not a knob)
            uc = float(g.mean())
            vf = float(np.median(bot[g]))
            vt = float(np.median(top[g]))
            d = self._rays(np.array([uc]), np.array([vf]))[:, 0]
            az = math.atan2(d[1], d[0])
            ax = rho + 0.25 * (p.knob_width + p.foot_width)  # near faces of knob and foot -> pin axis
            x = self.t[0] + ax * math.cos(az)
            y = self.t[1] + ax * math.sin(az)
            pins.append(Pin(float(x), float(y), float(math.hypot(x, y)), float(math.atan2(y, x)),
                            uc, vf, vt, float(p.pin_width * f / rho), int(len(g)), how="foot"))
        # one pin per knob: drop near-duplicates (a knob split by a glare column)
        keep = []
        for q in sorted(pins, key=lambda q: q.range):
            if all(math.hypot(q.x - k.x, q.y - k.y) > 0.6 * p.pin_width for k in keep):
                keep.append(q)
        return keep

    # ------------------------------------------------------------------ grouping
    def _group(self, rng, top, bot):
        p = self.p
        f = 0.5 * (self.K[0, 0] + self.K[1, 1])
        W = len(rng)
        groups, cur, gap = [], [], 0
        for c in range(W):
            r = rng[c]
            if not np.isfinite(r):
                gap += 1
                if gap > p.bridge_cols and cur:
                    groups.append(cur)
                    cur = []
                continue
            if cur:
                ref = np.median([rng[k] for k in cur[-3:]])
                if abs(r - ref) > p.group_tol * ref + 0.01 or gap > p.bridge_cols:
                    groups.append(cur)
                    cur = []
            cur.append(c)
            gap = 0
        if cur:
            groups.append(cur)

        pins = []
        for g in groups:
            g = np.array(g)
            r0 = float(np.median(rng[g]))
            w_exp = f * p.pin_width / r0                     # expected pixel width at that range
            span = g[-1] - g[0] + 1
            n = max(1, int(round(span / w_exp))) if span > 1.5 * w_exp else 1
            edges = np.linspace(g[0], g[-1] + 1, n + 1)
            for a, b in zip(edges[:-1], edges[1:]):
                sub = g[(g >= a) & (g < b)]
                if len(sub) == 0 or (b - a) < max(p.min_width_frac * w_exp, p.min_width_px * W / 640.0):
                    continue
                inner = sub[len(sub) // 5: len(sub) - len(sub) // 5] if len(sub) >= 5 else sub
                rho = float(np.median(rng[inner]))
                uc = 0.5 * (a + b - 1)
                vf = float(np.median(bot[inner]))
                vt = float(np.median(top[inner]))
                d = self._rays(np.array([uc]), np.array([vf]))[:, 0]
                az = math.atan2(d[1], d[0])
                ax = rho + 0.5 * p.pin_width                 # near face -> pin axis
                x = self.t[0] + ax * math.cos(az)
                y = self.t[1] + ax * math.sin(az)
                pins.append(Pin(float(x), float(y), float(math.hypot(x, y)), float(math.atan2(y, x)),
                                float(uc), vf, vt, float(b - a), int(len(sub))))
        return pins


def red_blocks(det: RedPinDetector, hsv, hsv_ranges, min_area=15, foot_tol_deg=8.0, max_n=5):
    """COARSE red: whole blobs of red (a rack far away, pins merged), with a lower threshold than
    the pin detector. For each blob: bearing from its centre column, rough range from its height
    (every pin is the same height, so a clump of pins still is pin_height tall), position. Used
    to drive toward the pins before they can be measured one by one. Blobs that do not stand on
    the floor at that range (bags, chairs) are dropped with a loose check.
    Returns [dict(x, y, range, bearing, area, u, v)] sorted by area, largest first."""
    p = det.p
    H, W = hsv.shape[:2]
    m = np.zeros((H, W), np.uint8)
    for h0, s0, v0, h1, s1, v1 in hsv_ranges:
        m |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))      # merge the pins of a rack
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x0, y0, w, h, area = st[i]
        if area < min_area or h < 3:
            continue
        uc = x0 + 0.5 * (w - 1)
        top, bot = y0 - 0.5, y0 + h - 0.5
        db = det._rays(np.array([uc]), np.array([bot]))[:, 0]
        az = math.atan2(db[1], db[0])
        rng = None
        if y0 > 0 and y0 + h < H:                       # top and foot both in the image
            dt = det._rays(np.array([uc]), np.array([top]))[:, 0]
            den = det._tan_elev(dt) - det._tan_elev(db)
            if den > 1e-4:
                r = p.pin_height / den
                ef = math.atan(det._tan_elev(db))
                if abs(ef - math.atan2(-det.t[2], r)) < math.radians(foot_tol_deg) and 0.15 < r < 4.0:
                    rng = r
        if rng is None:
            continue
        ax = rng + 0.5 * p.pin_width
        x, y = det.t[0] + ax * math.cos(az), det.t[1] + ax * math.sin(az)
        out.append(dict(x=float(x), y=float(y), range=float(math.hypot(x, y)), bearing=float(math.atan2(y, x)),
                        area=int(area), u=float(uc), v=float(bot)))
    out.sort(key=lambda b: -b["area"])
    return out[:max_n]


def pick_target(pins, ball_xy=None):
    """The pin the ball should be sent at: the front pin of the rack as seen from the ball
    (nearest to the ball). Without a ball, the pin nearest the robot. pins: objects with .x .y
    or dicts with 'x' 'y'. Returns the chosen element or None."""
    if not pins:
        return None
    xy = lambda q: (q["x"], q["y"]) if isinstance(q, dict) else (q.x, q.y)
    ref = ball_xy if ball_xy is not None else (0.0, 0.0)
    return min(pins, key=lambda q: math.dist(xy(q), ref))
