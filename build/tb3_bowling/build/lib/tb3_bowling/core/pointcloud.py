"""Point-cloud perception from a depth camera, in the style of EECS 106A HW5.

Pipeline (no ROS, numpy + OpenCV only):
  1. depth image -> 3D points in base_footprint (camera intrinsics + mount pose)
  2. RANSAC plane fit for the floor, then a least-squares refit on the inliers
     (same idea as HW5's fit_plane_ransac / fit_plane_ls)
  3. re-express points relative to the fitted floor: this also corrects a wrong
     camera pitch or height, which is the biggest sim-to-real error for the
     colour pipeline
  4. remove the floor, cluster what's left (2D occupancy grid + connected components)
  5. classify clusters by shape:
       ball : height ~ 2R, round; centre from a fixed-radius sphere fit
       pin  : tall (13-26 cm) and narrow; position = foot of the visible surface
              pushed back by the pin radius
Output is the same `Detections` as the colour detector, so the planner and
ROS nodes don't change.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
import cv2

from .perception import Detections


@dataclass
class CloudParams:
    fx: float = 212.0
    fy: float = 212.0
    cx: float = 211.5
    cy: float = 119.5
    cam_x: float = 0.0515
    cam_y: float = 0.0
    cam_z: float = 0.095
    cam_pitch_deg: float = -8.12     # positive = down; real mount is 8.12 deg up
    stride: int = 2                  # use every n-th pixel
    max_range: float = 2.6
    # floor RANSAC (HW5 uses 1 cm and a few hundred iterations)
    plane_threshold: float = 0.012
    plane_iterations: int = 200
    plane_max_tilt_deg: float = 25.0  # only accept near-horizontal planes
    # objects
    min_height: float = 0.015        # above the floor
    max_height: float = 0.45
    cell: float = 0.02               # clustering grid (m)
    min_points: int = 12
    ball_radius: float = 0.05
    ball_radius_tol: float = 0.015   # free sphere fit must give R within this
    pin_height_range: tuple = (0.12, 0.27)
    pin_radius: float = 0.03
    pin_max_width: float = 0.11
    seed: int = 106


# ----------------------------------------------------------------- geometry
def fit_plane_ls(points):
    """Orthogonal least-squares plane: unit normal n and offset d with n.p + d = 0."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    n = vt[-1]
    return n, -float(n @ c)


def plane_distances(points, n, d):
    return np.abs(points @ n + d)


def fit_plane_ransac(points, threshold, iterations, rng, up=np.array([0, 0, 1.0]), max_tilt_deg=25.0):
    """RANSAC on 3-point samples, keep the plane with most inliers that is close
    to horizontal, then refit with least squares on its inliers."""
    best_n, best_d, best_cnt = None, None, -1
    cos_tilt = math.cos(math.radians(max_tilt_deg))
    N = len(points)
    if N < 3:
        return None
    for _ in range(iterations):
        a, b, c = points[rng.choice(N, 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if abs(n @ up) < cos_tilt:
            continue
        d = -float(n @ a)
        cnt = int((plane_distances(points, n, d) < threshold).sum())
        if cnt > best_cnt:
            best_n, best_d, best_cnt = n, d, cnt
    if best_n is None:
        return None
    inl = plane_distances(points, best_n, best_d) < threshold
    n, d = fit_plane_ls(points[inl])
    if n @ up < 0:
        n, d = -n, -d
    inl = plane_distances(points, n, d) < threshold
    return n, d, inl


def fit_sphere_fixed_radius(points, R, c0, iters=15):
    """Gauss-Newton fit of a sphere of known radius (we only see the front half)."""
    c = c0.astype(float).copy()
    for _ in range(iters):
        v = points - c
        r = np.linalg.norm(v, axis=1) + 1e-9
        res = r - R
        J = -v / r[:, None]
        dc, *_ = np.linalg.lstsq(J, -res, rcond=None)
        c += dc
        if np.linalg.norm(dc) < 1e-5:
            break
    rms = float(np.sqrt(np.mean((np.linalg.norm(points - c, axis=1) - R) ** 2)))
    return c, rms


def fit_sphere_free(points):
    """Algebraic sphere fit (centre and radius), used to check the ball's size."""
    A = np.c_[2 * points, np.ones(len(points))]
    b = (points ** 2).sum(axis=1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]
    r = math.sqrt(max(1e-9, x[3] + c @ c))
    return c, r


# ----------------------------------------------------------------- detector
class CloudDetector:
    def __init__(self, p: CloudParams):
        self.p = p
        self.rng = np.random.default_rng(p.seed)
        self.last = {}
        th = math.radians(p.cam_pitch_deg)
        R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        R_pitch = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        self.R = R_pitch @ R_opt
        self.t = np.array([p.cam_x, p.cam_y, p.cam_z])

    def set_intrinsics(self, fx, fy, cx, cy):
        self.p.fx, self.p.fy, self.p.cx, self.p.cy = fx, fy, cx, cy

    def depth_to_points(self, depth):
        p, s = self.p, self.p.stride
        z = depth[::s, ::s]
        v, u = np.mgrid[0:depth.shape[0]:s, 0:depth.shape[1]:s]
        m = (z > 0) & np.isfinite(z) & (z < p.max_range)
        z, u, v = z[m], u[m], v[m]
        P = np.stack([(u - p.cx) * z / p.fx, (v - p.cy) * z / p.fy, z], axis=1)
        return P @ self.R.T + self.t

    def detect(self, depth) -> Detections:
        p = self.p
        out = Detections()
        pts = self.depth_to_points(depth)
        self.last = dict(points=pts)
        if len(pts) < 200:
            return out
        # 1) floor
        sample = pts if len(pts) < 6000 else pts[self.rng.choice(len(pts), 6000, replace=False)]
        fit = fit_plane_ransac(sample, p.plane_threshold, p.plane_iterations, self.rng,
                               max_tilt_deg=p.plane_max_tilt_deg)
        if fit is None:
            return out
        n, d, _ = fit
        # 2) floor-aligned frame: rotate n onto +z, shift so the floor is z = 0
        h = pts @ n + d
        ez = n
        ex = np.array([1.0, 0, 0]) - n[0] * n
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)
        foot = pts - h[:, None] * n                       # projection onto the floor
        xy = np.stack([foot @ ex, foot @ ey], axis=1)
        # floor-frame origin: projection of the base_footprint origin
        o = -d * n
        o2 = np.array([o @ ex, o @ ey])
        xy -= o2
        self.last.update(normal=n, offset=d, cam_height=float(self.t @ n + d),
                         pitch_est_deg=p.cam_pitch_deg - float(math.degrees(math.atan2(n[0], n[2]))))
        obj = (h > p.min_height) & (h < p.max_height)
        if obj.sum() < p.min_points:
            return out
        oxy, oh, opts = xy[obj], h[obj], pts[obj]
        # 3) cluster on a 2D grid
        lo = oxy.min(axis=0) - p.cell
        ij = np.floor((oxy - lo) / p.cell).astype(int)
        H, W = ij.max(axis=0) + 2
        grid = np.zeros((H, W), np.uint8)
        grid[ij[:, 0], ij[:, 1]] = 255
        n_lab, lab = cv2.connectedComponents(grid, connectivity=8)
        labels = lab[ij[:, 0], ij[:, 1]]
        clusters = []
        for k in range(1, n_lab):
            m = labels == k
            if m.sum() < p.min_points:
                continue
            cxy, ch, cp = oxy[m], oh[m], opts[m]
            top = float(np.percentile(ch, 97))
            ext = cxy.max(axis=0) - cxy.min(axis=0)
            width = float(max(ext))
            rng_ = float(np.linalg.norm(cxy.mean(axis=0)))
            kind = None
            info = dict(top=top, width=width, n=int(m.sum()), range=rng_)
            # 4) classify
            # the ball's outline is 2R wide from any side; a pin's belly is about as
            # tall but much narrower, and looks round when its neck is hidden/cut off
            if abs(top - 2 * p.ball_radius) < 0.035 and 1.4 * p.ball_radius < width < 2 * p.ball_radius + 0.06:
                # sphere fit in the floor frame (z = height)
                P3 = np.c_[cxy, ch]
                dirn = cxy.mean(axis=0) / (np.linalg.norm(cxy.mean(axis=0)) + 1e-9)
                c0 = np.r_[cxy.mean(axis=0) + 0.6 * p.ball_radius * dirn, p.ball_radius]
                c, rms = fit_sphere_fixed_radius(P3, p.ball_radius, c0)
                _, r_free = fit_sphere_free(P3) if len(P3) >= 20 else (None, p.ball_radius)
                info.update(r_free=r_free, rms=rms)
                if rms < 0.012 and abs(r_free - p.ball_radius) < p.ball_radius_tol:
                    kind = "ball"
                    cand = (float(c[0]), float(c[1]))
                    if out.ball is None or rng_ < math.hypot(*out.ball):
                        out.ball = cand
            elif p.pin_height_range[0] <= top <= p.pin_height_range[1]:
                kind = "pin"
                for q in self._split_pins(cxy, ch):
                    out.pins.append(q)
            clusters.append((kind, info, cxy))
        self.last["clusters"] = clusters
        return out

    def _split_pins(self, cxy, ch):
        """One or several pins in a cluster. Pins seen from the front only show
        their near surface, so push each estimate back by the pin radius."""
        p = self.p
        res = []
        ext = cxy.max(axis=0) - cxy.min(axis=0)
        groups = [cxy]
        if max(ext) > p.pin_max_width:
            # finer grid, no merge across the gaps between pins
            c2 = 0.01
            lo = cxy.min(axis=0) - c2
            ij = np.floor((cxy - lo) / c2).astype(int)
            H, W = ij.max(axis=0) + 2
            g = np.zeros((H, W), np.uint8)
            g[ij[:, 0], ij[:, 1]] = 255
            n2, lab = cv2.connectedComponents(g, connectivity=8)
            l2 = lab[ij[:, 0], ij[:, 1]]
            groups = [cxy[l2 == k] for k in range(1, n2) if (l2 == k).sum() >= 4]
        for gxy in groups:
            c = np.median(gxy, axis=0)
            dirn = c / (np.linalg.norm(c) + 1e-9)
            q = c + p.pin_radius * dirn
            res.append((float(q[0]), float(q[1])))
        return res

    def debug_image(self, depth, det: Detections):
        z = np.clip(depth / self.p.max_range, 0, 1)
        img = cv2.applyColorMap((z * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        img[depth == 0] = 0
        # top-down inset: floor-frame clusters
        S, scale = 240, 80.0                  # px, px per metre
        top = np.full((S, S, 3), 30, np.uint8)
        for kind, info, cxy in self.last.get("clusters", []):
            col = (255, 200, 0) if kind == "ball" else (60, 60, 255) if kind == "pin" else (160, 160, 160)
            for x, y in cxy[:: max(1, len(cxy) // 300)]:
                u, v = int(S / 2 - y * scale), int(S - 8 - x * scale)
                if 0 <= u < S and 0 <= v < S:
                    top[v, u] = col
        if det.ball:
            cv2.circle(top, (int(S / 2 - det.ball[1] * scale), int(S - 8 - det.ball[0] * scale)), 5, (0, 255, 255), 1)
        for (x, y) in det.pins:
            cv2.drawMarker(top, (int(S / 2 - y * scale), int(S - 8 - x * scale)), (0, 0, 255), cv2.MARKER_TRIANGLE_UP, 7, 1)
        img = cv2.resize(img, (img.shape[1] * 480 // img.shape[0], 480))
        img[480 - S:, img.shape[1] - S:] = top
        txt = f"floor fit: cam h={self.last.get('cam_height', 0):.3f} m pitch={self.last.get('pitch_est_deg', 0):.1f} deg"
        cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return img
