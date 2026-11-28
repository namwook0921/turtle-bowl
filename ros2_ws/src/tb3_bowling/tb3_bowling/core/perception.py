"""Ball and pin detection from a single RGB camera, located on the floor plane.

Pure numpy/OpenCV, no ROS. Works on MuJoCo renders and on the real Pi camera;
only the parameters in `PerceptionParams` change (see config/real.yaml).

Pipeline
  ball : HSV threshold -> largest round blob -> ray through blob centre
         intersected with the plane z = ball_radius
  pins : "white" threshold (low saturation, high value) -> connected blobs
         taller than wide -> ray through each blob's bottom-centre intersected
         with z = 0 (the pin's foot). Merged blobs of several pins still give a
         usable foot point; the nearest one is taken as the head pin.

Frames: results are in base_footprint (x forward, y left, z up, origin on the
floor under the wheel axle).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
import cv2


@dataclass
class PerceptionParams:
    # intrinsics (overwritten from CameraInfo)
    fx: float = 528.0
    fy: float = 528.0
    cx: float = 319.5
    cy: float = 239.5
    # extrinsics: camera optical centre in base_footprint, pitch down (deg)
    cam_x: float = 0.058
    cam_y: float = 0.0
    cam_z: float = 0.095
    cam_pitch_deg: float = -8.12     # positive = down; real mount is 8.12 deg up
    # ball. RETUNE ON REAL CAMERA: hue/sat/val of your ball under lab lighting.
    ball_radius: float = 0.05
    ball_hsv_lo: tuple = (100, 120, 40)    # OpenCV hue 0-180; sim ball is blue
    ball_hsv_hi: tuple = (130, 255, 255)
    ball_min_area: int = 60
    ball_min_circularity: float = 0.55
    # pins. RETUNE ON REAL CAMERA: white pins vs. your floor/walls.
    pin_s_max: int = 50
    pin_v_min: int = 110
    pin_min_area: int = 40
    pin_min_aspect: float = 1.2            # blob height / (width/2): rejects flat glare
    max_range: float = 3.0                 # ignore detections further than this (m)


@dataclass
class Detections:
    ball: tuple | None = None              # (x, y) of ball centre in base_footprint
    ball_px: tuple | None = None           # (u, v, r_px)
    pins: list = field(default_factory=list)   # [(x, y)] pin feet in base_footprint
    pins_px: list = field(default_factory=list)


class Detector:
    def __init__(self, p: PerceptionParams):
        self.p = p
        self._update_rot()

    def set_intrinsics(self, fx, fy, cx, cy):
        self.p.fx, self.p.fy, self.p.cx, self.p.cy = fx, fy, cx, cy

    def _update_rot(self):
        th = math.radians(self.p.cam_pitch_deg)
        # optical (x right, y down, z fwd) -> base (x fwd, y left, z up), then pitch down
        R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        R_pitch = np.array([[math.cos(th), 0, math.sin(th)],
                            [0, 1, 0],
                            [-math.sin(th), 0, math.cos(th)]])
        self.R = R_pitch @ R_opt

    def pixel_to_plane(self, u, v, z_plane):
        """Intersect the ray through pixel (u, v) with the horizontal plane z = z_plane."""
        p = self.p
        d = self.R @ np.array([(u - p.cx) / p.fx, (v - p.cy) / p.fy, 1.0])
        c = np.array([p.cam_x, p.cam_y, p.cam_z])
        if d[2] >= -1e-6 and z_plane < c[2]:
            return None                      # ray points at or above the horizon
        t = (z_plane - c[2]) / d[2]
        if t <= 0:
            return None
        q = c + t * d
        if math.hypot(q[0], q[1]) > p.max_range:
            return None
        return float(q[0]), float(q[1])

    def detect(self, rgb: np.ndarray) -> Detections:
        p = self.p
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        k = np.ones((3, 3), np.uint8)
        out = Detections()

        # ---- ball
        m = cv2.inRange(hsv, np.array(p.ball_hsv_lo), np.array(p.ball_hsv_hi))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            a = cv2.contourArea(c)
            if a < p.ball_min_area:
                continue
            per = cv2.arcLength(c, True)
            circ = 4 * math.pi * a / (per * per + 1e-9)
            if circ < p.ball_min_circularity:
                continue
            if best is None or a > best[0]:
                best = (a, c)
        if best is not None:
            (u, v), r = cv2.minEnclosingCircle(best[1])
            # a ball cut off by the image edge still has a correct centre column;
            # use the blob's moments for the centre when it is fully visible
            M = cv2.moments(best[1])
            if M["m00"] > 0 and r > 3:
                u, v = M["m10"] / M["m00"], M["m01"] / M["m00"]
            xy = self.pixel_to_plane(u, v, p.ball_radius)
            if xy is not None:
                out.ball, out.ball_px = xy, (float(u), float(v), float(r))

        # ---- pins
        s, val = hsv[..., 1], hsv[..., 2]
        pm = ((s <= p.pin_s_max) & (val >= p.pin_v_min)).astype(np.uint8) * 255
        pm = cv2.morphologyEx(pm, cv2.MORPH_OPEN, k)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(pm)
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a < p.pin_min_area or h < 8 or h < p.pin_min_aspect * w / 2:
                continue
            if y + h >= rgb.shape[0] - 1:
                continue                     # foot cut off by the image edge
            # foot points: split wide (merged) blobs into pin-width columns
            n_sub = max(1, int(round(w / max(4.0, h / 3.2))))
            for j in range(n_sub):
                x0, x1 = x + j * w // n_sub, x + (j + 1) * w // n_sub
                cols = lab[y:y + h, x0:x1] == i
                rows = np.where(cols.any(axis=1))[0]
                if len(rows) == 0:
                    continue
                vb = y + rows.max()
                ub = (x0 + x1) / 2
                xy = self.pixel_to_plane(ub, vb + 0.5, 0.0)
                if xy is not None:
                    out.pins.append(xy)
                    out.pins_px.append((float(ub), float(vb)))
        return out

    def debug_image(self, rgb, det: Detections):
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        if det.ball_px:
            u, v, r = det.ball_px
            cv2.circle(img, (int(u), int(v)), int(max(r, 3)), (0, 255, 255), 2)
            cv2.putText(img, f"ball {det.ball[0]:.2f},{det.ball[1]:.2f}", (int(u) + 5, int(v) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        for (u, v) in det.pins_px:
            cv2.drawMarker(img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_TRIANGLE_UP, 10, 2)
        return img
