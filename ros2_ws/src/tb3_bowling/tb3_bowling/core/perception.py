"""Ball and pin detection from a single RGB camera, located on the floor plane.

Pure numpy/OpenCV, no ROS. Works on MuJoCo renders and on the real Pi camera;
only the parameters in `PerceptionParams` change (see config/real.yaml).

Pipeline
  ball : HSV threshold -> largest round blob -> ray through blob centre
         intersected with the plane z = ball_radius
  pins : core/pins.py. White or HSV-hue mask -> blobs cut into pin-wide
         columns -> foot ray intersected with z = 0, checked against the known
         pin height -> merged per pin. Nearest pin = head pin.

Frames: results are in base_footprint (x forward, y left, z up, origin on the
floor under the wheel axle).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
import cv2
from .pins import detect_pins


@dataclass
class PerceptionParams:
    # intrinsics (overwritten from CameraInfo)
    fx: float = 528.0
    fy: float = 528.0
    cx: float = 319.5
    cy: float = 239.5
    dist: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)   # plumb_bob k1 k2 p1 p2 k3 (from CameraInfo)
    undistort: bool = False                # use `dist` for pixel rays (needs calibrated camera_info)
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
    # pins. RETUNE ON REAL CAMERA (tools/tune_pins.py).
    pin_color: str = "white"               # white: s <= pin_s_max and v >= pin_v_min | hsv: pin_hsv_lo..hi
    pin_s_max: int = 50
    pin_v_min: int = 110
    pin_hsv_lo: tuple = (0, 120, 70)       # pin_color hsv; lo hue > hi hue wraps (red: 170..10)
    pin_hsv_hi: tuple = (10, 255, 255)
    pin_height: float = 0.19               # m, floor to top of the pin; 0 disables the height check
    pin_follow_body: bool = True           # pin_color hsv: follow the light body (pin_s_max/pin_v_min) from the mark to the foot
    pin_mark_top: float = 0.0              # m, top of the masked part; 0 = pin_height (whole pin)
    pin_mark_bottom: float = 0.0           # m, bottom of the masked part; 0 = floor (whole pin)
    pin_width: float = 0.06                # m, widest diameter
    pin_base_radius: float = 0.016         # m, front edge of the base -> pin axis
    pin_height_tol: float = 0.2            # mask within this of the expected foot -> use the foot too
    pin_min_coverage: float = 0.4          # mask must cover this fraction of a pin's height
    pin_max_coverage: float = 1.6          # taller than this (wall, leg) is not a pin
    pin_max_width_frac: float = 2.5        # wider than this many pin widths (wall, box) is not a pin
    pin_pitch_search_deg: float = 4.0      # fit up to this much cam_pitch error from the pins (0 = off)
    pin_pitch_min_pins: int = 1            # separate pin blobs needed for that fit
    pin_merge_dist: float = 0.045          # m, detections closer than this are one pin
    pin_close_px: int = 2                  # vertical gap (px) closed in the mask (bands, labels)
    pin_min_area: int = 40
    pin_max_range: float = 2.5             # m
    pin_min_aspect: float = 1.2            # unused, kept so old configs still load
    max_range: float = 3.0                 # ignore ball detections further than this (m)


@dataclass
class Detections:
    ball: tuple | None = None              # (x, y) of ball centre in base_footprint
    ball_px: tuple | None = None           # (u, v, r_px)
    pins: list = field(default_factory=list)   # [(x, y)] pin feet in base_footprint
    pins_px: list = field(default_factory=list)
    head_pin: tuple | None = None          # nearest pin centre (x, y)
    pins_rejected: list = field(default_factory=list)   # (u, v, reason), debug only
    pin_mask: np.ndarray | None = None
    pitch_fix_deg: float = 0.0             # pitch correction the pins implied this frame


class Detector:
    def __init__(self, p: PerceptionParams):
        self.p = p
        self.pitch_hint = None               # rad, pitch correction learnt from earlier frames' pins
        self._update_rot()

    def set_intrinsics(self, fx, fy, cx, cy, dist=None):
        self.p.fx, self.p.fy, self.p.cx, self.p.cy = fx, fy, cx, cy
        if dist is not None and len(dist) >= 4:
            self.p.dist = tuple(float(v) for v in list(dist)[:5])

    def _K(self):
        p = self.p
        return np.array([[p.fx, 0, p.cx], [0, p.fy, p.cy], [0, 0, 1.0]])

    def _use_dist(self):
        return self.p.undistort and any(abs(v) > 0 for v in self.p.dist)

    def _normalized(self, u, v):
        p = self.p
        if self._use_dist():
            q = cv2.undistortPoints(np.array([[[u, v]]], np.float64), self._K(), np.array(p.dist, float))
            return float(q[0, 0, 0]), float(q[0, 0, 1])
        return (u - p.cx) / p.fx, (v - p.cy) / p.fy

    def project(self, x, y, z):
        """base_footprint point -> pixel (u, v), or None if behind the camera."""
        p = self.p
        q = self.R.T @ (np.array([x, y, z], float) - np.array([p.cam_x, p.cam_y, p.cam_z]))
        if q[2] <= 1e-6:
            return None
        if self._use_dist():
            uv, _ = cv2.projectPoints(q.reshape(1, 1, 3), np.zeros(3), np.zeros(3), self._K(),
                                      np.array(p.dist, float))
            return float(uv[0, 0, 0]), float(uv[0, 0, 1])
        return p.cx + p.fx * q[0] / q[2], p.cy + p.fy * q[1] / q[2]

    def _update_rot(self):
        th = math.radians(self.p.cam_pitch_deg)
        # optical (x right, y down, z fwd) -> base (x fwd, y left, z up), then pitch down
        R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        R_pitch = np.array([[math.cos(th), 0, math.sin(th)],
                            [0, 1, 0],
                            [-math.sin(th), 0, math.cos(th)]])
        self.R = R_pitch @ R_opt

    def pixel_to_plane(self, u, v, z_plane, max_range=None):
        """Intersect the ray through pixel (u, v) with the horizontal plane z = z_plane."""
        p = self.p
        xn, yn = self._normalized(u, v)
        d = self.R @ np.array([xn, yn, 1.0])
        c = np.array([p.cam_x, p.cam_y, p.cam_z])
        if d[2] >= -1e-6 and z_plane < c[2]:
            return None                      # ray points at or above the horizon
        t = (z_plane - c[2]) / d[2]
        if t <= 0:
            return None
        q = c + t * d
        if math.hypot(q[0], q[1]) > (p.max_range if max_range is None else max_range):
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
        out.pins, out.pins_px, out.pins_rejected, out.pin_mask, out.pitch_fix_deg = \
            detect_pins(self, hsv, out.ball_px)
        out.head_pin = out.pins[0] if out.pins else None
        return out

    def debug_image(self, rgb, det: Detections):
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        if det.ball_px:
            u, v, r = det.ball_px
            cv2.circle(img, (int(u), int(v)), int(max(r, 3)), (0, 255, 255), 2)
            cv2.putText(img, f"ball {det.ball[0]:.2f},{det.ball[1]:.2f}", (int(u) + 5, int(v) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        if det.pin_mask is not None:            # pin mask tinted magenta
            m = det.pin_mask > 0
            img[m] = (0.5 * img[m] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
        for (u, v, why) in det.pins_rejected[:40]:
            cv2.drawMarker(img, (int(u), int(v)), (128, 128, 128), cv2.MARKER_TILTED_CROSS, 6, 1)
        for k, ((u, v), (x, y)) in enumerate(zip(det.pins_px, det.pins)):
            col = (0, 255, 0) if k == 0 else (0, 0, 255)
            cv2.drawMarker(img, (int(u), int(v)), col, cv2.MARKER_TRIANGLE_UP, 12, 2)
            cv2.putText(img, ("HEAD " if k == 0 else "") + f"{x:.2f},{y:.2f}", (int(u) - 20, int(v) + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        cv2.putText(img, f"pins {len(det.pins)}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return img
