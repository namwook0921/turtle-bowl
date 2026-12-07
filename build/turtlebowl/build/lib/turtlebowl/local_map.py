"""Top-down local map of one frame's detections, in base_footprint (robot at the origin,
x forward = up in the picture, y left = left). No ROS.

    img = draw_local_map(ball, pins, target, K=K, image_width=640, cam=(cam_x, cam_y))

ball / pins / target: objects with .x .y (vision.Detection, red_pins.Pin) or dicts with 'x' 'y'.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

BG = (30, 30, 30)
GRID = (70, 70, 70)
TEXT = (220, 220, 220)
ROBOT = (200, 200, 200)
FOV = (90, 90, 60)
BALL = (255, 140, 30)       # BGR: blue
PIN = (40, 40, 230)         # BGR: red
TARGET = (0, 230, 255)      # BGR: yellow


def _xy(q):
    if q is None:
        return None
    return (q["x"], q["y"]) if isinstance(q, dict) else (q.x, q.y)


def draw_local_map(ball, pins, target=None, K=None, image_width=640, cam=(0.044, 0.0),
                   size=(480, 480), x_range=(-0.25, 2.25), ball_radius=0.035, pin_radius=0.0275,
                   u_point=None, title=None):
    """u_point: (x, y) where the ball sits in the U, drawn as a small ring (optional)."""
    Hpx, Wpx = size
    scale = Hpx / (x_range[1] - x_range[0])               # px per metre
    img = np.full((Hpx, Wpx, 3), BG, np.uint8)

    def px(x, y):
        return int(round(Wpx / 2 - y * scale)), int(round(Hpx - (x - x_range[0]) * scale))

    # grid every 0.25 m, labels every 0.5 m
    for k in np.arange(math.ceil(x_range[0] / 0.25) * 0.25, x_range[1] + 1e-6, 0.25):
        y0 = px(k, 0)[1]
        cv2.line(img, (0, y0), (Wpx, y0), GRID, 1)
        if abs(k / 0.5 - round(k / 0.5)) < 1e-6 and k > 0:
            cv2.putText(img, f"{k:.1f} m", (4, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT, 1)
    half_w = Wpx / 2 / scale
    for k in np.arange(-math.floor(half_w / 0.25) * 0.25, half_w + 1e-6, 0.25):
        x0 = px(0, k)[0]
        cv2.line(img, (x0, 0), (x0, Hpx), GRID, 1)

    # camera field of view
    if K is not None:
        K = np.asarray(K, float)
        half = [math.atan2(K[0, 2], K[0, 0]), math.atan2(image_width - K[0, 2], K[0, 0])]   # left, right
        c = px(*cam)
        L = 3.0
        for a in (half[0], -half[1]):
            e = px(cam[0] + L * math.cos(a), cam[1] + L * math.sin(a))
            cv2.line(img, c, e, FOV, 1, cv2.LINE_AA)

    # robot: Burger footprint ~ 0.138 (x) by 0.178 (y), axle near the front third
    r0, r1 = px(0.07, 0.089), px(-0.068, -0.089)
    cv2.rectangle(img, r0, r1, ROBOT, 1)
    cv2.arrowedLine(img, px(0, 0), px(0.12, 0), ROBOT, 1, tipLength=0.3)
    if u_point is not None:
        cv2.circle(img, px(*u_point), max(2, int(ball_radius * scale)), ROBOT, 1, cv2.LINE_AA)

    # pins
    for q in pins or []:
        x, y = _xy(q)
        cv2.circle(img, px(x, y), max(3, int(round(pin_radius * scale))), PIN, -1, cv2.LINE_AA)
    # ball
    b = _xy(ball)
    if b is not None:
        cv2.circle(img, px(*b), max(3, int(round(ball_radius * scale))), BALL, -1, cv2.LINE_AA)
        cv2.putText(img, f"ball {math.hypot(*b):.2f} m", (px(*b)[0] + 8, px(*b)[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, BALL, 1)
    # target and the ball -> target line
    t = _xy(target)
    if t is not None:
        cv2.circle(img, px(*t), max(6, int(round(pin_radius * scale)) + 4), TARGET, 2, cv2.LINE_AA)
        cv2.putText(img, f"target ({t[0]:.2f}, {t[1]:+.2f})", (px(*t)[0] + 10, px(*t)[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TARGET, 1)
        if b is not None:
            cv2.line(img, px(*b), px(*t), TARGET, 1, cv2.LINE_AA)
            hdg = math.degrees(math.atan2(t[1] - b[1], t[0] - b[0]))
            cv2.putText(img, f"ball->target {math.dist(b, t):.2f} m, heading {hdg:+.1f} deg",
                        (6, Hpx - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TARGET, 1)
    cv2.putText(img, title or f"local map: {len(pins or [])} pins, ball {'yes' if b else 'no'}",
                (6, Hpx - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT, 1)
    return img


def side_by_side(frame, local_map):
    """Camera frame (annotated) next to the map, same height."""
    h = frame.shape[0]
    m = cv2.resize(local_map, (int(local_map.shape[1] * h / local_map.shape[0]), h))
    return np.hstack([frame, m])
