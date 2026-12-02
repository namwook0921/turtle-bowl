"""Fit the ten-pin triangle to pin detections (ROS-free, numpy only).

Single pin detections from a low camera are noisy in range, and the back rows hide behind
the front ones. But the rack is a known shape: ten spots on a triangular grid with a known
spacing. Fitting that template to whatever was seen gives

  * all ten spot positions, including pins that were hidden,
  * a much better position for each pin than its own detection (the fit averages them).

Method: RANSAC over pairs. Two detections and two template spots about the same distance
apart fix a rigid transform; score it by the detections it explains and by the pins it says
should be in plain view but were not seen; refine the best one by least squares.

Errors are not the same in every direction. From the camera a pin's bearing is good to a
millimetre or two, its range only to a few centimetres. So residuals are split into "across
the line of sight" (tight tolerance) and "along it" (loose), as seen from `toward`, the
place the pins were observed from.

The full triangle looks the same from each of its three corners, so "head pin" is defined
by the observer: spot 0 is the corner nearest `toward`. Spots are ordered row by row from
there, like sim/world.py rack_positions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def template(spacing: float) -> np.ndarray:
    """Spot centres in the rack frame: head pin at the origin, +x into the rack."""
    return np.array([(row * spacing * math.sqrt(3) / 2, (-row / 2 + j) * spacing)
                     for row in range(4) for j in range(row + 1)])


@dataclass
class RackFit:
    head: tuple                 # spot 0
    yaw: float                  # direction from the head pin into the rack
    spots: list                 # ten (x, y), same frame as the detections
    matched: dict = field(default_factory=dict)   # spot index -> detection index
    rms: float = 0.0

    @property
    def n_inliers(self):
        return len(self.matched)

    @property
    def centroid(self):
        return tuple(np.mean(self.spots, 0))


def _apply(T, yaw, t):
    c, s = math.cos(yaw), math.sin(yaw)
    return T @ np.array([[c, s], [-s, c]]) + t


def _cost(S, P, obs):
    """Normalised squared residual between every spot and every detection, (10, n): below 1
    means "this detection can be that spot". Also returns the two components."""
    ray = P - obs
    rng = np.linalg.norm(ray, axis=1) + 1e-9
    u = ray / rng[:, None]
    e = S[:, None, :] - P[None, :, :]
    rad = e[..., 0] * u[None, :, 0] + e[..., 1] * u[None, :, 1]
    lat = -e[..., 0] * u[None, :, 1] + e[..., 1] * u[None, :, 0]
    tol_lat = 0.012 + 0.006 * rng
    tol_rad = 0.040 + 0.030 * rng
    return (lat / tol_lat) ** 2 + (rad / tol_rad) ** 2, lat / tol_lat, rad / tol_rad


def _match(C):
    """Greedy one-to-one assignment of spots to detections with cost < 1: {spot: det}."""
    out, used = {}, set()
    for i, j in sorted(zip(*np.nonzero(C < 1.0)), key=lambda ij: C[ij]):
        if i not in out and j not in used:
            out[int(i)] = int(j)
            used.add(j)
    return out


def visible(spots, obs, standing=None, r_body=0.015, r_mark=0.007):
    """Which spots' red marks can be seen from `obs`: not hidden behind a nearer standing pin."""
    S = np.asarray(spots, float)
    rel = S - np.asarray(obs, float)
    d = np.linalg.norm(rel, axis=1)
    b = np.arctan2(rel[:, 1], rel[:, 0])
    st = [True] * len(S) if standing is None else standing
    out = []
    for k in range(len(S)):
        hid = any(st[j] and d[j] < d[k] - 0.02 and
                  abs(math.atan2(math.sin(b[k] - b[j]), math.cos(b[k] - b[j]))) < (r_body + 0.5 * r_mark) / d[j]
                  for j in range(len(S)) if j != k)
        out.append(not hid)
    return out


def _refine(T, P, m, yaw, t, obs):
    """Gauss-Newton on (tx, ty, yaw) over the matched pairs, in the normalised residuals."""
    idx = sorted(m)
    Pm = P[[m[k] for k in idx]]

    def res(x):
        _, lat, rad = _cost(_apply(T[idx], x[2], x[:2]), Pm, obs)
        return np.concatenate([np.diag(lat), np.diag(rad)])

    x = np.array([t[0], t[1], yaw], float)
    for _ in range(6):
        r0 = res(x)
        J = np.stack([(res(x + dx) - r0) / 1e-5 for dx in np.eye(3) * 1e-5], 1)
        step, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        x = x + step
        if np.linalg.norm(step) < 1e-6:
            break
    return float(x[2]), x[:2]


def fit_rack(points, spacing: float, toward=(0.0, 0.0), min_inliers: int = 3):
    """points: pin positions (x, y). toward: where they were observed from (same frame).
    Returns a RackFit, or None if fewer than `min_inliers` detections fit the triangle."""
    P = np.asarray(points, float).reshape(-1, 2)
    if len(P) < max(2, min_inliers):
        return None
    T = template(spacing)
    obs = np.asarray(toward, float)
    dT = np.linalg.norm(T[:, None] - T[None], axis=2)
    cands = []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            dij = float(np.linalg.norm(P[j] - P[i]))
            if dij < 0.6 * spacing:
                continue
            ang_p = math.atan2(P[j][1] - P[i][1], P[j][0] - P[i][0])
            for a, b in zip(*np.nonzero((np.abs(dT - dij) < 0.07) & (dT > 0))):
                yaw = ang_p - math.atan2(T[b][1] - T[a][1], T[b][0] - T[a][0])
                c, s = math.cos(yaw), math.sin(yaw)
                t = (P[i] + P[j]) / 2 - np.array([[c, -s], [s, c]]) @ (T[a] + T[b]) / 2
                C, _, _ = _cost(_apply(T, yaw, t), P, obs)
                n = len(set(np.argmin(C, 0)[C.min(0) < 1.0]))          # quick count of explained detections
                if n >= min_inliers:
                    cands.append((n, yaw, t))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    best = None
    for n, yaw, t in cands[:60]:
        if best is not None and n < best[0][0] - 1:
            break
        S = _apply(T, yaw, t)
        m = _match(_cost(S, P, obs)[0])
        if len(m) < min_inliers:
            continue
        yaw, t = _refine(T, P, m, yaw, t, obs)
        S = _apply(T, yaw, t)
        C = _cost(S, P, obs)[0]
        m = _match(C)
        if len(m) < min_inliers:
            continue
        # a pin this fit puts in plain view that nobody saw counts against it (the full rack
        # is assumed; after a throw use `occupied` with the remembered spots instead)
        vis = visible(S, obs)
        unseen = sum(1 for k in range(10) if vis[k] and k not in m)
        cost = float(np.mean([C[k, m[k]] for k in m]))
        score = (len(m) - 0.6 * unseen, -cost)
        if best is None or score > best[0]:
            best = (score, yaw, t, m, cost)
    if best is None:
        return None
    _, yaw, t, m, cost = best
    S = _apply(T, yaw, t)
    # the triangle has three equivalent corners: call the one nearest the observer the head
    corners = [0, 6, 9]
    k0 = min(corners, key=lambda k: np.linalg.norm(S[k] - obs))
    if k0 != 0:
        rot = {6: 2 * math.pi / 3, 9: -2 * math.pi / 3}[k0]
        cen = S.mean(0)
        yaw2 = yaw + rot
        c, s = math.cos(yaw2), math.sin(yaw2)
        t2 = cen - np.array([[c, -s], [s, c]]) @ T.mean(0)
        S2 = _apply(T, yaw2, t2)
        relabel = {k: int(np.argmin(np.linalg.norm(S2 - S[k], axis=1))) for k in range(10)}
        m = {relabel[k]: j for k, j in m.items()}
        yaw, t, S = yaw2, t2, S2
    return RackFit(head=tuple(S[0]), yaw=math.atan2(math.sin(yaw), math.cos(yaw)), spots=[tuple(q) for q in S],
                   matched=dict(m), rms=math.sqrt(cost))
