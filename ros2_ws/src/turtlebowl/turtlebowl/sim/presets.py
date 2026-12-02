"""Named sim setups, and the matching parameters for the workstation nodes.

On the real robot the workstation parameters come from config/robot.yaml (measured);
in sim they are derived from the world so that sim and nodes agree, optionally with
deliberate errors (see `node_params(..., errors=...)`)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .world import WorldSpec, MOUNTS, BALLS, PINS, sample_layout, u_geometry


def world(mount="side_u", ball="billiard", pins="toy15", seed=0, crr=-1.0, spacing=-1.0):
    """spacing: rack centre-to-centre distance in m (<= 0: the pin type's default)."""
    if MOUNTS[mount].tool == "bat":          # the bat has its own layouts: the ball starts near the pins
        from .bat_setup import bat_world
        return bat_world(ball, pins, seed, crr, spacing)
    rng = np.random.default_rng(seed)
    b = BALLS[ball]
    pn = PINS[pins] if spacing <= 0 else replace(PINS[pins], spacing=float(spacing))
    return WorldSpec(ball=b, pins=pn, mount=MOUNTS[mount], layout=sample_layout(rng),
                     crr=float(crr) if crr > 0 else float(rng.uniform(*b.crr_range)),
                     carpet_seed=int(seed % 8), light_gain=float(rng.uniform(0.8, 1.25)))


def band_width(pn):
    if pn.band_d:
        return pn.band_d
    if pn.kind == "toy":
        return 2 * 0.0097 * pn.height / 0.15
    return 2 * (pn.width / 2 + (0.0006 if pn.kind == "marker" else 0.0003))


def node_params(ws: WorldSpec, errors: dict | None = None):
    """(perception params, bowler params) as flat dicts of ROS parameters.
    errors: e.g. {"cam_pitch_up_deg": 1.5, "cam_z": 0.01} added to the true values,
    to see what a mis-measured mount does."""
    if ws.mount.tool == "bat":
        from .bat_setup import bat_node_params
        return bat_node_params(ws, errors)
    m, pn, b = ws.mount, ws.pins, ws.ball
    u = u_geometry(ws)
    perc = dict(cam_x=m.cam_x, cam_y=m.cam_y, cam_z=m.cam_z, cam_pitch_up_deg=m.cam_pitch_up_deg,
                cam_roll_deg=m.cam_roll_deg, ball_radius=b.radius, pin_height=pn.height, pin_width=pn.width,
                band_z=pn.band_z, band_width=band_width(pn))
    if b.name == "toy70":     # blue toy ball
        perc["ball_hsv"] = [100, 120, 50, 130, 255, 255]
    for k, v in (errors or {}).items():
        perc[k] = perc[k] + v
    bowl = dict(ball_x_in_u=u["ball_x"], u_y=u["y"], ball_radius=b.radius, pin_radius=pn.width / 2)
    if m.tool == "sidecar":
        # the ball rides 13 cm to the right: line up further back so the camera still sees it,
        # and give the wider robot more room around the ball and the rack
        bowl.update(stage_dist=0.40, approach_min_x=0.15, avoid_ball=0.24, avoid_rack=0.36)
    return perc, bowl
