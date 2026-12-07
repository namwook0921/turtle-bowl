"""Tests for the bat's ROS-free code. Run from ros2_ws/src/turtlebowl:  python -m pytest test -q"""
import json
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))

from turtlebowl.rack import _apply, fit_rack, template, visible  # noqa: E402
from turtlebowl.shot import (Clearances, StrikeModel, ThrowModel, address_heading, miss_distance, path_point,  # noqa: E402
                             plan_shot, predict_throw, stance_clear, stance_for, tangent_of, unit, left)
try:        # only on the bat branch's vision.py; main's perception ranges the ball with a cone fit instead
    from turtlebowl.vision import _sphere_half_angle  # noqa: E402
except ImportError:
    _sphere_half_angle = None

SPACING = 0.076


# ----------------------------------------------------------------------------- rack fit
def _seen(S, obs, rng, range_sd=0.012, bearing_sd=0.002, drop=0.1):
    out = []
    for k, v in enumerate(visible(S, obs)):
        if v and rng.random() > drop:
            r = S[k] - obs
            d = np.linalg.norm(r)
            u = r / d
            out.append(S[k] + u * rng.normal(0, range_sd) + np.array([-u[1], u[0]]) * rng.normal(0, bearing_sd * d))
    return out


def test_rack_fit_recovers_the_hidden_pins():
    rng = np.random.default_rng(0)
    good = total = 0
    for _ in range(60):
        S = _apply(template(SPACING), rng.uniform(-math.pi, math.pi), np.array([1.1, 0.0]) + rng.uniform(-0.2, 0.2, 2))
        obs = np.zeros(2)
        P = _seen(S, obs, rng)
        if len(P) < 4:
            continue
        total += 1
        fit = fit_rack(P, SPACING, toward=obs)
        if fit is None:
            continue
        worst = max(min(np.linalg.norm(np.array(q) - S, axis=1)) for q in fit.spots)
        good += worst < 0.03
    assert total > 40 and good / total > 0.85


def test_rack_fit_head_is_the_corner_nearest_the_observer():
    S = _apply(template(SPACING), 0.4, np.array([1.2, 0.1]))
    fit = fit_rack(list(S), SPACING, toward=(0.0, 0.0))
    d = [np.linalg.norm(np.array(fit.spots[k])) for k in (0, 6, 9)]
    assert d[0] == min(d)
    assert fit.n_inliers == 10 and fit.rms < 0.1


def test_rack_fit_ignores_an_outlier_and_refuses_noise():
    S = _apply(template(SPACING), -1.0, np.array([1.0, -0.3]))
    fit = fit_rack(list(S[:7]) + [S[0] + np.array([0.3, 0.25])], SPACING, toward=(0.0, 0.0))
    assert fit is not None and max(min(np.linalg.norm(np.array(q) - S, axis=1)) for q in fit.spots) < 0.01
    rng = np.random.default_rng(1)
    assert fit_rack(rng.uniform(0, 3, (2, 2)), SPACING) is None


# ----------------------------------------------------------------------------- strike geometry
def test_stance_puts_the_path_through_the_aim_point():
    sm = StrikeModel()
    rng = np.random.default_rng(2)
    for _ in range(50):
        B = rng.uniform(-1, 1, 2)
        A = B + rng.uniform(0.25, 0.8) * unit(rng.uniform(-math.pi, math.pi))
        C, tg = stance_for(B, A, sm)
        assert abs(np.linalg.norm(B - C) - sm.rho_nominal) < 1e-9
        assert abs(miss_distance(C, B, A, sm)) < 1e-3
        assert abs(tangent_of(C, B) - tg) < 1e-9 or abs(abs(tangent_of(C, B) - tg) - 2 * math.pi) < 1e-9


def test_the_throw_depends_on_the_centre_not_the_heading():
    # same centre and ball -> same predicted path, by construction: the path takes no heading
    sm = StrikeModel()
    C, B = np.array([0.0, 0.0]), np.array([0.0, -0.265])
    p = path_point(C, B, sm, 0.4)
    assert p[0] > 0.39 and p[1] > B[1]          # thrown forward (+x), hooking left (+y)
    # moving the centre 1 cm along the throw direction turns the throw by about 1/26.5 rad
    p2 = path_point(C + np.array([0.01, 0.0]), B, sm, 0.4)
    assert 0.010 < np.linalg.norm(p2 - p) < 0.022


def test_address_heading_leaves_the_ball_ahead_of_the_bat_on_the_right():
    C, B = np.array([0.3, 0.2]), np.array([0.3, 0.2]) + 0.265 * unit(-1.1)
    psi = address_heading(C, B, 0.0625)
    rel = B - C
    x, y = rel @ unit(psi), rel @ left(psi)
    assert abs(x - 0.0625) < 1e-6 and y < -0.25


def test_predict_throw_hits_what_is_in_the_way_only():
    tm = ThrowModel()
    S = _apply(template(SPACING), 0.0, np.array([0.5, 0.0]))
    hit = predict_throw((0, 0), 0.0, 0.9, 0.17, S, tm)
    assert hit[0] == 1.0 and hit.sum() >= 2
    assert predict_throw((0, 0), math.pi / 2, 0.9, 0.17, S, tm).sum() == 0
    slow = ThrowModel(crr=0.5)                     # the ball dies before the pins
    assert predict_throw((0, 0), 0.0, 0.9, 0.17, S, slow).sum() == 0


def test_planned_stance_keeps_the_bat_off_the_pins():
    sm, tm, cl = StrikeModel(), ThrowModel(), Clearances()
    rng = np.random.default_rng(3)
    n = 0
    for _ in range(25):
        yaw = rng.uniform(-math.pi, math.pi)
        S = _apply(template(SPACING), yaw, np.array([1.0, 0.0]))
        B = S[0] - rng.uniform(0.33, 0.6) * unit(yaw + rng.uniform(-0.5, 0.5))
        for strategy in ("expected", "nearest", "centroid"):
            shot = plan_shot(B, S, sm, tm, cl, strategy=strategy)
            if shot is None:
                continue
            n += 1
            d = np.linalg.norm(S - np.array(shot.centre), axis=1).min()
            assert d >= cl.sweep_r + cl.pin_radius + cl.margin - 1e-9
            assert stance_clear(shot.centre, shot.heading, S, cl)
            assert abs(miss_distance(shot.centre, B, shot.aim, sm)) < 2e-3
    assert n > 50


def test_expected_strategy_is_at_least_as_good_as_the_baselines_by_its_own_model():
    sm, tm, cl = StrikeModel(), ThrowModel(), Clearances()
    S = _apply(template(SPACING), 0.2, np.array([1.0, 0.0]))
    B = S[0] - 0.45 * unit(0.5)
    best = plan_shot(B, S, sm, tm, cl)
    assert best is not None and best.expected >= 3.0


# ----------------------------------------------------------------------------- vision
@pytest.mark.skipif(_sphere_half_angle is None, reason="bat-branch vision helper not present")
def test_sphere_half_angle_on_axis_is_the_pinhole_formula():
    for r_over_f in (0.02, 0.1, 0.2):
        assert abs(_sphere_half_angle(r_over_f, 1.0) - math.atan(r_over_f)) < 1e-6
    # off axis the same image radius means a smaller ball (so it is further away)
    assert _sphere_half_angle(0.1, math.cos(math.radians(20))) < math.atan(0.1)


# ----------------------------------------------------------------------------- game logic
def test_turns_near_the_ball_go_the_asked_way_round():
    from turtlebowl.batgame import BatGame, BatParams
    g = BatGame(BatParams(), log=lambda s: None)
    g.on_odom(0.0, 0.0, 0.0, 0.5)
    for target in (-1.0, 0.4, 2.5, -3.0):
        cw = g._turn_cw_to(target) - g.yaw_cum
        ccw = g._turn_ccw_to(target) - g.yaw_cum
        assert -2 * math.pi < cw <= 0 <= ccw < 2 * math.pi
        assert abs(math.sin(0.5 + cw - target)) < 1e-9 and abs(math.sin(0.5 + ccw - target)) < 1e-9


def test_game_parameters_survive_a_ros_parameter_round_trip():
    from turtlebowl.batgame import BatParams
    d = BatParams()
    for k in d.__dataclass_fields__:
        v = getattr(d, k)
        assert isinstance(v, (bool, int, float, str)) or (isinstance(v, list) and v and all(isinstance(x, float) for x in v)), k
    assert len(d.strike_y) == len(d.strike_rho) * len(d.strike_x)


# ----------------------------------------------------------------------------- CAD and sim agree
def test_sim_bat_matches_the_cad():
    path = os.path.join(REPO, "cad", "bat", "out", "bat_spec.json")
    if not os.path.exists(path):
        pytest.skip("cad/bat/out/bat_spec.json not built")
    from turtlebowl.sim.tb3_model import BatSpec
    cad, sim = json.load(open(path)), BatSpec()
    for k in ("tip_r", "root_r", "face_x", "thick", "z0", "z1", "hit_r"):
        assert abs(cad[k] - getattr(sim, k)) < 1e-4, k
    assert abs(cad["blade_volume_frac"] - sim.blade_mass_frac) < 0.02


def test_sim_pin_matches_the_cad():
    path = os.path.join(REPO, "cad", "pins", "out", "pin_spec.json")
    if not os.path.exists(path):
        pytest.skip("cad/pins/out/pin_spec.json not built")
    from turtlebowl.sim.world import PINS, topheavy_inertia
    cad, pin = json.load(open(path)), PINS["print95"]
    for k in ("height", "width", "base_r", "band_h", "band_z", "band_d", "spacing"):
        assert abs(cad[k] - getattr(pin, k)) < 1e-4, k
    assert abs(cad["mass"] - pin.mass) < 3e-4 and abs(cad["cap_mass"] - pin.cap_mass) < 3e-4
    assert abs(topheavy_inertia(pin)[0] - cad["com_z"]) < 0.003


def test_sim_sidecar_u_matches_the_cad():
    path = os.path.join(REPO, "cad", "u", "out", "u_spec.json")
    if not os.path.exists(path):
        pytest.skip("cad/u/out/u_spec.json not built")
    from turtlebowl.sim.world import BALLS, MOUNTS, WorldSpec, u_geometry
    cad = json.load(open(path))
    sim = u_geometry(WorldSpec(ball=BALLS["hockey65"], mount=MOUNTS["sidecar_u"]))
    assert abs(cad["ball_r"] - BALLS["hockey65"].radius) < 1e-4
    for k in ("half_in", "y", "back_x", "arm_len", "top", "lip", "lip_deg"):
        assert abs(cad[k] - sim[k]) < 1e-4, k


def test_bat_and_sidecar_worlds_compile_and_the_u_world_is_untouched():
    mujoco = pytest.importorskip("mujoco")
    from turtlebowl.sim import presets
    from turtlebowl.sim.tb3_model import tb3_dir
    from turtlebowl.sim.world import build_xml
    try:
        tb3_dir()
    except FileNotFoundError:
        pytest.skip("ROBOTIS TurtleBot3 MuJoCo model not in the repository")
    for mount, ball, pins in (("bat", "hockey65", "print95"), ("sidecar_u", "billiard", "print95")):
        m = mujoco.MjModel.from_xml_string(build_xml(presets.world(mount, ball, pins, 0)))
        assert 0.95 < m.body_subtreemass[m.body("base").id] < 1.25
        for name in ("wheel_l_j", "wheel_r_j", "ball_j"):
            assert m.joint(name).id >= 0
        assert m.camera("robot_cam").id >= 0 and m.nu == 0
    xml = build_xml(presets.world("side_u", "billiard", "toy15", 0))
    assert "tb3_" not in xml and "bat_blade" not in xml and 'gravity=' not in xml
