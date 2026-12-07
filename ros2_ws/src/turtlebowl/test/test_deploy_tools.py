"""Tests for the deployment helpers that need no ROS: config generator, calibration calculator."""
import math
import os
import subprocess
import sys

import pytest
import yaml

HERE = os.path.dirname(os.path.realpath(__file__))
PKG = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(PKG, "tools"))
sys.path.insert(0, PKG)

import calib_calc  # noqa: E402


def test_ball_bias_reads_the_taped_distance_back():
    fx, R = 520.0, 0.0325
    bias = calib_calc.ball_bias(read=0.56, true=0.50, fx=fx, ball_r=R, old_bias=-0.6)
    r_px = R * fx / 0.56 - 0.6                  # the radius the detector measured
    assert abs(R * fx / (r_px - bias) - 0.50) < 1e-9


def test_trim_and_crr_directions():
    assert calib_calc.trim_deg(0.04, 1.1) > 0 > calib_calc.trim_deg(-0.04, 1.1)
    assert calib_calc.crr_from_roll(1.0, 0.86, 0.17) > calib_calc.crr_from_roll(1.6, 0.86, 0.17)


def test_make_config_writes_a_complete_yaml_for_the_blue_ball_and_small_pins(tmp_path):
    out = tmp_path / "robot_bat.yaml"
    subprocess.run([sys.executable, "-W", "ignore", os.path.join(PKG, "tools", "bat_make_config.py"),
                    "--out", str(out)], check=True, capture_output=True)
    d = yaml.safe_load(open(out))
    p, g = d["bowl_perception"]["ros__parameters"], d["bowler"]["ros__parameters"]
    assert p["ball_hsv"][0] >= 90 and p["ball_hsv"][3] <= 135            # blue
    assert abs(p["pin_height"] - 0.065075) < 1e-5 and abs(g["pin_height"] - 0.065075) < 1e-5
    assert abs(g["rack_spacing"] - 0.05206) < 1e-5 and g["mode"] == "bat"
    assert len(g["strike_y"]) == len(g["strike_rho"]) * len(g["strike_x"])
    assert p["pin_solid"] is True and p["pin_scaled"] is False


def test_checked_in_config_matches_the_generator():
    d = yaml.safe_load(open(os.path.join(PKG, "config", "robot_bat.yaml")))
    assert d["bowler"]["ros__parameters"]["mode"] == "bat"
    assert d["bowl_perception"]["ros__parameters"]["ball_hsv"][0] >= 90


def test_a_perforated_ball_is_still_found_and_ranged():
    """A wiffle ball is full of holes: dark slots in the blue disc must not stop the detector or bias the range."""
    import cv2
    import numpy as np
    from turtlebowl.vision import Vision, VisionParams
    R = 0.03556
    v = Vision(VisionParams(ball_radius=R, ball_hsv=[[100, 120, 50, 130, 255, 255]], ball_offaxis=True))
    K = np.array([[663.5, 0, 320], [0, 663.5, 240], [0, 0, 1.0]])
    v.set_camera(K, np.zeros(5), 640, 480)
    rng = np.random.default_rng(0)
    for dist in (0.3, 0.6, 1.0):
        P = np.array([dist, 0.0, R]) - v.t
        d = v.R.T @ P
        u, vv = K[0, 0] * d[0] / d[2] + 320, K[1, 1] * d[1] / d[2] + 240
        r = K[0, 0] * R / math.sqrt(np.linalg.norm(P) ** 2 - R ** 2)
        ranges = []
        for holes in (0, 12):
            img = np.full((480, 640, 3), 40, np.uint8)
            cv2.circle(img, (int(round(u)), int(round(vv))), int(round(r)), (220, 80, 20), -1)
            for _ in range(holes):
                a, rr = rng.uniform(0, 2 * math.pi), rng.uniform(0, 0.9) * r
                cv2.ellipse(img, (int(u + rr * math.cos(a)), int(vv + rr * math.sin(a))),
                            (int(max(2, r * 0.16)), int(max(1.5, r * 0.09))), rng.uniform(0, 180), 0, 360, (35, 35, 35), -1)
            res = v.process(cv2.GaussianBlur(img, (3, 3), 0))
            assert res["ball"] is not None
            ranges.append(res["ball"].range)
        assert abs(ranges[0] - ranges[1]) < 0.01 * ranges[0] + 0.003
