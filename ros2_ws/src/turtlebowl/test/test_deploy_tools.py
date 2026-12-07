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
    assert p["pin_solid"] is False


def test_checked_in_config_matches_the_generator():
    d = yaml.safe_load(open(os.path.join(PKG, "config", "robot_bat.yaml")))
    assert d["bowler"]["ros__parameters"]["mode"] == "bat"
    assert d["bowl_perception"]["ros__parameters"]["ball_hsv"][0] >= 90
