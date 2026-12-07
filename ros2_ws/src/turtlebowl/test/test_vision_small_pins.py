"""Perception of the small printed pins (68.5 % scale: 65 mm tall, 9.6 mm knob), ROS-free.
Run from ros2_ws/src/turtlebowl:  python3 -W ignore -m pytest test/test_vision_small_pins.py -q

Two kinds of tests: synthetic frames (a drawn scene seen by the Vision camera model: exact geometry,
anti-aliased edges) and a few frames rendered by the MuJoCo sim (JPEG, lens distortion, noise).
"""
import math
import os
import sys

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from turtlebowl.vision import Vision, VisionParams  # noqa: E402

# ----------------------------------------------------------------------------- synthetic scenes
W, H = 640, 480
F = 663.5
PIN_H, PIN_BODY_W, KNOB_W, KNOB_H = 0.0651, 0.0205, 0.0096, 0.0082
RED_BGR = (25, 20, 200)
SS = 4                                  # supersampling for anti-aliased edges


def make_vision(**kw):
    p = dict(pin_height=PIN_H, band_width=KNOB_W, band_z=0.061, pin_width=0.038, cam_x=0.044, cam_z=0.045,
             cam_pitch_up_deg=8.12, cam_roll_deg=0.0, ball_radius=0.0325,
             ball_hsv=[[100, 120, 50, 130, 255, 255]])
    p.update(kw)
    v = Vision(VisionParams(**p))
    v.set_camera(np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]]), np.zeros(5), W, H)
    return v


def project(v, P):
    d = v.R.T @ (np.asarray(P, float) - v.t)
    return F * d[0] / d[2] + W / 2, F * d[1] / d[2] + H / 2


def draw_scene(v, pins, body=None, floor_at=3.0, extra=None):
    """pins: [(x, y)] axis positions in base_footprint (drawn far to near). body=None: red all over;
    body=(b, g, r): the pin's body in that colour with a red knob. extra(img, v) draws more."""
    img = np.zeros((H * SS, W * SS, 3), np.uint8)
    img[:] = (150, 160, 165)                                        # wall
    hz = project(v, (floor_at, 0.0, 0.0))[1]
    img[int(hz * SS):] = (60, 65, 60)                               # floor
    cam = v.t[:2]
    for x, y in sorted(pins, key=lambda q: -math.hypot(q[0] - cam[0], q[1] - cam[1])):
        r = np.array([x, y]) - cam
        n = np.array([-r[1], r[0]]) / np.linalg.norm(r)            # lateral direction across the view
        for z0, z1, w, col in ([(0.0, PIN_H - KNOB_H, PIN_BODY_W, body if body else RED_BGR), (PIN_H - KNOB_H, PIN_H, KNOB_W, RED_BGR)]):
            pts = []
            for zz, s in ((z0, -1), (z0, 1), (z1, 1), (z1, -1)):
                q = np.array([x, y]) + s * n * w / 2
                u, vv = project(v, (q[0], q[1], zz))
                pts.append((u * SS, vv * SS))
            cv2.fillPoly(img, [np.round(np.array(pts)).astype(np.int32)], col)
    if extra:
        extra(img, v)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return img


def at(v, rng_m, bearing_deg):
    """Axis position of a pin at distance rng_m from the camera along the bearing (deg, left positive)."""
    b = math.radians(bearing_deg)
    return (v.t[0] + rng_m * math.cos(b), v.t[1] + rng_m * math.sin(b))


def nearest(dets, xy):
    return min(dets, key=lambda d: math.hypot(d.x - xy[0], d.y - xy[1])) if dets else None


def err(d, xy):
    return math.hypot(d.x - xy[0], d.y - xy[1])


# ----------------------------------------------------------------------------- the flags
def test_new_flags_are_off_by_default():
    d = VisionParams()
    assert d.pin_solid is False and d.pin_scaled is False
    assert d.pin_knob_h == 0.0 and len(d.pin_width_ratio) == 2


def test_perception_node_declares_the_new_parameters():
    src = open(os.path.join(HERE, "..", "turtlebowl", "perception_node.py")).read()
    for name in ("pin_solid", "pin_scaled", "pin_knob_h", "pin_width_ratio"):
        assert f'P("{name}"' in src, name


# ----------------------------------------------------------------------------- pin_solid, synthetic
def test_solid_single_pins_are_ranged_to_a_few_cm_from_0p6_to_1p8_m():
    v = make_vision(pin_solid=True, pin_width=0.021)
    for rng_m in (0.6, 0.8, 1.0, 1.2, 1.5, 1.8):
        for bearing in (-12.0, 0.0, 9.0):
            xy = at(v, rng_m + 0.0103, bearing)
            res = v.process(draw_scene(v, [xy]))
            d = nearest(res["pins"], xy)
            assert d is not None and len(res["pins"]) == 1, (rng_m, bearing)
            tol = 0.012 + 0.025 * rng_m ** 2                      # one pixel of foot position is ~3 cm at 1.2 m
            assert err(d, xy) < tol, (rng_m, bearing, err(d, xy))


def test_solid_detector_does_not_fire_on_white_pins_with_a_small_knob():
    v = make_vision(pin_solid=True)
    # white body with a small red knob: the red part is only a knob, not a whole pin standing on the floor
    res = v.process(draw_scene(v, [at(v, 1.0, 0.0), at(v, 1.2, 5.0)], body=(235, 235, 235)))
    assert res["pins"] == []


def test_solid_row_of_pins_is_split_and_each_is_found():
    v = make_vision(pin_solid=True, pin_width=0.021)
    # a rack row seen at an angle: one pin behind another, knobs 25 mm apart sideways (far enough to be seen apart)
    front = at(v, 1.0, 0.0)
    rear = (front[0] + 0.05, front[1] + 0.028)
    res = v.process(draw_scene(v, [front, rear]))
    df, dr = nearest(res["pins"], front), nearest(res["pins"], rear)
    assert err(df, front) < 0.03
    assert len(res["pins"]) >= 2 and err(dr, rear) < 0.045


def test_solid_pin_mostly_hidden_behind_another_is_dropped_not_misranged():
    v = make_vision(pin_solid=True, pin_width=0.021)
    front = at(v, 1.0, 0.0)
    # same row, 6 mm to the side and 5 cm behind: only a sliver of its knob shows beside the front knob
    rear = (front[0] + 0.05, front[1] + 0.006)
    res = v.process(draw_scene(v, [front, rear]))
    assert len(res["pins"]) == 1 and err(res["pins"][0], front) < 0.03
    # and a pin exactly behind another is not there at all
    res = v.process(draw_scene(v, [front, (front[0] + 0.05, front[1])]))
    assert len(res["pins"]) == 1


def test_solid_rejects_red_things_that_are_not_pins():
    v = make_vision(pin_solid=True, pin_width=0.021)

    def junk(img, vv):
        # a red strip on the wall (not standing on the floor) and a red block five times wider than a pin's knob
        for (x0, y0, x1, y1) in ((100, 150, 180, 175), (440, 300, 462, 330)):
            cv2.rectangle(img, (x0 * SS, y0 * SS), (x1 * SS, y1 * SS), RED_BGR, -1)

    res = v.process(draw_scene(v, [], extra=junk))
    assert res["pins"] == []


def test_solid_ignores_a_pin_cut_by_the_image_border():
    v = make_vision(pin_solid=True, pin_width=0.021)
    xy = at(v, 0.8, -25.2)                                          # near the right edge: partly outside
    u, _ = project(v, (xy[0], xy[1], 0.03))
    assert u > W - 12
    res = v.process(draw_scene(v, [xy]))
    assert all(err(d, xy) < 0.05 for d in res["pins"])             # either not seen or seen right


# ----------------------------------------------------------------------------- pin_scaled, synthetic
def test_scaled_knob_pins_white_body_found_at_range():
    v = make_vision(pin_scaled=True, pin_width=0.021)
    # the foot detector needs a body brighter than the carpet: white body (235), carpet (60)
    for rng_m in (0.7, 1.0, 1.3, 1.6):
        xy = at(v, rng_m + 0.0103, -4.0)
        res = v.process(draw_scene(v, [xy], body=(235, 235, 235)))
        d = nearest(res["pins"], xy)
        assert d is not None and len(res["pins"]) == 1, rng_m
        assert err(d, xy) < 0.012 + 0.025 * rng_m ** 2, (rng_m, err(d, xy))


# ----------------------------------------------------------------------------- sim frames
def _sim_views(ball, pins, seeds):
    from turtlebowl.sim.bat_setup import bat_world, bat_node_params
    from turtlebowl.sim.robot import SimRobot
    from turtlebowl.sim.world import rack_positions
    rng = np.random.default_rng(11)
    for k in seeds:
        ws = bat_world(ball, pins, seed=k)
        lay = ws.layout
        mid = (np.array(lay.ball_xy) + np.array(lay.head_xy)) / 2
        ang = math.atan2(lay.ball_xy[1] - lay.head_xy[1], lay.ball_xy[0] - lay.head_xy[0]) + rng.uniform(-0.7, 0.7)
        pos = mid + rng.uniform(0.6, 1.3) * np.array([math.cos(ang), math.sin(ang)])
        lay.robot_xy = (float(pos[0]), float(pos[1]))
        lay.robot_yaw = math.atan2(mid[1] - pos[1], mid[0] - pos[0]) + rng.uniform(-0.2, 0.2)
        sim = SimRobot(ws, seed=k)
        sim.step(60)
        img = cv2.cvtColor(sim.render_camera(), cv2.COLOR_RGB2BGR)
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)
        x, y, th = sim.true_pose()
        c, s = math.cos(th), math.sin(th)
        pins_b = [((p[0] - x) * c + (p[1] - y) * s, -(p[0] - x) * s + (p[1] - y) * c)
                  for p in rack_positions(lay.head_xy, lay.rack_yaw, ws.pins.spacing)]
        perc, _ = bat_node_params(ws, {})
        perc["ball_hsv"] = [[100, 120, 50, 130, 255, 255]]
        yield ws, img, pins_b, perc
        sim.close()


def _eval(ball, pins, flags, seeds):
    hit = total = ghosts = 0
    errs = []
    for ws, img, pins_b, perc in _sim_views(ball, pins, seeds):
        perc.update(flags)
        v = Vision(VisionParams(**perc))
        cs = ws.camera
        v.set_camera(cs.K(), cs.dist, cs.width, cs.height)
        res = v.process(img)
        for d in res["pins"]:
            e = min(math.hypot(d.x - q[0], d.y - q[1]) for q in pins_b)
            ghosts += e > 0.05
            errs.append(e)
        # pins in the front row of the view (not behind another): the nearest three
        near = sorted(pins_b, key=lambda q: math.hypot(*q))[:3]
        for q in near:
            if q[0] > 0.2 and abs(math.atan2(q[1], q[0])) < 0.4:
                total += 1
                hit += any(math.hypot(d.x - q[0], d.y - q[1]) < 0.05 for d in res["pins"])
    return hit, total, ghosts, errs


SEEDS = range(0, 12)


def test_sim_all_red_pins_are_found_without_ghosts():
    hit, total, ghosts, errs = _eval("blue71", "print685_red", dict(pin_solid=True, pin_width=0.035), SEEDS)
    assert total >= 15
    assert hit / total > 0.6
    assert ghosts <= 1
    assert np.median(errs) < 0.02


def test_sim_white_pins_with_knob_are_found_with_the_scaled_detector():
    hit, total, ghosts, errs = _eval("blue71", "print685", dict(pin_scaled=True, pin_width=0.009), SEEDS)
    assert total >= 15
    assert hit / total > 0.6
    assert ghosts <= 1
    assert np.median(errs) < 0.02


def test_sim_solid_detector_finds_nothing_on_knob_pins_and_vice_versa():
    _, _, g1, e1 = _eval("blue71", "print685", dict(pin_solid=True, pin_scaled=False), range(0, 5))
    _, _, g2, e2 = _eval("blue71", "print685_red", dict(pin_scaled=True, pin_solid=False), range(0, 5))
    assert not e1 and not e2


def test_sim_default_parameters_still_work_on_the_95mm_pins():
    # the behaviour the rest of the stack was tuned on must not change
    hit, total, ghosts, errs = _eval("hockey65", "print95", dict(ball_hsv=[[7, 130, 70, 22, 255, 255]]), SEEDS)
    assert total >= 15 and hit / total > 0.4 and ghosts <= 3


def test_sim_camera_facing_away_from_the_rack_sees_no_pins():
    from turtlebowl.sim.bat_setup import bat_world
    from turtlebowl.sim.robot import SimRobot
    for pins, flags in (("print685_red", dict(pin_solid=True)), ("print685", dict(pin_scaled=True))):
        ws = bat_world("blue71", pins, seed=3)
        lay = ws.layout
        lay.robot_yaw = math.atan2(lay.robot_xy[1] - lay.head_xy[1], lay.robot_xy[0] - lay.head_xy[0])   # looking away
        sim = SimRobot(ws, seed=3)
        sim.step(30)
        img = cv2.cvtColor(sim.render_camera(), cv2.COLOR_RGB2BGR)
        sim.close()
        from turtlebowl.sim.bat_setup import bat_node_params
        perc, _ = bat_node_params(ws, {})
        perc.update(flags)
        perc["ball_hsv"] = [[100, 120, 50, 130, 255, 255]]
        v = Vision(VisionParams(**perc))
        v.set_camera(ws.camera.K(), ws.camera.dist, ws.camera.width, ws.camera.height)
        assert v.process(img)["pins"] == []
