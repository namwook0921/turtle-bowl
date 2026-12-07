"""Tests for the real-robot tooling: safety filter, preflight decisions, and the rclpy wrappers /
launch file imported against fake ROS modules (catches typos and NameErrors without a ROS install).
Run from ros2_ws/src/turtlebowl:  python3 -m pytest test -q"""
import importlib.util
import json
import math
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)

from turtlebowl.preflight import FAIL, PASS, WARN, evaluate, exit_code, format_table, median, rate_hz  # noqa: E402
from turtlebowl.safety import Safety, SafetyParams, front_blocked  # noqa: E402


# ----------------------------------------------------------------------------- safety core
def _s(**kw):
    s = Safety(SafetyParams(**kw))
    return s


def test_passthrough_and_watchdog():
    s = _s()
    assert s.step(0.0) == (0.0, 0.0, "watchdog")             # never heard a command
    s.on_cmd(1.0, 0.1, 0.5)
    assert s.step(1.2) == (0.1, 0.5, "ok")
    assert s.step(1.6) == (0.0, 0.0, "watchdog")             # > 0.5 s old
    s.on_cmd(1.7, 0.1, 0.0)
    assert s.step(1.8)[2] == "ok"


def test_clamp_keeps_direction():
    s = _s()
    s.on_cmd(0.0, 0.44, 1.42)                                # v twice the limit, w half of it
    v, w, r = s.step(0.0)
    assert r == "clamped" and v == pytest.approx(0.22) and w == pytest.approx(0.71)
    s.on_cmd(0.0, 0.1, -5.68)                                # w twice the limit, negative
    v, w, r = s.step(0.0)
    assert r == "clamped" and w == pytest.approx(-2.84) and v == pytest.approx(0.05)
    s.on_cmd(0.0, -1.0, 0.0)                                 # reverse clamps too
    assert s.step(0.0)[:2] == (pytest.approx(-0.22), 0.0)


def test_speed_scale_and_nonfinite():
    s = _s(speed_scale=0.5)
    s.on_cmd(0.0, 0.2, 1.0)
    v, w, r = s.step(0.0)
    assert (v, w, r) == (pytest.approx(0.1), pytest.approx(0.5), "ok")
    s.on_cmd(0.0, float("nan"), float("inf"))
    assert s.step(0.0)[:2] == (0.0, 0.0)


def test_estop_latches_until_resume():
    msgs = []
    s = Safety(log=msgs.append)
    s.on_cmd(0.0, 0.1, 0.1)
    s.estop()
    assert s.step(0.1) == (0.0, 0.0, "estop")
    s.on_cmd(0.2, 0.1, 0.1)                                  # fresh commands do not clear it
    assert s.step(0.2) == (0.0, 0.0, "estop")
    s.resume()
    assert s.step(0.25) == (0.1, 0.1, "ok")
    assert len(msgs) == 2


def _scan(hit_deg=None, r=0.1, n=360, others=1.0):
    """ranges for a 1-degree scan starting at angle 0 (straight ahead, CCW), one return at hit_deg."""
    rng = [others] * n
    if hit_deg is not None:
        rng[hit_deg % n] = r
    return rng, 0.0, math.radians(1.0)


def test_front_guard_indexing():
    p = SafetyParams()
    assert front_blocked(*_scan(0, 0.14), p)                  # dead ahead
    assert front_blocked(*_scan(34, 0.14), p)                 # inside +35 deg (left)
    assert front_blocked(*_scan(-34, 0.14), p)                # index 326 = -34 deg: wraps to the right side
    assert not front_blocked(*_scan(40, 0.14), p)             # outside the cone
    assert not front_blocked(*_scan(180, 0.14), p)            # behind
    assert not front_blocked(*_scan(0, 0.16), p)              # beyond front_stop_m
    # a scan that starts at -pi (angle_min = -pi): index 180 is straight ahead
    rng = [1.0] * 360
    rng[180] = 0.13
    assert front_blocked(rng, -math.pi, math.radians(1.0), p)


def test_front_guard_ignores_no_return_and_too_close():
    p = SafetyParams()
    assert not front_blocked(*_scan(0, 0.0), p)               # 0.0 = no return on the LDS-01
    assert not front_blocked(*_scan(0, 0.05), p)              # below the sensor's valid range
    assert not front_blocked([float("inf"), float("nan")], 0.0, 0.0, p)


def test_front_guard_action_keeps_w_and_only_blocks_forward():
    logs = []
    s = Safety(log=logs.append)
    s.on_scan(0.0, *_scan(0, 0.14))
    s.on_cmd(0.0, 0.1, 0.8)
    assert s.step(0.0) == (0.0, 0.8, "front")
    s.step(0.05)
    assert len(logs) == 1                                     # logged once
    s.on_cmd(0.1, -0.1, 0.0)                                  # backing away is allowed
    assert s.step(0.1) == (-0.1, 0.0, "ok")
    s.on_cmd(0.1, 0.0, 1.0)
    assert s.step(0.1) == (0.0, 1.0, "ok")
    s.on_scan(0.2, *_scan(None))                              # cleared
    s.on_cmd(0.2, 0.1, 0.0)
    assert s.step(0.2) == (0.1, 0.0, "ok")


def test_stale_scan_does_not_block():
    s = Safety()
    s.on_scan(0.0, *_scan(0, 0.14))
    s.on_cmd(2.0, 0.1, 0.0)
    assert s.step(2.0)[2] == "ok"                             # scan is 2 s old


def test_drain_reason_reports_worst_since_last():
    s = Safety()
    s.on_cmd(0.0, 1.0, 0.0)
    s.step(0.0)                                               # clamped
    s.on_cmd(0.05, 0.1, 0.0)
    s.step(0.05)                                              # ok
    assert s.drain_reason() == "clamped"
    assert s.drain_reason() == "ok"
    s.estop()
    s.step(0.1)
    assert s.drain_reason() == "estop"


# ----------------------------------------------------------------------------- preflight decisions
def good():
    return dict(odom_hz=30.0, scan_hz=5.0, image_hz=30.0, image_age_s=0.05, det_hz=28.0, state_hz=20.0, cmd_vel_subs=1,
                brightness=120.0, info=dict(fx=500.0, cx=321.0, cy=240.0, width=640, height=480),
                last_det=dict(ball=dict(x=1), pins=[1, 2, 3]))


def levels(m, **kw):
    return {r[0]: r[1] for r in evaluate(m, **kw)}


def test_preflight_all_good():
    rows = evaluate(good())
    assert [r[1] for r in rows] == [PASS] * len(rows)
    assert exit_code(rows) == 0
    assert "0 FAIL, 0 WARN: ready" in format_table(rows)


@pytest.mark.parametrize("key,name_part", [("odom_hz", "/odom"), ("image_hz", "/image_raw"), ("det_hz", "/bowl/detections"),
                                           ("info", "/camera_info"), ("cmd_vel_subs", "/cmd_vel")])
def test_preflight_fails(key, name_part):
    m = good()
    m[key] = 0 if key == "cmd_vel_subs" else None
    rows = evaluate(m)
    assert any(name_part in n and lv == FAIL for n, lv, _ in rows)
    assert exit_code(rows) == 1


def test_preflight_warns():
    m = good()
    m.update(scan_hz=None, state_hz=None, image_hz=8.0, image_age_s=0.9, brightness=20.0, odom_hz=3.0,
             last_det=dict(ball=None, pins=[]),
             info=dict(fx=500.0, cx=400.0, cy=240.0, width=640, height=480))
    rows = evaluate(m)
    lv = {n: l for n, l, _ in rows}
    assert lv["/scan rate"] == WARN and lv["/bowl/state rate"] == WARN and lv["/image_raw/compressed rate"] == WARN
    assert lv["image age"] == WARN and lv["image brightness"] == WARN and lv["/odom rate"] == WARN
    assert lv["/camera_info"] == WARN and lv["last detection"] == WARN
    assert exit_code(rows) == 0


def test_preflight_info_and_brightness_edges():
    m = good()
    m["info"] = dict(fx=0.0, cx=0, cy=0, width=640, height=480)
    assert levels(m)["/camera_info"] == FAIL
    m = good()
    m["info"] = dict(fx=500, cx=320, cy=240, width=0, height=0)
    assert levels(m)["/camera_info"] == FAIL
    m = good()
    m["brightness"] = 240.0
    assert levels(m)["image brightness"] == WARN
    m["brightness"] = None
    assert levels(m)["image brightness"] == WARN
    m = good()
    m["last_det"] = dict(ball=None, pins=[1])
    detail = [d for n, _, d in evaluate(m) if n == "last detection"][0]
    assert detail == "ball no, 1 pin(s)"
    m["topics"] = dict(odom="/tb3_1/odom")
    assert "/tb3_1/odom rate" in levels(m)


def test_rate_and_median():
    assert rate_hz([]) is None and rate_hz([1.0]) == 0.0
    assert rate_hz([0.0, 0.1, 0.2, 0.3]) == pytest.approx(10.0)
    assert median([3, 1, 2]) == 2 and median([1, 2, 3, 10]) == 2.5 and median([]) is None


# ----------------------------------------------------------------------------- nodes against fake ROS
class FakeLogger:
    def __init__(self):
        self.lines = []

    def info(self, s): self.lines.append(("info", s))
    def warn(self, s): self.lines.append(("warn", s))
    def error(self, s): self.lines.append(("error", s))


class FakeClock:
    def now(self):
        return types.SimpleNamespace(nanoseconds=int(10e9))


class FakePub:
    def __init__(self):
        self.sent = []

    def publish(self, m): self.sent.append(m)
    def get_subscription_count(self): return 1


class FakeNode:
    INIT_PARAMS = {}                  # what `-p name:=value` would supply

    def __init__(self, name):
        self.name, self.params = name, dict(self.INIT_PARAMS)
        self.subs, self.pubs, self.timers = {}, {}, []
        self.logger = FakeLogger()

    def declare_parameter(self, n, v):
        return types.SimpleNamespace(value=self.params.get(n, v))

    def create_subscription(self, typ, topic, cb, qos): self.subs[topic] = (typ, cb)
    def create_publisher(self, typ, topic, qos): self.pubs[topic] = FakePub(); return self.pubs[topic]
    def create_timer(self, period, cb): self.timers.append((period, cb))
    def get_logger(self): return self.logger
    def get_clock(self): return FakeClock()
    def destroy_node(self): pass


class Msg:
    """Stand-in for a ROS message class: keyword fields, nested namespaces for the ones the nodes touch."""
    def __init__(self, **kw):
        self.linear = types.SimpleNamespace(x=0.0)
        self.angular = types.SimpleNamespace(z=0.0)
        self.data = None
        self.__dict__.update(kw)


def _install_fakes():
    mods = {}

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        mods[name] = m
        return m

    cls = lambda n: type(n, (Msg,), {})
    mod("rclpy", init=lambda **k: None, ok=lambda: True, shutdown=lambda: None, spin=lambda n: None, spin_once=lambda n, timeout_sec=0: None)
    mod("rclpy.node", Node=FakeNode)
    mod("rclpy.qos", QoSProfile=lambda **k: k, ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1, BEST_EFFORT=2),
        qos_profile_sensor_data={})
    mod("geometry_msgs", msg=mod("geometry_msgs.msg", Twist=cls("Twist")))
    mod("nav_msgs", msg=mod("nav_msgs.msg", Odometry=cls("Odometry")))
    mod("sensor_msgs", msg=mod("sensor_msgs.msg", LaserScan=cls("LaserScan"), CameraInfo=cls("CameraInfo"),
                               CompressedImage=cls("CompressedImage")))
    mod("std_msgs", msg=mod("std_msgs.msg", Empty=cls("Empty"), String=cls("String")))
    return mods


@pytest.fixture
def ros(monkeypatch):
    for k, v in _install_fakes().items():
        monkeypatch.setitem(sys.modules, k, v)
    for k in [k for k in sys.modules if k.startswith("turtlebowl.") and k.endswith("_node")]:
        monkeypatch.delitem(sys.modules, k)
    yield
    for k in [k for k in sys.modules if k.startswith("turtlebowl.") and k.endswith("_node")]:
        del sys.modules[k]


def test_safety_node(ros):
    import turtlebowl.safety_node as sn
    n = sn.SafetyNode()
    assert set(n.subs) == {"/bowl/cmd_vel_raw", "/scan", "/bowl/estop", "/bowl/resume"}
    assert set(n.pubs) == {"/cmd_vel", "/bowl/safety"}
    n.subs["/bowl/cmd_vel_raw"][1](Msg(linear=types.SimpleNamespace(x=1.0), angular=types.SimpleNamespace(z=0.0)))
    for _, cb in n.timers[:1]:
        cb()
    out = n.pubs["/cmd_vel"].sent[-1]
    assert out.linear.x == pytest.approx(0.22)
    n.subs["/bowl/estop"][1](Msg())
    n.timers[0][1]()
    assert n.pubs["/cmd_vel"].sent[-1].linear.x == 0.0
    n.subs["/scan"][1](Msg(ranges=(0.1, 1.0), angle_min=0.0, angle_increment=0.01))
    n.timers[1][1]()
    st = json.loads(n.pubs["/bowl/safety"].sent[-1].data)
    assert st["reason"] == "estop"
    n.subs["/bowl/resume"][1](Msg())
    sn.main()                                                  # runs against the fakes: init, spin, zero publish, shutdown


def test_preflight_node(ros, monkeypatch):
    import turtlebowl.preflight_node as pn
    n = pn.PreflightNode()
    n.listen_s = 0.0
    sub = lambda t: n.subs[t][1]
    for _ in range(3):
        sub("/odom")(Msg())
        sub("/scan")(Msg())
        sub("/bowl/state")(Msg())
        sub("/bowl/detections")(Msg(data=json.dumps(dict(ball=None, pins=[{"x": 1}]))))
        sub("/image_raw/compressed")(Msg(header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=0, nanosec=0)), data=b"x"))
    sub("/camera_info")(Msg(k=[500, 0, 321, 0, 500, 240, 0, 0, 1], width=640, height=480))
    m = n.measurements()
    assert m["info"]["fx"] == 500.0 and m["last_det"]["pins"] and m["cmd_vel_subs"] == 1 and m["brightness"] is None
    n.check_done()
    assert n.done and n.code == 0                              # no FAIL rows (the b'x' frame only gives a brightness WARN)
    codes = []
    monkeypatch.setattr(pn.sys, "exit", codes.append)
    monkeypatch.setattr(pn.rclpy, "spin_once", lambda node, timeout_sec=0: setattr(node, "done", True))
    pn.main()
    assert codes == [1]                                         # code is 1 until the table has been printed


def test_grab_frame_node(ros, tmp_path, monkeypatch):
    import turtlebowl.grab_frame_node as gn
    monkeypatch.setattr(gn.time, "time", lambda: 100.0)
    FakeNode.INIT_PARAMS = dict(out_dir=str(tmp_path / "f"), n=2, period_s=1.0)
    n = gn.GrabFrameNode()
    FakeNode.INIT_PARAMS = {}
    img = lambda: Msg(format="bgr8; jpeg compressed bgr8", data=b"\xff\xd8abc")
    n.subs["/image_raw/compressed"][1](img())
    assert not n.done
    n.subs["/image_raw/compressed"][1](img())                  # same instant: skipped by period_s
    assert n.saved == 1
    monkeypatch.setattr(gn.time, "time", lambda: 102.0)
    n.subs["/image_raw/compressed"][1](img())
    n.subs["/camera_info"][1](Msg(k=[500, 0, 321, 0, 500, 240, 0, 0, 1], d=[0.1, 0, 0, 0, 0], width=640, height=480))
    assert n.done and n.saved == 2
    assert (tmp_path / "f" / "frame_1.jpg").read_bytes() == b"\xff\xd8abc"
    info = json.load(open(tmp_path / "f" / "camera_info.json"))
    assert info["K"][2] == 321.0 and info["width"] == 640 and len(info["D"]) == 5
    n.nag()
    monkeypatch.setattr(gn.rclpy, "spin_once", lambda node, timeout_sec=0: setattr(node, "done", True))
    gn.main()


# ----------------------------------------------------------------------------- launch file with fake launch modules
class Rec:
    def __init__(self, *a, **kw):
        self.a, self.kw = a, kw


def _load_launch(monkeypatch):
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    class LC:
        values = {}

        def __init__(self, k): self.k = k
        def perform(self, ctx): return self.values[self.k]

    mod("ament_index_python", packages=None)
    mod("ament_index_python.packages", get_package_share_directory=lambda p: "/share")
    mod("launch", LaunchDescription=lambda xs: xs)
    mod("launch.actions", DeclareLaunchArgument=Rec, ExecuteProcess=type("ExecuteProcess", (Rec,), {}),
        LogInfo=type("LogInfo", (Rec,), {}), OpaqueFunction=Rec)
    mod("launch.substitutions", LaunchConfiguration=LC)
    mod("launch_ros", actions=None)
    mod("launch_ros.actions", Node=type("Node", (Rec,), {}))
    spec = importlib.util.spec_from_file_location("bat_real_launch", os.path.join(ROOT, "launch", "bat_real.launch.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, LC


def _by_name(nodes):
    return {n.kw.get("name") or "record": n.kw for n in nodes if "name" in n.kw or "cmd" in n.kw}


def test_launch_file(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    m, LC = _load_launch(monkeypatch)
    assert len(m.generate_launch_description()) == 6
    pf = tmp_path / "p.yaml"
    pf.write_text("bowl_perception:\n  ros__parameters:\n    cam_x: 0.05\n    cam_z: 0.06\n    cam_pitch_up_deg: 10.0\n")
    assert m.camera_params(str(pf)) == dict(cam_x=0.05, cam_y=0.0, cam_z=0.06, cam_pitch_up_deg=10.0, cam_roll_deg=0.0)
    assert m.camera_params("/nonexistent")["cam_z"] == 0.045
    LC.values = dict(params_file=str(pf), speed_scale="0.5", record="true", use_safety="true", namespace="")
    nodes = _by_name(m.setup(None))
    assert nodes["bowler"]["remappings"] == [("/cmd_vel", "/bowl/cmd_vel_raw")]
    assert nodes["safety"]["parameters"] == [dict(speed_scale=0.5)]
    assert nodes["camera_tf"]["arguments"][nodes["camera_tf"]["arguments"].index("--z") + 1] == "0.06"
    assert "record" in nodes and "/bowl/cmd_vel_raw" in nodes["record"]["cmd"] and os.path.isdir("bags")
    LC.values.update(namespace="/tb3_1", use_safety="false", record="false")
    nodes = _by_name(m.setup(None))
    assert nodes["bowler"]["remappings"] == [("/odom", "/tb3_1/odom"), ("/scan", "/tb3_1/scan"), ("/cmd_vel", "/tb3_1/cmd_vel")]
    assert nodes["bowl_perception"]["parameters"][1]["image_topic"] == "/tb3_1/image_raw/compressed"
    assert "safety" not in nodes
    LC.values.update(namespace="", use_safety="true")
    assert nodes["bowl_perception"]["parameters"][0] == str(pf)
