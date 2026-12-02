"""The sim robot for the bat: ROBOTIS's own MuJoCo TurtleBot3 Burger plus the printed bat.

The robot comes from `robotis_mujoco_menagerie/robotis_tb3/turtlebot3_burger.xml` (read at
load time, the file is not edited): its bodies, inertials, wheel poses and meshes. Three
things are changed on the way in, because the upstream model is a viewer demo:

  * actuators are dropped. `SimRobot` drives the wheel joints with the firmware-like motor
    model (torque-limited velocity loop); upstream's `kv=0.1` servo reaches about half the
    commanded speed.
  * collision uses primitives (chassis box, wheel cylinders, LDS cylinder) instead of the
    convex hulls of the visual meshes: wheels roll smoothly and the chassis hull does not
    drag on the floor. The meshes are still what gets rendered.
  * names follow `world.py` (base_j, wheel_l_j, wheel_r_j, caster, robot_cam), so `SimRobot`,
    the referee and the ROS node work unchanged.

The bat matches `cad/bat/bat.py` (base_footprint frame: x forward, y left, z up from the
floor): it sticks out of the robot's RIGHT side and its +x face is the strike face, so the
robot swings it by spinning counter-clockwise.
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

TB3_REL = os.path.join("robotis_mujoco_menagerie", "robotis_tb3")
BAT_STL_REL = os.path.join("cad", "bat", "out", "stl_robot_frame")


@dataclass(frozen=True)
class BatSpec:
    """Printed bat, in base_footprint (m). Keep in step with cad/bat/bat.py."""
    tip_r: float = 0.350          # axle centre -> tip (TIP_R)
    root_r: float = 0.0941        # blade starts just outboard of the right wheel (BLADE_ROOT_U)
    face_x: float = 0.010         # strike face plane, ahead of the axle line (FACE_X)
    thick: float = 0.020          # BLADE_T
    z0: float = 0.012             # blade bottom above the floor (BLADE_Z0)
    z1: float = 0.052             # blade top (BLADE_Z1)
    mass: float = 0.146           # both printed parts, PLA, 4 walls + 20 % infill (cad/bat/check_fit.py)
    blade_mass_frac: float = 0.75  # share of the mass that is blade (by volume in the CAD)
    hit_r: float = 0.260          # where along the bat the ball should be struck: from 0.22 to 0.28 m the
                                  # launch direction changes smoothly with radius (config/strike_*.json);
                                  # nearer the tip the ball rolls off the end early and it does not
    friction: float = 0.3         # PLA on a hard ball. UNMEASURED
    dampratio: float = 0.7        # contact damping of the bat (restitution). UNMEASURED

    @property
    def sweep_r(self):
        """Radius of the circle the bat tip sweeps when the robot turns in place."""
        return math.hypot(self.tip_r, self.thick / 2)


def _find_up(rel, env):
    """Locate a repo directory: $env if set, else walk up from this file (works from the
    source tree and from a colcon --symlink-install)."""
    p = os.environ.get(env)
    if p and os.path.isdir(p):
        return p
    d = os.path.dirname(os.path.realpath(__file__))
    for _ in range(10):
        cand = os.path.join(d, rel)
        if os.path.isdir(cand):
            return cand
        d = os.path.dirname(d)
    return None


def tb3_dir():
    d = _find_up(TB3_REL, "TURTLEBOWL_TB3_DIR")
    if d is None:
        raise FileNotFoundError(
            f"ROBOTIS TurtleBot3 MuJoCo model not found: expected {TB3_REL}/ in the repository "
            "(or set TURTLEBOWL_TB3_DIR to the robotis_tb3 folder)")
    return d


def bat_stl_dir():
    return _find_up(BAT_STL_REL, "TURTLEBOWL_BAT_STL_DIR")


def _f(s):
    return [float(v) for v in s.split()]


def build(ws, cam_xml: str, bat: BatSpec | None):
    """Returns (asset_xml, body_xml) for world.build_xml. `cam_xml` is the camera body +
    <camera>, already in base_footprint coordinates."""
    d = tb3_dir()
    root = ET.parse(os.path.join(d, "turtlebot3_burger.xml")).getroot()
    meshdir = os.path.join(d, root.find("compiler").get("meshdir", ""))
    mats = {m.get("name"): m.get("rgba") for m in root.find("asset").findall("material")}
    assets = ""
    for m in root.find("asset").findall("mesh"):
        assets += (f'<mesh name="tb3_{m.get("name")}" file="{os.path.join(meshdir, m.get("file"))}" '
                   f'scale="{m.get("scale")}"/>')
    base = root.find("worldbody/body[@name='base']")

    def inertial(body):
        e = body.find("inertial")
        return "<inertial " + " ".join(f'{k}="{v}"' for k, v in e.attrib.items()) + "/>"

    def visuals(body):
        out = ""
        for g in body.findall("geom"):
            if g.get("class") != "visual":
                continue
            att = f'pos="{g.get("pos")}" ' if g.get("pos") else ""
            att += f'quat="{g.get("quat")}" ' if g.get("quat") else ""
            out += (f'<geom type="mesh" mesh="tb3_{g.get("mesh")}" {att}rgba="{mats.get(g.get("material"), "0.2 0.2 0.2 1")}" '
                    f'contype="0" conaffinity="0" group="2" mass="0"/>')
        return out

    caster = next(g for g in base.findall("geom") if g.get("type") == "sphere")
    L = ws.layout
    qz = (math.cos(L.robot_yaw / 2), math.sin(L.robot_yaw / 2))
    # chassis: the plate stack, 138 x 138 mm, from the first plate (10 mm) to the top plate (151 mm)
    body = (f'<body name="base" pos="{L.robot_xy[0]} {L.robot_xy[1]} 0.0005" quat="{qz[0]:.6f} 0 0 {qz[1]:.6f}">'
            f'<freejoint name="base_j"/>{inertial(base)}{visuals(base)}'
            '<geom name="chassis" type="box" size="0.069 0.069 0.0705" pos="-0.032 0 0.0805" mass="0" group="3"/>'
            '<geom name="lds" type="cylinder" size="0.035 0.019" pos="-0.032 0 0.172" mass="0" group="3"/>'
            f'<geom name="caster" type="sphere" size="{caster.get("size")}" pos="{caster.get("pos")}" mass="0" group="3"/>'
            '<site name="imu" pos="-0.032 0 0.078"/>')
    payload = cam_xml
    if bat is not None:
        payload += _bat_xml(bat)
        stl = bat_stl_dir()
        for part in ("bat_mount", "bat_outer"):
            if stl and os.path.exists(os.path.join(stl, part + ".stl")):
                assets += f'<mesh name="{part}" file="{os.path.join(stl, part + ".stl")}" scale="0.001 0.001 0.001"/>'
                payload += (f'<geom type="mesh" mesh="{part}" rgba="0.15 0.4 0.8 1" contype="0" conaffinity="0" '
                            'group="2" mass="0"/>')
    body += f'<body name="payload">{payload}</body>'
    for side, name in (("left", "wheel_l"), ("right", "wheel_r")):
        w = base.find(f"body[@name='wheel_{side}']")
        body += (f'<body name="{name}" pos="{w.get("pos")}" quat="{w.get("quat")}">{inertial(w)}'
                 f'<joint name="{name}_j" type="hinge" axis="0 0 1" armature="0.005" damping="0.002"/>'
                 f'{visuals(w)}'
                 f'<geom name="{name}" type="cylinder" size="0.033 0.009" mass="0" group="3" '
                 f'friction="{ws.wheel_friction} 0.005 0.0001" condim="6"/></body>')
    return assets, body + "</body>"


def _bat_xml(b: BatSpec):
    """Collision boxes with the bat's mass. The blade is a plain box (the CAD's 3 mm edge
    fillets are not modelled); the drop and the arch over the wheel are there so that
    pins and the ball cannot pass through the mount."""
    stl = bat_stl_dir() is not None
    vis = 'group="3"' if stl else 'rgba="0.15 0.4 0.8 1"'
    con = f'friction="{b.friction} 0.005 0.0001" solref="0.004 {b.dampratio}"'
    hx = b.thick / 2
    xc = b.face_x - hx
    blade_len = b.tip_r - b.root_r
    m_blade = b.mass * b.blade_mass_frac
    m_rest = b.mass - m_blade
    return (
        f'<geom name="bat_blade" type="box" size="{hx:.4f} {blade_len/2:.4f} {(b.z1-b.z0)/2:.4f}" '
        f'pos="{xc:.4f} {-(b.root_r+b.tip_r)/2:.4f} {(b.z0+b.z1)/2:.4f}" mass="{m_blade:.4f}" {con} {vis}/>'
        f'<geom name="bat_drop" type="box" size="{hx:.4f} 0.0055 {(0.108-b.z1)/2:.4f}" '
        f'pos="{xc:.4f} {-(b.root_r+0.0055):.4f} {(0.108+b.z1)/2:.4f}" mass="{m_rest*0.4:.4f}" {con} {vis}/>'
        f'<geom name="bat_arch" type="box" size="{hx:.4f} 0.0127 0.018" '
        f'pos="{xc:.4f} -0.0814 0.090" mass="{m_rest*0.6:.4f}" {con} {vis}/>')


def sidecar_xml(u, mass, t=0.003):
    """The side-carriage U (world.u_geometry for the sidecar mount), in base_footprint: back
    plate, two arms, and flared lips at the mouth so the ball funnels in."""
    zc, hz = (0.004 + u["top"]) / 2, (u["top"] - 0.004) / 2
    ux, uy, hw = u["back_x"], u["y"], u["half_in"]
    xml = (f'<geom name="u_back" class="pla" type="box" size="{t/2} {hw+t:.4f} {hz:.4f}" '
           f'pos="{ux - t/2:.4f} {uy:.4f} {zc:.4f}" mass="{mass*0.3:.4f}"/>')
    a = math.radians(u["lip_deg"])
    for side, sgn in (("l", 1), ("r", -1)):
        xml += (f'<geom name="u_arm_{side}" class="pla" type="box" size="{u["arm_len"]/2:.4f} {t/2} {hz:.4f}" '
                f'pos="{ux + u["arm_len"]/2:.4f} {uy + sgn*(hw + t/2):.4f} {zc:.4f}" mass="{mass*0.25:.4f}"/>'
                f'<geom name="u_lip_{side}" class="pla" type="box" size="{u["lip"]/2:.4f} {t/2} {hz:.4f}" '
                f'pos="{ux + u["arm_len"] + u["lip"]/2*math.cos(a):.4f} '
                f'{uy + sgn*(hw + t/2 + u["lip"]/2*math.sin(a)):.4f} {zc:.4f}" euler="0 0 {sgn*a:.4f}" mass="{mass*0.1:.4f}"/>')
    return xml


def ball_address(b: BatSpec, ball_radius: float, gap: float = 0.0, hit_r: float | None = None):
    """Ball centre in base_footprint when it sits `gap` in front of the strike face at the
    hit radius: (x, y)."""
    return b.face_x + ball_radius + gap, -(hit_r if hit_r is not None else b.hit_r)
