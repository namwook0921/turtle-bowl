"""Render the U carriage on the ROBOTIS Burger mesh (MuJoCo offscreen) -> out/renders/*.png

    python -I render.py        (after `python u.py`; on macOS use plain python, not mjpython)

The U is on the robot's left. The blue ball sits in it against the back plate, its centre on the wheel-axle line.
"""
from pathlib import Path

import sys

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))   # `python -I` leaves the script's folder off the path
import u  # noqa: E402

HERE = Path(__file__).resolve().parent
MESHES = HERE.parent / "turtlebot3_burger" / "meshes"
PART = HERE / "out" / "stl_robot_frame"
OUT = HERE / "out" / "renders"
BALL_R = u.BALL_R / 1000.0
BALL = (0.0, u.U_CENTRE / 1000.0, BALL_R)
def cam(name, pos, target, extent=None, fovy_deg=None):
    """Camera at `pos` looking at `target`: orthographic with image height `extent` (metres),
    or perspective with vertical field of view `fovy_deg`."""
    pos, target = np.array(pos, float), np.array(target, float)
    f = (target - pos) / np.linalg.norm(target - pos)
    up = np.array([1.0, 0, 0]) if abs(f[2]) > 0.99 else np.array([0, 0, 1.0])
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    lens = f'projection="orthographic" fovy="{extent}"' if fovy_deg is None else f'fovy="{fovy_deg}"'
    return (f'<camera name="{name}" {lens} pos="{pos[0]} {pos[1]} {pos[2]}" '
            f'xyaxes="{r[0]:.5f} {r[1]:.5f} {r[2]:.5f} {u[0]:.5f} {u[1]:.5f} {u[2]:.5f}"/>')


CAMERAS = [
    cam("iso", (0.75, 0.95, 0.70), (0.0, 0.13, 0.07), 0.42),
    cam("top", (0.0, 0.10, 2.0), (0.0, 0.10, 0.0), 0.50),
    cam("front", (2.0, 0.13, 0.07), (0.0, 0.13, 0.07), 0.33),
    cam("rear", (-2.0, 0.13, 0.07), (0.0, 0.13, 0.07), 0.33),
    cam("side", (0.0, 2.0, 0.07), (0.0, 0.0, 0.07), 0.33),
    cam("hero", (0.70, 0.55, 0.36), (-0.02, 0.13, 0.06), fovy_deg=30),
]
XML = f"""
<mujoco>
  <visual>
    <global offwidth="1600" offheight="1200"/>
    <headlight ambient="0.42 0.42 0.42" diffuse="0.55 0.55 0.55" specular="0.05 0.05 0.05"/>
    <quality offsamples="8" shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1="0.96 0.96 0.95" rgb2="0.96 0.96 0.95" width="32" height="32"/>
    <mesh name="base" file="{MESHES / 'burger_base.stl'}" scale="0.001 0.001 0.001"/>
    <mesh name="tire_l" file="{MESHES / 'left_tire.stl'}" scale="0.001 0.001 0.001"/>
    <mesh name="tire_r" file="{MESHES / 'right_tire.stl'}" scale="0.001 0.001 0.001"/>
    <mesh name="lds" file="{MESHES / 'lds.stl'}" scale="0.001 0.001 0.001"/>
    <mesh name="ucar" file="{PART / 'u_carriage.stl'}" scale="0.001 0.001 0.001"/>
  </asset>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <light pos="0.6 -0.8 1.5" dir="-0.4 0.5 -1" diffuse="0.35 0.35 0.35" castshadow="true"/>
    <geom type="plane" size="0 0 0.01" rgba="0.94 0.94 0.92 1"/>
    <!-- URDF placement: base_link is 10 mm above base_footprint, base mesh origin is 32 mm behind it -->
    <geom type="mesh" mesh="base" pos="-0.032 0 0.010" rgba="0.52 0.54 0.57 1"/>
    <geom type="mesh" mesh="tire_l" pos="0 0.08 0.033" rgba="0.14 0.14 0.14 1"/>
    <geom type="mesh" mesh="tire_r" pos="0 -0.08 0.033" rgba="0.14 0.14 0.14 1"/>
    <geom type="mesh" mesh="lds" pos="-0.032 0 0.182" rgba="0.22 0.22 0.27 1"/>
    <geom type="mesh" mesh="ucar" rgba="0.93 0.45 0.10 1"/>
    <geom name="ball" type="sphere" size="{BALL_R}" pos="{BALL[0]} {BALL[1]} {BALL[2]}" rgba="0.15 0.3 0.85 0.55"/>
    {' '.join(CAMERAS)}
  </worldbody>
</mujoco>"""


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 1200, 1600)
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    for i in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        model.geom_rgba[ball, 3] = 0.55
        renderer.update_scene(data, camera=name)
        Image.fromarray(renderer.render()).save(OUT / f"{name}.png")
        print("wrote", OUT / f"{name}.png")
