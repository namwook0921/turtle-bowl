"""Render the bat on the ROBOTIS Burger mesh (MuJoCo offscreen) -> out/renders/*.png

    python -I render.py        (after `python bat.py`; on macOS use plain python, not mjpython)

The blue ball sits where the planner puts it for a strike: at the bat's hit radius.
"""
from pathlib import Path

import sys

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))   # `python -I` leaves the script's folder off the path
import bat  # noqa: E402

HERE = Path(__file__).resolve().parent
MESHES = HERE.parent / "turtlebot3_burger" / "meshes"
BAT = HERE / "out" / "stl_robot_frame"
OUT = HERE / "out" / "renders"
BALL_R = bat.BALL_D / 2000.0
BALL = (bat.FACE_X / 1000.0 + BALL_R + 0.004, -bat.HIT_R / 1000.0, BALL_R)   # just ahead of the strike face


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
    cam("iso", (0.75, -0.95, 0.70), (-0.02, -0.15, 0.07), 0.42),
    cam("top", (0.0, -0.14, 2.0), (0.0, -0.14, 0.0), 0.50),
    cam("front", (2.0, -0.16, 0.085), (0.0, -0.16, 0.085), 0.33),
    cam("clamp", (-0.42, -0.62, 0.50), (-0.025, -0.085, 0.092), 0.16),
    cam("rear", (-2.0, -0.16, 0.085), (0.0, -0.16, 0.085), 0.33),
    cam("hero", (0.66, -0.50, 0.34), (-0.03, -0.155, 0.075), fovy_deg=30),
]
FRONT_VIEW_MM = (-380.0, 60.0, -80.0, 250.0)   # y and z range the "front" camera covers
WHEEL_TOP, WHEEL_OUT = 66.0, 89.1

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
    <mesh name="mount" file="{BAT / 'bat_mount.stl'}" scale="0.001 0.001 0.001"/>
    <mesh name="outer" file="{BAT / 'bat_outer.stl'}" scale="0.001 0.001 0.001"/>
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
    <geom type="mesh" mesh="mount" rgba="0.93 0.45 0.10 1"/>
    <geom type="mesh" mesh="outer" rgba="0.98 0.72 0.15 1"/>
    <geom name="ball" type="sphere" size="{BALL_R}" pos="{BALL[0]} {BALL[1]} {BALL[2]}" rgba="0.15 0.3 0.85 0.55"/>
    {' '.join(CAMERAS)}
  </worldbody>
</mujoco>"""

def overview(shots):
    """Hero shot next to the front view with the bat's heights dimensioned -> overview.png"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh

    blade = trimesh.load(BAT / "bat_outer.stl", force="mesh").bounds
    z0, z1 = blade[0][2], blade[1][2]
    mid = bat.BALL_D / 2
    top = trimesh.load(BAT / "bat_mount.stl", force="mesh").bounds[1][2]
    tip = -blade[0][1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(21, 7.8), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax1.imshow(shots["hero"]); ax1.axis("off")
    ax1.set_title("TurtleBot3 Burger with the bat (orange: mount, yellow: outer blade)", fontsize=13)

    ax2.imshow(shots["front"], extent=FRONT_VIEW_MM)
    dim = dict(arrowstyle="<->", color="k", lw=1.4, shrinkA=0, shrinkB=0)
    ax2.axhline(0, color="k", lw=1.0)
    for z in (z0, mid, z1):                                   # guide lines from the axis to the blade
        ax2.plot([FRONT_VIEW_MM[0], -WHEEL_OUT - 5], [z, z], color="k", lw=0.7, ls="--" if z == mid else ":")
    ax2.annotate("", (-200, 0), (-200, z0), arrowprops=dim)
    ax2.text(-194, z0 / 2, f"{z0:.0f} mm off the floor", va="center", fontsize=11)
    ax2.annotate("", (-200, z0), (-200, z1), arrowprops=dict(dim, color="w"))
    ax2.text(-194, (z0 + z1) / 2 + 9, f"{z1 - z0:.0f} mm tall", va="center", color="w", fontsize=11)
    ax2.annotate("", (-tip, -30), (0, -30), arrowprops=dim)
    ax2.text(-tip / 2, -35, f"tip is {tip:.0f} mm from the wheel-axle centre", ha="center", va="top", fontsize=11)
    ax2.plot([0, 0], [-38, 30], color="k", lw=0.8, ls="-.")
    ax2.text(-372, 228, f"Blade: {z0:.0f} to {z1:.0f} mm above the floor.\nDrawn with a {bat.BALL_D:.0f} mm ball (centre {mid:.1f} mm).\n"
                        f"Arch over the wheel: {WHEEL_TOP + 6:.0f} mm (tyre top is {WHEEL_TOP:.0f} mm).\n"
                        f"Top of the mount: {top:.1f} mm.", va="top", fontsize=11,
             bbox=dict(boxstyle="round", fc="w", ec="0.6"))
    ax2.set_xlim(FRONT_VIEW_MM[0], FRONT_VIEW_MM[1]); ax2.set_ylim(-55, FRONT_VIEW_MM[3] - 10)
    ax2.set_xticks([])
    ax2.set_yticks([0, z0, mid, z1, top])
    ax2.set_yticklabels(["0  floor", f"{z0:.0f}  blade bottom", f"{mid:.1f}  ball centre", f"{z1:.0f}  blade top", f"{top:.0f}  top of mount"])
    ax2.set_title("Seen from the front, heights in mm (bat is on the robot's right)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "overview.png", dpi=90)
    print("wrote", OUT / "overview.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 1200, 1600)
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    shots = {}
    for i in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        model.geom_rgba[ball, 3] = 0.0 if name == "hero" else 0.55     # hero shot: robot + bat only
        renderer.update_scene(data, camera=name)
        shots[name] = renderer.render().copy()
        Image.fromarray(shots[name]).save(OUT / f"{name}.png")
        print("wrote", OUT / f"{name}.png")
    overview(shots)
