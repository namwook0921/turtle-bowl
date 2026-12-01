"""Section drawings of the clamp on the robot mesh -> out/renders/clamp_sections.png

    python -I draw_clamp.py     (after `python bat.py`)

Grey = ROBOTIS mesh, orange = bat mount. Frame: base_footprint, mm.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
MESHES = HERE.parent / "turtlebot3_burger" / "meshes"
OUT = HERE / "out" / "renders"


def section(ax, mesh, origin, normal, axes, **kw):
    sec = mesh.section(plane_origin=origin, plane_normal=normal)
    if sec is None:
        return
    for ent in sec.entities:
        p = sec.vertices[ent.points]
        ax.plot(p[:, axes[0]], p[:, axes[1]], **kw)


if __name__ == "__main__":
    robot = trimesh.load(MESHES / "burger_base.stl", force="mesh")
    robot.apply_translation([-32.0, 0.0, 10.0])
    tire = trimesh.load(MESHES / "right_tire.stl", force="mesh")
    tire.apply_translation([0.0, -80.0, 33.0])
    mount = trimesh.load(HERE / "out" / "stl_robot_frame" / "bat_mount.stl", force="mesh")
    grey, orange = dict(color="0.35", lw=1.0), dict(color="#e8590c", lw=1.6)

    fig, axs = plt.subplots(2, 2, figsize=(15, 11))
    plans = [(97.0, "Plan at z = 97 (lower half of plate 3): bottom jaw is under lug A"),
             (102.0, "Plan at z = 102 (upper half of plate 3): top jaw is over lug B")]
    for ax, (z, title) in zip(axs[0], plans):
        section(ax, robot, [0, 0, z], [0, 0, 1], (0, 1), **grey)
        jaw_z = 93.0 if z < 99 else 106.0
        section(ax, mount, [0, 0, jaw_z], [0, 0, 1], (0, 1), **orange)
        for name, x in (("A", -44.0), ("B", -20.0)):
            ax.plot(x, -64.0, "k+", ms=12)
            ax.annotate(f"lug {name}", (x, -64.0), (x - 3, -55.5), fontsize=10)
        ax.annotate("standoff", (-8, -64), (-6, -55.5), fontsize=9, color="0.35")
        ax.annotate("standoff", (-56, -64), (-66, -55.5), fontsize=9, color="0.35")
        ax.set(xlim=(-70, 18), ylim=(-100, -48), aspect="equal", title=title, xlabel="x (forward) mm", ylabel="y mm")
        ax.grid(True, lw=0.3)
    cuts = [(-44.0, "Section at x = -44 (lug A): screw from the top, nut under the bottom jaw"),
            (-20.0, "Section at x = -20 (lug B): screw from below, nut on top of the top jaw")]
    for ax, (x, title) in zip(axs[1], cuts):
        section(ax, robot, [x, 0, 0], [1, 0, 0], (1, 2), **grey)
        section(ax, tire, [x, 0, 0], [1, 0, 0], (1, 2), **grey)
        section(ax, mount, [x, 0, 0], [1, 0, 0], (1, 2), **orange)
        ax.axvline(-64.0, color="k", lw=0.6, ls="-.")
        ax.set(xlim=(-100, -48), ylim=(40, 118), aspect="equal", title=title, xlabel="y mm", ylabel="z (up) mm")
        ax.grid(True, lw=0.3)
    fig.suptitle("Bat mount clamp on the 3rd waffle-plate layer (grey: ROBOTIS mesh, orange: bat_mount)")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "clamp_sections.png", dpi=80)
    print("wrote", OUT / "clamp_sections.png")
