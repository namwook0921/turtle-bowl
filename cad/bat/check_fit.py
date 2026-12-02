"""Check the bat against the real robot geometry and against the printer.

    python -I check_fit.py        (-I because it parses downloaded mesh files)

1. Fit: samples the ROBOTIS Burger mesh densely around the bat and measures, per robot
   component, how far it is from each printed part (negative = the parts collide).
2. Fasteners: the lug holes line up with the clamp holes and the screw/driver paths are free.
3. Print: bed footprint, faces that overhang more than 45 deg, mass estimate.

Exits non-zero if any check fails. All numbers are in mm, in the base_footprint frame.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # our own model file; the mesh directory is never on the path
import bat  # noqa: E402

MESHES = HERE.parent / "turtlebot3_burger" / "meshes"
BED = (180.0, 180.0, 180.0)            # smallest bed we want to fit (Bambu A1 mini / Prusa Mini)
SAMPLE_SPACING = 0.2                   # mm between robot surface samples
NEAR = 0.8                             # robot samples closer than this to a part get an exact distance
FAR = 8.0                              # components further than this from a part are not reported
PLA_DENSITY, WALL, INFILL = 1.24, 1.6, 0.20   # recommended print settings (4 walls, 20 %)

failures: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {label}{' : ' + detail if detail else ''}")
    if not ok:
        failures.append(label)


def to_mesh(part) -> trimesh.Trimesh:
    verts, tris = part.tessellate(0.01, 0.1)
    m = trimesh.Trimesh([(v.X, v.Y, v.Z) for v in verts], tris, process=True)
    return m


def load_robot() -> dict[str, trimesh.Trimesh]:
    """Robot components in the base_footprint frame (placement from turtlebot3_burger.urdf)."""
    base = trimesh.load(MESHES / "burger_base.stl", force="mesh", process=True)
    base.apply_translation([-32.0, 0.0, 10.0])
    groups: dict[str, list[trimesh.Trimesh]] = {}
    for c in base.split(only_watertight=False):
        lo, hi = c.bounds
        ext = hi - lo
        if len(c.faces) == 4184:
            name = f"waffle plate, layer {int(round((lo[2] - 10) / 47.5)) + 1}"
        elif ext[2] > 20 and ext[0] < 8 and ext[1] < 8:
            name = "plate standoffs"
        elif len(c.faces) == 7876:
            name = "wheel motors"
        else:
            name = "other base parts (screws, boards, ...)"
        groups.setdefault(name, []).append(c)
    robot = {k: trimesh.util.concatenate(v) for k, v in groups.items()}
    for side, y in (("left", 80.0), ("right", -80.0)):
        tire = trimesh.load(MESHES / f"{side}_tire.stl", force="mesh", process=True)
        tire.apply_translation([0.0, y, 33.0])
        robot[f"{side} wheel"] = tire
    lds = trimesh.load(MESHES / "lds.stl", force="mesh", process=True)
    lds.apply_translation([-32.0, 0.0, 182.0])
    robot["lidar"] = lds
    return robot


def samples_near(mesh: trimesh.Trimesh, lo, hi, margin=8.0) -> np.ndarray:
    """Dense, deterministic surface samples of `mesh` inside the box [lo-margin, hi+margin]."""
    tri = mesh.triangles
    keep = np.all(tri.max(axis=1) >= lo - margin, axis=1) & np.all(tri.min(axis=1) <= hi + margin, axis=1)
    if not keep.any():
        return np.zeros((0, 3))
    sub = mesh.submesh([np.nonzero(keep)[0]], append=True)
    n = int(sub.area / SAMPLE_SPACING ** 2) + 1
    pts, _ = trimesh.sample.sample_surface(sub, n, seed=0)
    pts = np.vstack([pts, sub.vertices])
    inside = np.all(pts >= lo - margin, axis=1) & np.all(pts <= hi + margin, axis=1)
    return pts[inside]


def cylinder_hits(pts: np.ndarray, x, y, z0, z1, d) -> int:
    """How many robot samples lie inside a vertical cylinder (a screw, washer or driver path)."""
    r = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
    return int(np.sum((r < d / 2) & (pts[:, 2] > z0) & (pts[:, 2] < z1)))


def main() -> int:
    built = {n: fn() for n, fn in bat.PARTS.items()}
    parts = {n: built[n] for n in bat.ASSEMBLY}
    meshes = {n: to_mesh(p) for n, p in parts.items()}
    robot = load_robot()

    print("\n1. Fit against the robot mesh (gap in mm; negative = collision)")
    for n, m in meshes.items():
        check(m.is_watertight, f"{n} mesh is watertight")
    all_pts = []
    for pname, pm in meshes.items():
        prox = trimesh.proximity.ProximityQuery(pm)
        # coarse distance from a KD-tree of part-surface samples; exact distance only close in
        surf, _ = trimesh.sample.sample_surface(pm, int(pm.area / 0.2 ** 2), seed=0)
        tree = cKDTree(np.vstack([surf, pm.vertices]))
        for rname, rm in sorted(robot.items()):
            pts = samples_near(rm, *pm.bounds)
            if len(pts) == 0:
                continue
            all_pts.append(pts)
            gap, _ = tree.query(pts, distance_upper_bound=FAR, workers=-1)   # inf beyond FAR
            near = gap < NEAR
            if near.any():
                gap[near] = -prox.signed_distance(pts[near])    # trimesh: positive inside -> flip
            # a robot surface cannot get deep inside a part without also passing within NEAR of
            # its skin, but spot-check the far samples anyway
            far = np.nonzero(~near)[0][::200]
            if len(far) and pm.contains(pts[far]).any():
                gap[far] = -gap[far]
            i = int(np.argmin(gap))
            if not np.isfinite(gap[i]):
                continue
            where = "at (%.0f, %.0f, %.0f)" % tuple(pts[i])
            check(gap[i] > 0.02, f"{pname} vs {rname}", f"min gap {gap[i]:.2f} {where}")
    pts = np.vstack(all_pts)

    a = parts["bat_mount"] & parts["bat_outer"]
    check(a is None or a.volume < 1e-3, "bat_mount and bat_outer do not overlap",
          f"touching, distance {parts['bat_mount'].distance_to(parts['bat_outer']):.2f}")

    print("\n2. Fasteners")
    base = robot["waffle plate, layer 3"]
    for label, x in (("A", bat.LUG_A_X), ("B", bat.LUG_B_X)):
        v = base.vertices
        ring = v[np.abs(np.hypot(v[:, 0] - x, v[:, 1] + bat.LUG_HOLE_U) - 1.6) < 0.05]
        cx, cy = ring[:, 0].mean(), ring[:, 1].mean()
        check(np.hypot(cx - x, cy + bat.LUG_HOLE_U) < 0.1, f"lug hole {label} is where the clamp hole is",
              f"mesh hole centre ({cx:.2f}, {cy:.2f}), dia 3.2")
        # (inside the plate the mesh models the 3.2 mm hole as a square, so only test a 2 mm core there)
        z_lo, z_hi = bat.PLATE_Z0 - 0.5, bat.PLATE_Z0 + bat.PLATE_T + 0.5
        hits = (cylinder_hits(pts, x, -bat.LUG_HOLE_U, 60, z_lo, 3.0) + cylinder_hits(pts, x, -bat.LUG_HOLE_U, z_lo, z_hi, 2.0)
                + cylinder_hits(pts, x, -bat.LUG_HOLE_U, z_hi, 140, 3.0))
        check(hits == 0, f"M3 screw {label} passes freely")
    top, bot = bat.PLATE_Z0 + bat.PLATE_T, bat.PLATE_Z0
    xa, xb, y = bat.LUG_A_X, bat.LUG_B_X, -bat.LUG_HOLE_U
    check(cylinder_hits(pts, xa, y, bot + bat.LUG_T + 0.1, top, 7.0) == 0, "room for screw head + 7 mm washer on top of lug A")
    check(cylinder_hits(pts, xa, y, top, 140, 6.0) == 0, "hex key reaches screw A from above")
    check(cylinder_hits(pts, xb, y, bot, top - bat.LUG_T - 0.1, 7.0) == 0, "room for screw head + 7 mm washer under lug B")
    check(cylinder_hits(pts, xb, y, 60, bot, 6.0) == 0, "hex key reaches screw B from below")
    mm = meshes["bat_mount"]
    for label, x, z0, z1, d in (("A (from above)", xa, top, 140, 6.0), ("B (from below)", xb, 60, bot, 6.0)):
        r = np.hypot(mm.vertices[:, 0] - x, mm.vertices[:, 1] - y)
        blocked = np.sum((r < d / 2 - 0.3) & (mm.vertices[:, 2] > z0 + 0.3) & (mm.vertices[:, 2] < z1))
        check(blocked == 0, f"the mount itself does not cover screw {label}")

    print("\n3. Bat geometry (what the planner needs)")
    lo = np.min([m.bounds[0] for m in meshes.values()], axis=0)
    hi = np.max([m.bounds[1] for m in meshes.values()], axis=0)
    check(abs(-lo[1] - bat.TIP_R) < 0.01, "tip radius", f"{-lo[1]:.1f} mm from the wheel-axle centre (bat_length)")
    blade = meshes["bat_outer"].bounds
    check(abs(blade[1][0] - bat.FACE_X) < 0.01, "strike face", f"flat, at x = +{blade[1][0]:.1f} mm (bat_half_thick)")
    d_lo, d_hi = bat.BALL_D_RANGE
    check(blade[0][2] <= d_lo / 2 - 6 and blade[1][2] >= d_hi / 2 + 6, "blade height",
          f"{blade[0][2]:.0f} to {blade[1][2]:.0f} mm above the floor: at least 6 mm of blade above and below "
          f"the centre of any ball from {d_lo:.0f} to {d_hi:.0f} mm")
    check(lo[2] >= 10.0, "floor clearance", f"{lo[2]:.0f} mm")
    check(bat.BLADE_ROOT_U + 60 < bat.HIT_R < bat.TIP_R - 40, "hit radius",
          f"{bat.HIT_R:.0f} mm from the axle centre, {bat.TIP_R - bat.HIT_R:.0f} mm in from the tip")

    print("\n4. Printability (orientation as exported to out/stl_print)")
    total_g = 0.0
    for name in bat.PARTS:
        part = built[name]
        pm = to_mesh(bat.print_oriented(name, part))
        size = pm.extents
        fits = size[0] <= BED[0] and size[1] <= BED[1] and size[2] <= BED[2]
        check(fits, f"{name} fits a {BED[0]:.0f} x {BED[1]:.0f} bed", f"{size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} tall")
        # faces pointing more than 45 deg below horizontal that are not sitting on the bed
        steep = (-pm.face_normals[:, 2] > 0.72) & (pm.triangles_center[:, 2] > 0.05)
        # the edge fillet that touches the bed starts out flat: its lowest slice is steeper than 45 deg
        band_top = bat.EDGE_R * (1 - np.cos(np.pi / 4)) + 0.1
        bed_fillet = steep & (pm.triangles[:, :, 2].max(axis=1) < band_top)
        down = steep & ~bed_fillet
        worst = 0.0
        if down.any():
            for patch in pm.submesh([np.nonzero(down)[0]], append=True).split(only_watertight=False):
                worst = max(worst, float(min(patch.extents[0], patch.extents[1])))
        check(worst <= 6.0, f"{name} needs no supports",
              f"{pm.area_faces[down].sum():.0f} mm2 of small bridges (holes, nut slots), widest span {worst:.1f} mm")
        if bed_fillet.any():
            h = float(pm.triangles[bed_fillet][:, :, 2].max())
            print(f"  [note] {name}: the {bat.EDGE_R:.0f} mm fillet on the bed-side edge overhangs more than 45 deg "
                  f"for its first {h:.1f} mm ({h / 0.2:.0f} layers); it prints without support but that edge comes out a little rough")
        shell = min(part.volume, part.area * WALL)
        grams = PLA_DENSITY * (shell + INFILL * (part.volume - shell)) / 1000.0
        if name in bat.ASSEMBLY:
            total_g += grams
        print(f"         {name}: about {grams:.0f} g of PLA at {WALL} mm walls, {INFILL:.0%} infill")
    print(f"         bat total: about {total_g:.0f} g printed + 4 screws/nuts (the sim's BatSpec.mass should match)")

    print(f"\n{'ALL CHECKS PASSED' if not failures else 'FAILED: ' + '; '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
