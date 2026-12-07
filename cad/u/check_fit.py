"""Check the side-carriage U (left side) against the real robot geometry and against the printer.

    python -I check_fit.py        (-I because it parses downloaded mesh files)

Same method as ../bat/check_fit.py (its helpers are reused): distances to every robot
component, the screw paths, printability. Plus the numbers the planner needs from the U.
Exits non-zero if any check fails. All numbers are in mm, in the base_footprint frame.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BAT_DIR = HERE.parent / "bat"
sys.path.insert(0, str(BAT_DIR))
_spec = importlib.util.spec_from_file_location("bat_check_fit", BAT_DIR / "check_fit.py")
cf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cf)
import bat  # noqa: E402
import u  # noqa: E402

check = cf.check
WHEEL_MIN_GAP = 1.5      # the tyre turns, flexes and wobbles: keep this much air at the closest point


def main() -> int:
    part = u.u_carriage()
    pm = cf.to_mesh(part)
    robot = cf.load_robot()

    print("\n1. Fit against the robot mesh (gap in mm; negative = collision)")
    check(pm.is_watertight, "u_carriage mesh is watertight")
    surf, _ = trimesh.sample.sample_surface(pm, int(pm.area / 0.2 ** 2), seed=0)
    tree = cKDTree(np.vstack([surf, pm.vertices]))
    prox = trimesh.proximity.ProximityQuery(pm)
    all_pts = []
    for rname, rm in sorted(robot.items()):
        pts = cf.samples_near(rm, *pm.bounds)
        if len(pts) == 0:
            continue
        all_pts.append(pts)
        gap, _ = tree.query(pts, distance_upper_bound=cf.FAR, workers=-1)
        near = gap < cf.NEAR
        if near.any():
            gap[near] = -prox.signed_distance(pts[near])
        far = np.nonzero(~near)[0][::200]
        if len(far) and pm.contains(pts[far]).any():
            gap[far] = -gap[far]
        i = int(np.argmin(gap))
        if not np.isfinite(gap[i]):
            continue
        need = WHEEL_MIN_GAP if "wheel" in rname and "motor" not in rname else 0.02
        check(gap[i] > need, f"u_carriage vs {rname}", f"min gap {gap[i]:.2f} at (%.0f, %.0f, %.0f)" % tuple(pts[i]))
    pts = np.vstack(all_pts)

    print("\n2. Fasteners (left plate lugs)")
    base = robot["waffle plate, layer 3"]
    y = bat.LUG_HOLE_U                      # left side: +y
    for label, x in (("upper lug x=%.0f" % u.LUG_UP_X, u.LUG_UP_X), ("lower lug x=%.0f" % u.LUG_LOW_X, u.LUG_LOW_X)):
        v = base.vertices
        ring = v[np.abs(np.hypot(v[:, 0] - x, v[:, 1] - y) - 1.6) < 0.05]
        cx, cy = ring[:, 0].mean(), ring[:, 1].mean()
        check(np.hypot(cx - x, cy - y) < 0.1, f"hole in the {label} is where the clamp hole is")
        z_lo, z_hi = bat.PLATE_Z0 - 0.5, bat.PLATE_Z0 + bat.PLATE_T + 0.5
        hits = (cf.cylinder_hits(pts, x, y, 60, z_lo, 3.0) + cf.cylinder_hits(pts, x, y, z_lo, z_hi, 2.0)
                + cf.cylinder_hits(pts, x, y, z_hi, 140, 3.0))
        check(hits == 0, f"M3 screw in the {label} passes freely")
    top, bot = bat.PLATE_Z0 + bat.PLATE_T, bat.PLATE_Z0
    xu, xl = u.LUG_UP_X, u.LUG_LOW_X
    check(cf.cylinder_hits(pts, xl, y, bot + bat.LUG_T + 0.1, top, 7.0) == 0, "room for screw head + 7 mm washer on top of the lower lug")
    check(cf.cylinder_hits(pts, xl, y, top, 140, 6.0) == 0, "hex key reaches the lower-lug screw from above (robot parts)")
    check(cf.cylinder_hits(pts, xu, y, bot, top - bat.LUG_T - 0.1, 7.0) == 0, "room for screw head + 7 mm washer under the upper lug")
    check(cf.cylinder_hits(pts, xu, y, 60, bot, 6.0) == 0, "hex key reaches the upper-lug screw from below (robot parts)")
    for label, x, z0, z1, d in (("lower lug, from above", xl, top, 140, 6.0), ("upper lug, from below", xu, 60, bot - (bat.JAW_T), 6.0)):
        r = np.hypot(pm.vertices[:, 0] - x, pm.vertices[:, 1] - y)
        blocked = np.sum((r < d / 2 - 0.3) & (pm.vertices[:, 2] > z0 + 0.3) & (pm.vertices[:, 2] < z1))
        check(blocked == 0, f"the U itself does not cover the screw ({label})")

    print("\n3. What the planner and the sim expect of the U")
    ball_r = u.BALL_R
    # inside the U at the ball's centre height: the U's solid between the walls and in front of the back plate
    def solid(x, uu, z):
        return bool(pm.contains([[x, uu, z]])[0])
    cz = ball_r
    check(not solid(0.0, u.U_CENTRE, cz), "ball position (centre on the axle line) is empty")
    n_hit = sum(solid(x, uu, z) for x in np.linspace(-ball_r + 0.3, ball_r, 12)
                for uu in np.linspace(u.U_CENTRE - ball_r, u.U_CENTRE + ball_r, 12)
                for z in np.linspace(cz - ball_r, cz + ball_r, 12)
                if np.hypot(np.hypot(x, uu - u.U_CENTRE), z - cz) < ball_r - 0.2)
    check(n_hit == 0, "a 65 mm ball sitting against the back plate touches nothing", f"{n_hit} solid samples inside the ball")
    inner = pm.contains([[0.0, uu, cz] for uu in np.linspace(u.U_IN_WALL + 0.1, u.U_OUT_WALL - 0.1, 40)])
    check(not inner.any(), "inside width is clear", f"{2 * u.HALF_IN:.0f} mm, {u.PLAY:.0f} mm of play each side of the ball")
    lo, hi = pm.bounds
    wall = pm.bounds
    check(abs(u.WALL_TOP - 52.0) < 1e-6 or u.BALL_D != 65.0, "wall height", f"{u.WALL_TOP:.0f} mm: {u.WALL_TOP - ball_r:.1f} mm above the ball's centre")
    # lowest point of the printed part that is not clamp
    low = pm.vertices[:, 2].min()
    check(low >= 3.9, "floor clearance", f"{low:.1f} mm (bottom edge of the U above the carpet)")
    # nothing of the U lower than the sim's walls inside the strip beside the wheel
    wheel_u = robot["left wheel"].bounds[1][1]
    check(abs(wheel_u - bat.WHEEL_OUT_U) < 0.2, "left wheel outer face", f"{wheel_u:.1f} mm out")
    check(abs(u.U_CENTRE - 136.6) < 0.05 or u.BALL_D != 65.0, "U centre matches the sim's sidecar y", f"{u.U_CENTRE:.1f} mm out (sim 136.6)")
    reach = hi[0]
    print(f"         front of the lips at x = +{reach:.1f}; outermost point {hi[1]:.1f} mm out (left); rearmost x = {lo[0]:.1f}")

    print("\n4. Printability (orientation as exported to out/stl_print)")
    pp = cf.to_mesh(u.print_oriented(part))
    size = pp.extents
    check(all(size[i] <= cf.BED[i] for i in range(3)), f"u_carriage fits a {cf.BED[0]:.0f} x {cf.BED[1]:.0f} bed",
          f"{size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} tall")
    steep = (-pp.face_normals[:, 2] > 0.72) & (pp.triangles_center[:, 2] > 0.05)
    worst = 0.0
    if steep.any():
        for patch in pp.submesh([np.nonzero(steep)[0]], append=True).split(only_watertight=False):
            worst = max(worst, float(min(patch.extents[0], patch.extents[1])))
        area = pp.area_faces[steep].sum()
    else:
        area = 0.0
    check(worst <= 6.0, "u_carriage needs no supports", f"{area:.0f} mm2 of small bridges (holes, nut slots), widest span {worst:.1f} mm")
    shell = min(part.volume, part.area * cf.WALL)
    grams = cf.PLA_DENSITY * (shell + cf.INFILL * (part.volume - shell)) / 1000.0
    print(f"         u_carriage: about {grams:.0f} g of PLA at {cf.WALL} mm walls, {cf.INFILL:.0%} infill + 2 screws/nuts "
          f"(the sim's u_mass default is 30 g)")

    print(f"\n{'ALL CHECKS PASSED' if not cf.failures else 'FAILED: ' + '; '.join(cf.failures)}")
    return 1 if cf.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
