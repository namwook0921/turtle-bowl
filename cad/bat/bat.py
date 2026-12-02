"""Parametric 3D-printable bat for the TurtleBot3 Burger (tb3 bowling).

Two printed parts, each under 180 mm long so they fit a small print bed:

    bat_mount   clamps onto the edge of the 3rd waffle-plate layer on the robot's
                right side, arches over the right wheel and carries the inner blade
    bat_outer   the outer blade, bolted to the mount with a lap joint

plus `clamp_fit_test`, a 10 g test print of just the clamp.

Coordinate frame (mm) = the URDF `base_footprint`:
    origin = floor point under the centre of the wheel axle
    +X     = robot forward
    +Y     = robot left   (the bat sticks out of the RIGHT side, -Y, like the sim bat)
    +Z     = up, z=0 is the floor
The robot spins CCW to strike, so the bat's +X face is the strike face.

Robot dimensions below were measured from the ROBOTIS mesh in
../turtlebot3_burger/meshes (see ../turtlebot3_burger/README.md). Run

    python bat.py            # writes STEP + STL to ./out

then `python -I check_fit.py` to re-verify the fit against the robot mesh.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from build123d import (Box, Compound, Cylinder, Part, Plane, Polygon, Pos,
                       RegularPolygon, Rot, export_step, export_stl, extrude, fillet)

# --------------------------------------------------------------------------
# 1. Parameters
# --------------------------------------------------------------------------
# ---- Robot facts (stock TurtleBot3 Burger, from the ROBOTIS mesh). Measure
#      your robot before printing: the values marked CHECK matter most.
PLATE_Z0 = 95.0        # CHECK underside of the 3rd waffle-plate layer above the floor
PLATE_T = 9.0          # CHECK waffle plate thickness
LUG_TIP_U = 68.77      # outer face of the plate's edge lugs, distance from the centreline
LUG_HOLE_U = 64.0      # CHECK lug hole centres, distance from the centreline
LUG_T = 4.5            # each lug is half the plate thickness
LUG_A_X = -44.0        # CHECK free "lower" lug (fills the bottom half of the plate thickness)
LUG_B_X = -20.0        # CHECK free "upper" lug (fills the top half), 24 mm in front of A
WHEEL_TOP_Z = 66.0     # top of the tyre
WHEEL_OUT_U = 89.1     # outer face of the right wheel

# ---- Bat spec: same geometry as the sim bat (turtlebowl/sim/tb3_model.py BatSpec)
TIP_R = 350.0          # wheel-axle centre to bat tip = sim `bat_length` 0.35
FACE_X = 10.0          # strike face plane = sim `bat_half_thick` 0.010
BLADE_T = 20.0         # blade thickness (x)
BLADE_Z0, BLADE_Z1 = 12.0, 52.0   # blade bottom / top. 12 mm clears the carpet with the tip sagging a
                                  # little; the ball's centre must sit well inside this band
BALL_D = 65.0          # the ball it is drawn with: a 65 mm street hockey ball (centre 32.5 mm up)
BALL_D_RANGE = (43.0, 70.0)   # ball diameters the blade suits: from a golf ball to a 70 mm toy ball
HIT_R = 260.0          # where along the bat the ball should be struck, from the wheel-axle centre
TIP_FILLET = 6.0       # corner radius of the tip, seen from the front
EDGE_R = 3.0           # fillet on the long edges of the blade and arch (must stay below TIP_FILLET)

# ---- Clamp on the plate edge
EDGE_GAP = 0.15        # spine to lug tips
SLOT_GAP_BELOW = 0.05  # bottom jaw to plate underside
SLOT_GAP_ABOVE = 0.10  # top jaw to plate top (the jaws are offset, so a snug fit still goes on)
JAW_T = 4.5
JAW_TIP_U = 52.0       # how far the jaws reach in over the plate
SPINE_T = 6.0
SPINE_Z0 = 85.0
SPINE_REAR_X = -60.0
BJ_REAR_X = -51.0      # bottom jaw (under lug A): rear end, clear of the standoff at x=-56
BJ_LEAD_X = -24.0      #   45 deg lead-in starts here (keeps the part support-free)
TJ_REAR_X = -37.5      # top jaw (over lug B): stops short of lug A so its screw stays reachable
TJ_LEAD_X = -8.5       #   45 deg lead-in starts here, clear of the standoff at x=-8
CLAMP_HOLE_D = 3.3
NUT_AF = 5.7           # M3 nut pocket, across flats
NUT_POCKET_A = 1.5     # pocket depth under the bottom jaw
NUT_POCKET_B = 2.0     # pocket depth on top of the top jaw

# ---- Arch over the wheel
ARCH_Z0 = WHEEL_TOP_Z + 6.0      # underside of the arch
BLADE_ROOT_U = WHEEL_OUT_U + 5.0  # blade starts this far out
GUSSET_U0, GUSSET_U1 = 100.0, 150.0
BUTTRESS_U = 92.0
BUTTRESS_REAR_X = -58.0

# ---- Lap joint between the two printed parts
LAP_LEN = 45.0
LAP_GAP = 0.3          # butt gaps at both ends of the lap
LAP_X = -3.0           # joint plane: mount tongue is in front (13 mm), outer tongue behind (7 mm)
LAP_HOLE_D = 3.4
LAP_HOLE_END_X = 7.0   # blind hole stops here, leaving a 3 mm unbroken strike face
LAP_BOLT_INSET = 11.5
NUT_SLOT_W, NUT_SLOT_T = 5.8, 2.7
NUT_SLOT_WALL = 2.0    # plastic between the joint plane and the nut

# ---- Derived
SPINE_IN_U = LUG_TIP_U + EDGE_GAP
SPINE_OUT_U = SPINE_IN_U + SPINE_T
SLOT_Z0 = PLATE_Z0 - SLOT_GAP_BELOW            # top face of the bottom jaw
SLOT_Z1 = PLATE_Z0 + PLATE_T + SLOT_GAP_ABOVE  # underside of the top jaw
TOP_Z = SLOT_Z1 + JAW_T
BACK_X = FACE_X - BLADE_T
JAW_DEPTH = SPINE_IN_U - JAW_TIP_U
JOIN = EDGE_R + 0.5    # how far the clamp and buttress run into the arch, past its edge fillet
# split so both printed parts are the same length
LAP_U1 = (TIP_R + JAW_TIP_U + LAP_LEN) / 2     # end of the mount's tongue
LAP_U0 = LAP_U1 - LAP_LEN                      # start of the lap
LAP_BOLTS = ((LAP_U0 + LAP_BOLT_INSET, BLADE_Z0 + 10.0, "down"),   # (u, z, nut slot opens ...)
             (LAP_U1 - LAP_BOLT_INSET, BLADE_Z1 - 10.0, "up"))

# Print orientation: rotation that puts each part's bed face on z=0.
#   mount: strike face (+X) down;  outer: back face (-X) down;  fit test: spine down, jaws up
PRINT_ROT = {"bat_mount": Rot(0, 90, 0), "bat_outer": Rot(0, -90, 0), "clamp_fit_test": Rot(90, 0, 0)}


# --------------------------------------------------------------------------
# helpers: u = -y is the distance out from the robot centreline
# --------------------------------------------------------------------------
def box(x0, x1, u0, u1, z0, z1) -> Part:
    return Pos((x0 + x1) / 2, -(u0 + u1) / 2, (z0 + z1) / 2) * Box(x1 - x0, u1 - u0, z1 - z0)


def prism_x(pts_uz, x0, x1, fillets=()) -> Part:
    """Extrude a (u, z) profile along x. fillets = [((u, z), radius), ...]."""
    sk = Plane.YZ.offset(x0) * Polygon(*[(-u, z) for u, z in pts_uz], align=None)
    for (u, z), r in fillets:
        sk = fillet(sk.vertices().sort_by_distance((x0, -u, z))[0], r)
    return extrude(sk, amount=x1 - x0, dir=(1, 0, 0))   # explicit: filleting can flip the face normal


def prism_z(pts_xu, z0, z1) -> Part:
    """Extrude an (x, u) plan-view profile along z."""
    sk = Plane.XY.offset(z0) * Polygon(*[(x, -u) for x, u in pts_xu], align=None)
    return extrude(sk, amount=z1 - z0, dir=(0, 0, 1))


def hole_z(x, u, z0, z1, d) -> Part:
    return Pos(x, -u, (z0 + z1) / 2) * Cylinder(d / 2, z1 - z0)


def hole_x(u, z, x0, x1, d) -> Part:
    return Pos((x0 + x1) / 2, -u, z) * Rot(0, 90, 0) * Cylinder(d / 2, x1 - x0)


def outline_edges(part: Part, x: float, skip_u=()) -> list:
    """Edges of `part` lying in the plane X = x, minus straight edges sitting at a u in skip_u."""
    out = []
    for e in part.edges():
        bb = e.bounding_box()
        if abs(bb.min.X - x) > 1e-6 or abs(bb.max.X - x) > 1e-6:
            continue
        if any(abs(-bb.min.Y - u) < 1e-6 and abs(-bb.max.Y - u) < 1e-6 for u in skip_u):
            continue
        out.append(e)
    return out


def round_outline(part: Part, skip_u) -> Part:
    """Fillet the outline of the front (strike) and back faces of a blade-like slab."""
    assert EDGE_R < TIP_FILLET, "EDGE_R must be smaller than the profile corner radii"
    return fillet(outline_edges(part, FACE_X, skip_u) + outline_edges(part, BACK_X, skip_u), EDGE_R)


def hex_z(x, u, z0, z1, af, rotation=0.0) -> Part:
    sk = Plane.XY.offset(z0) * Pos(x, -u) * RegularPolygon(af / math.sqrt(3), 6, rotation=rotation)
    return extrude(sk, amount=z1 - z0, dir=(0, 0, 1))


# --------------------------------------------------------------------------
# 2. Parts
# --------------------------------------------------------------------------
def _jaw(rear_x, lead_x, z0, z1) -> Part:
    """Jaw reaching in over the plate; its front end grows out of the spine at 45 deg."""
    return prism_z([(rear_x, SPINE_IN_U + 1), (lead_x, SPINE_IN_U + 1), (lead_x, SPINE_IN_U),
                    (lead_x - JAW_DEPTH, JAW_TIP_U), (rear_x, JAW_TIP_U)], z0, z1)


def clamp() -> Part:
    """Spine + offset jaws: bottom jaw under lug A, top jaw over lug B."""
    spine = box(SPINE_REAR_X, BACK_X + JOIN, SPINE_IN_U, SPINE_OUT_U, SPINE_Z0, TOP_Z)
    bottom = _jaw(BJ_REAR_X, BJ_LEAD_X, SLOT_Z0 - JAW_T, SLOT_Z0)
    top = _jaw(TJ_REAR_X, TJ_LEAD_X, SLOT_Z1, TOP_Z)
    # 1.2 mm chamfers on the jaw mouths so the clamp starts onto the plate easily
    c = 1.2
    bottom -= prism_x([(JAW_TIP_U - 1, SLOT_Z0 + 1), (JAW_TIP_U + c, SLOT_Z0 + 1), (JAW_TIP_U + c, SLOT_Z0),
                       (JAW_TIP_U, SLOT_Z0 - c), (JAW_TIP_U - 1, SLOT_Z0 - c)], BJ_REAR_X - 1, BJ_LEAD_X + 1)
    top -= prism_x([(JAW_TIP_U - 1, SLOT_Z1 - 1), (JAW_TIP_U + c, SLOT_Z1 - 1), (JAW_TIP_U + c, SLOT_Z1),
                    (JAW_TIP_U, SLOT_Z1 + c), (JAW_TIP_U - 1, SLOT_Z1 + c)], TJ_REAR_X - 1, TJ_LEAD_X + 1)
    body = spine + bottom + top
    # bolt A: screw down through lug A into a nut pressed into the underside of the bottom jaw
    body -= hole_z(LUG_A_X, LUG_HOLE_U, SLOT_Z0 - JAW_T - 1, SLOT_Z0 + 1, CLAMP_HOLE_D)
    body -= hex_z(LUG_A_X, LUG_HOLE_U, SLOT_Z0 - JAW_T - 1, SLOT_Z0 - JAW_T + NUT_POCKET_A, NUT_AF, rotation=30)
    # bolt B: screw up through lug B into a nut dropped into the top of the top jaw
    body -= hole_z(LUG_B_X, LUG_HOLE_U, SLOT_Z1 - 1, TOP_Z + 1, CLAMP_HOLE_D)
    body -= hex_z(LUG_B_X, LUG_HOLE_U, TOP_Z - NUT_POCKET_B, TOP_Z + 1, NUT_AF, rotation=15)
    return body


def mount() -> Part:
    """Clamp + arch over the wheel + inner blade + front tongue of the lap joint."""
    arm = prism_x(
        [(SPINE_IN_U, ARCH_Z0), (BLADE_ROOT_U, ARCH_Z0), (BLADE_ROOT_U, BLADE_Z0), (LAP_U1, BLADE_Z0),
         (LAP_U1, BLADE_Z1), (GUSSET_U1, BLADE_Z1), (GUSSET_U0, TOP_Z), (SPINE_IN_U, TOP_Z)],
        BACK_X, FACE_X,
        fillets=[((BLADE_ROOT_U, ARCH_Z0), 4.0), ((GUSSET_U1, BLADE_Z1), 10.0),
                 ((GUSSET_U0, TOP_Z), 6.0), ((BLADE_ROOT_U, BLADE_Z0), 6.0)])
    # round the outline, except the end that butts the outer blade and the face against the plate
    arm = round_outline(arm, skip_u=(LAP_U1, SPINE_IN_U))
    # cut the back half off the last LAP_LEN to leave the front tongue
    arm -= box(BACK_X - 1, LAP_X, LAP_U0, LAP_U1 + 1, BLADE_Z0 - 1, BLADE_Z1 + 1)
    # diagonal brace from the back of the arch to the rear of the clamp
    buttress = prism_z([(BACK_X + JOIN, SPINE_OUT_U - 1), (BACK_X + JOIN, BUTTRESS_U), (BACK_X, BUTTRESS_U),
                        (BUTTRESS_REAR_X, SPINE_OUT_U - 1)], SPINE_Z0, TOP_Z)
    body = arm + clamp() + buttress
    for u, z, opens in LAP_BOLTS:
        body -= hole_x(u, z, LAP_X - 1, LAP_HOLE_END_X, LAP_HOLE_D)
        xs = LAP_X + NUT_SLOT_WALL
        z0, z1 = (BLADE_Z0 - 1, z + 3.4) if opens == "down" else (z - 3.4, BLADE_Z1 + 1)
        body -= box(xs, xs + NUT_SLOT_T, u - NUT_SLOT_W / 2, u + NUT_SLOT_W / 2, z0, z1)
    return body


def outer_blade() -> Part:
    """Outer blade with the rear tongue of the lap joint."""
    u0, u1 = LAP_U0 + LAP_GAP, TIP_R
    body = prism_x([(u0, BLADE_Z0), (u1, BLADE_Z0), (u1, BLADE_Z1), (u0, BLADE_Z1)], BACK_X, FACE_X,
                   fillets=[((u1, BLADE_Z0), TIP_FILLET), ((u1, BLADE_Z1), TIP_FILLET)])
    body = round_outline(body, skip_u=(u0,))      # not the end that butts the mount
    body -= box(LAP_X, FACE_X + 1, LAP_U0, LAP_U1 + LAP_GAP, BLADE_Z0 - 1, BLADE_Z1 + 1)
    for u, z, _ in LAP_BOLTS:
        body -= hole_x(u, z, BACK_X - 1, LAP_X + 1, LAP_HOLE_D)
    return body


def clamp_fit_test() -> Part:
    """Just the clamp (spine + both jaws), to try on the robot before printing the real thing."""
    return clamp() & box(SPINE_REAR_X - 1, TJ_LEAD_X, JAW_TIP_U - 1, SPINE_OUT_U, SPINE_Z0 - 1, TOP_Z + 1)


# --------------------------------------------------------------------------
# 3. Assembly (parts are modelled in place, in the robot frame)
# --------------------------------------------------------------------------
PARTS = {"bat_mount": mount, "bat_outer": outer_blade, "clamp_fit_test": clamp_fit_test}
ASSEMBLY = ("bat_mount", "bat_outer")


def print_oriented(name: str, part: Part) -> Part:
    p = PRINT_ROT[name] * part
    bb = p.bounding_box()
    return Pos(-(bb.min.X + bb.max.X) / 2, -(bb.min.Y + bb.max.Y) / 2, -bb.min.Z) * p


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    for sub in ("step", "stl_print", "stl_robot_frame"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    built = {name: fn() for name, fn in PARTS.items()}
    for name, part in built.items():
        bb = print_oriented(name, part).bounding_box()
        print(f"{name:15s} volume {part.volume / 1000:6.1f} cm3   print footprint "
              f"{bb.size.X:.1f} x {bb.size.Y:.1f} mm, height {bb.size.Z:.1f} mm")
        export_step(part, str(out / "step" / f"{name}.step"))
        export_stl(print_oriented(name, part), str(out / "stl_print" / f"{name}.stl"),
                   tolerance=0.01, angular_tolerance=0.1)
        if name in ASSEMBLY:
            export_stl(part, str(out / "stl_robot_frame" / f"{name}.stl"), tolerance=0.01, angular_tolerance=0.1)
    export_step(Compound(children=[built[n] for n in ASSEMBLY]), str(out / "step" / "bat_assembly.step"))
    # the numbers the sim copies (turtlebowl/sim/tb3_model.py BatSpec; a test compares them), in metres
    vol = sum(built[n].volume for n in ASSEMBLY)
    blade_vol = BLADE_T * (BLADE_Z1 - BLADE_Z0) * (TIP_R - BLADE_ROOT_U)
    spec = dict(tip_r=TIP_R / 1e3, root_r=BLADE_ROOT_U / 1e3, face_x=FACE_X / 1e3, thick=BLADE_T / 1e3,
                z0=BLADE_Z0 / 1e3, z1=BLADE_Z1 / 1e3, hit_r=HIT_R / 1e3, blade_volume_frac=round(blade_vol / vol, 3))
    (out / "bat_spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"lap joint from {LAP_U0:.1f} to {LAP_U1:.1f} mm out; tip at {TIP_R:.0f} mm; wrote {out}")
