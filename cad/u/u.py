"""Parametric 3D-printable U (funnel) on a side carriage for the TurtleBot3 Burger.

One printed part, on the robot's LEFT side (the bat is on the right): a Z-jaw clamp on the two
free lug holes of the 3rd waffle plate, a beam that reaches out behind the left wheel, and a U
beside the wheel. The ball sits in the U with its centre on the wheel-axle line, so turning on
the spot slides the U along its own axis; driving forward pushes the ball ahead of the
back plate. The U matches the sim's `sidecar_u` mount
(turtlebowl/sim/world.py `u_geometry` and tb3_model.py `sidecar_xml`).

Coordinate frame (mm) = the URDF `base_footprint`, as in ../bat/bat.py:
    origin = floor point under the centre of the wheel axle
    +X     = robot forward
    +Y     = robot left   (the U is on the LEFT side, +Y)
The part is modelled on the right-hand side, u = -y = distance out from the centreline, as the bat
is, and mirrored across the XZ plane at the end (`u_carriage`).
    +Z     = up, z=0 is the floor

    python u.py            # writes STEP + STL to ./out and out/u_spec.json
    python -I check_fit.py # fit against the robot mesh, screws, printability

Everything is drawn to BALL_D; change it (and rerun) for another ball. Robot dimensions and
helpers come from ../bat/bat.py. The clamp is NOT the bat's: the left lugs of the plate are the
mirror image of the right ones with the upper and lower halves swapped (right: x=-44 is a lower
lug, x=-20 an upper one; left: x=-44 is upper, x=-20 lower), and the standoffs are at the same x.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from build123d import Part, Plane, Pos, Rot, export_step, export_stl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bat"))     # `python -I` leaves the script's own folder off the path
import bat  # noqa: E402  (the clamp, robot facts and helpers)
from bat import box, hex_z, hole_z, prism_x, prism_z  # noqa: E402

# --------------------------------------------------------------------------
# 1. Parameters
# --------------------------------------------------------------------------
BALL_D = 65.0                     # street hockey ball; the U is drawn around this
BALL_R = BALL_D / 2
PLAY = 6.0                        # air between the ball and each wall
WALL = 3.0                        # wall thickness (= the sim's 3 mm)
WHEEL_AIR = 6.0                   # air between the right wheel and the U
FLOOR_GAP = 4.0                   # bottom edge of the U above the carpet (= the sim)
WALL_TOP = 0.8 * BALL_D           # top of the U walls (the sim's 2r x 0.8): 19.5 mm above a 65 mm ball's centre
ARM_LEN = 1.8 * BALL_R            # walls reach forward of the back plate (= the sim)
LIP_LEN, LIP_DEG = 25.0, 30.0     # flared mouth so the ball funnels in (= the sim)

REAR_X = -51.0                    # rearmost point of the part: the flat that sits on the print bed
BACK_THICK = 18.5                 # back plate: from REAR_X to the ball's back; solid so it prints from the bed up
WEB_FRONT_X = -36.0               # the web behind the wheel stops 3 mm short of the tyre's rear edge (-33)
ARM_Z0 = bat.SPINE_Z0             # underside of the beam from the clamp out to the U
RISER_U = 30.0                    # width of the riser that carries the beam down to the U, measured from the wheel-side wall

# --------------------------------------------------------------------------
# 2. Derived (the sim's world.u_geometry for the side carriage)
# --------------------------------------------------------------------------
HALF_IN = BALL_R + PLAY                              # half the inside width
U_IN_FACE = bat.WHEEL_OUT_U + WHEEL_AIR              # wheel-side face of the U
U_IN_WALL = U_IN_FACE + WALL                         # inside face of the wheel-side wall
U_CENTRE = U_IN_WALL + HALF_IN                       # centreline of the U, from the robot centreline (sim: |y|)
U_OUT_WALL = U_CENTRE + HALF_IN                      # inside face of the outer wall
U_OUT_FACE = U_OUT_WALL + WALL
BACK_FACE_X = -BALL_R                                # ball centre on the axle line: its back touches here
ARM_FRONT_X = BACK_FACE_X + ARM_LEN
RISER_U1 = U_IN_FACE + RISER_U

# Clamp on the LEFT plate edge (drawn on the right-hand side, mirrored at the end)
LUG_UP_X = bat.LUG_A_X     # -44: the free UPPER lug on the left. Its screw goes up from below, nut on top of the top jaw
LUG_LOW_X = bat.LUG_B_X    # -20: the free LOWER lug on the left. Its screw goes down from above, nut under the bottom jaw
TJ_LEAD_X = -22.0          # top jaw: its 45 deg front end starts here. At the lug-hole line (u = 64) it ends at
                           # -26.9, which leaves the head and a 7 mm washer of the screw at x = -20 free, and a hex key from above
BJ_LEAD_X = -9.0           # bottom jaw: at the lug-hole line it ends at -13.9, 4.5 mm past the lug at x = -20
KEY_HOLE_DIAG = 9.5        # diamond hole in the bottom jaw under the upper lug: screw head and hex key come from below


# --------------------------------------------------------------------------
# 3. Part
# --------------------------------------------------------------------------
def clamp() -> Part:
    """Spine + two jaws reaching in over/under the plate edge. Both jaws start flat at the bed plane."""
    sp_in, sp_out = bat.SPINE_IN_U, bat.SPINE_OUT_U
    spine = box(REAR_X, bat.BACK_X + bat.JOIN, sp_in, sp_out, bat.SPINE_Z0, bat.TOP_Z)
    bz0, bz1 = bat.SLOT_Z0 - bat.JAW_T, bat.SLOT_Z0       # bottom jaw, under the plate
    tz0, tz1 = bat.SLOT_Z1, bat.TOP_Z                      # top jaw, over the plate
    bottom = bat._jaw(REAR_X, BJ_LEAD_X, bz0, bz1)
    top = bat._jaw(REAR_X, TJ_LEAD_X, tz0, tz1)
    c, tip = 1.2, bat.JAW_TIP_U      # chamfered jaw mouths so the clamp starts onto the plate easily
    bottom -= prism_x([(tip - 1, bz1 + 1), (tip + c, bz1 + 1), (tip + c, bz1), (tip, bz1 - c), (tip - 1, bz1 - c)],
                      REAR_X - 1, BJ_LEAD_X + 1)
    top -= prism_x([(tip - 1, tz0 - 1), (tip + c, tz0 - 1), (tip + c, tz0), (tip, tz0 + c), (tip - 1, tz0 + c)],
                   REAR_X - 1, TJ_LEAD_X + 1)
    body = spine + bottom + top
    hu = bat.LUG_HOLE_U
    # upper lug (x = -44): screw up from below through the lug and the top jaw into a nut on top of the top jaw
    body -= hole_z(LUG_UP_X, hu, tz0 - 1, tz1 + 1, bat.CLAMP_HOLE_D)
    body -= hex_z(LUG_UP_X, hu, tz1 - bat.NUT_POCKET_B, tz1 + 1, bat.NUT_AF, rotation=15)
    #   the bottom jaw is under it: a diamond hole (no flat roof when printed) for the screw head and the hex key
    d = KEY_HOLE_DIAG / math.sqrt(2)
    body -= Pos(LUG_UP_X, -hu, (bz0 + bz1) / 2) * Rot(0, 0, 45) * bat.Box(d, d, bz1 - bz0 + 2)
    # lower lug (x = -20): screw down from above through the lug into a nut under the bottom jaw
    body -= hole_z(LUG_LOW_X, hu, bz0 - 1, bz1 + 1, bat.CLAMP_HOLE_D)
    body -= hex_z(LUG_LOW_X, hu, bz0 - 1, bz0 + bat.NUT_POCKET_A, bat.NUT_AF, rotation=30)
    return body


def u_carriage() -> Part:
    # the back plate, its riser and the beam to the clamp: one (u, z) outline extruded along x,
    # so it prints flat on the bed with nothing overhanging
    back = prism_x([(bat.SPINE_IN_U, bat.TOP_Z), (RISER_U1, bat.TOP_Z), (RISER_U1, WALL_TOP),
                    (U_OUT_FACE, WALL_TOP), (U_OUT_FACE, FLOOR_GAP), (U_IN_FACE, FLOOR_GAP),
                    (U_IN_FACE, ARM_Z0), (bat.SPINE_IN_U, ARM_Z0)],
                   REAR_X, BACK_FACE_X)
    # diagonal web under the beam, behind the tyre (x < -36), so the U is not hung on the beam alone
    web = prism_x([(bat.SPINE_OUT_U - 1, ARM_Z0 + 1), (U_IN_FACE + 1, ARM_Z0 + 1), (U_IN_FACE + 1, 35.0)],
                  REAR_X, WEB_FRONT_X)
    # the two side walls
    walls = box(BACK_FACE_X - 1, ARM_FRONT_X, U_IN_FACE, U_IN_WALL, FLOOR_GAP, WALL_TOP)
    walls += box(BACK_FACE_X - 1, ARM_FRONT_X, U_OUT_WALL, U_OUT_FACE, FLOOR_GAP, WALL_TOP)
    # flared lips: the wheel-side one leans toward the wheel, the outer one away from it
    a = math.radians(LIP_DEG)
    dx, du = LIP_LEN * math.cos(a), LIP_LEN * math.sin(a)
    x0 = ARM_FRONT_X
    walls += prism_z([(x0, U_IN_FACE), (x0, U_IN_WALL), (x0 + dx, U_IN_WALL - du), (x0 + dx, U_IN_FACE - du)],
                     FLOOR_GAP, WALL_TOP)
    walls += prism_z([(x0, U_OUT_WALL), (x0, U_OUT_FACE), (x0 + dx, U_OUT_FACE + du), (x0 + dx, U_OUT_WALL + du)],
                     FLOOR_GAP, WALL_TOP)
    return (back + web + walls + clamp()).mirror(Plane.XZ)     # to the robot's left


# Print orientation: x up, the rear face on the bed (every feature is an extrusion along x, so
# nothing overhangs; the lips lean 30 deg from vertical)
PRINT_ROT = Rot(0, -90, 0)


def print_oriented(part: Part) -> Part:
    p = PRINT_ROT * part
    bb = p.bounding_box()
    return Pos(-(bb.min.X + bb.max.X) / 2, -(bb.min.Y + bb.max.Y) / 2, -bb.min.Z) * p


if __name__ == "__main__":
    out = HERE / "out"
    for sub in ("step", "stl_print", "stl_robot_frame"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    part = u_carriage()
    bb = print_oriented(part).bounding_box()
    print(f"u_carriage  volume {part.volume / 1000:6.1f} cm3   print footprint {bb.size.X:.1f} x {bb.size.Y:.1f} mm, "
          f"height {bb.size.Z:.1f} mm")
    export_step(part, str(out / "step" / "u_carriage.step"))
    export_stl(print_oriented(part), str(out / "stl_print" / "u_carriage.stl"), tolerance=0.01, angular_tolerance=0.1)
    export_stl(part, str(out / "stl_robot_frame" / "u_carriage.stl"), tolerance=0.01, angular_tolerance=0.1)
    # the numbers the sim copies (world.u_geometry), in metres
    spec = dict(ball_r=BALL_R / 1e3, half_in=HALF_IN / 1e3, y=U_CENTRE / 1e3, back_x=BACK_FACE_X / 1e3,
                arm_len=ARM_LEN / 1e3, top=WALL_TOP / 1e3, lip=LIP_LEN / 1e3, lip_deg=LIP_DEG, floor_gap=FLOOR_GAP / 1e3,
                wall=WALL / 1e3)
    (out / "u_spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"U centre {U_CENTRE:.1f} mm out, inside width {2 * HALF_IN:.0f} mm, back plate at x = {BACK_FACE_X:.1f}; wrote {out}")
