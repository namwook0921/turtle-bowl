"""Printable top-heavy bowling pin for the TurtleBot (tb3 bowling), two parts.

    pin_body   white, a thin-walled cup that widens from a narrow foot to the top.
               Printed in SPIRAL VASE mode from a solid model: one wall, a few solid
               bottom layers, nothing inside.
    pin_cap    red, solid: a plug that wedges into the top of the body (taper fit) with a
               narrow knob standing on it.

The cap does two jobs. It is most of the pin's mass, which puts the centre of mass about
70 % of the way up, so the pin tips instead of sliding when the ball reaches it. And its
knob is the red mark the camera finds pins by (turtlebowl/vision.py), so no tape is needed.
The knob is deliberately much narrower than the pin: seen from the robot's low camera the
pins of a rack overlap, and a red mark as wide as the pin merges into one red stripe. The
plug sits a little below the rim, so from the side only the knob shows red.

Frame: z up from the floor, the pin's axis is the z axis. All dimensions in mm.

    python pin.py        # writes STL + STEP to ./out, a section drawing, and pin_spec.json

`out/pin_spec.json` holds the numbers the sim uses (PINS["print95"] in
turtlebowl/sim/world.py; a test compares them).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from build123d import Cone, Cylinder, Pos, export_step, export_stl

# ---- Pin
HEIGHT = 95.0          # total, cap on
TOP_D = 30.0           # diameter at the top of the body and of the cap
FOOT_D = 20.0          # diameter of the foot: smaller tips more easily but is fiddlier to stand up
CAP_H = 12.0           # how much of the knob shows above the body: the red mark
KNOB_D = 14.0          # knob diameter: well under the 38 mm between neighbouring pins as the camera sees them
RACK_SPACING = 76.0    # centre to centre in the rack: less than the pin's height, so a falling pin reaches its neighbours

# ---- Body (vase mode)
LINE_W = 0.5           # the single wall: set the slicer's line width to this
BOTTOM_T = 0.6         # solid bottom: 3 layers of 0.2 mm

# ---- Cap
PLUG_T = 4.5           # thickness of the plug
PLUG_UNDERSIZE = 0.15  # the plug is this much smaller in radius than the bore at the rim, so it
                       # seats a little below the rim instead of standing proud
KNOB_FILLET_H = 2.0    # the knob's top edge is chamfered by this much

PLA = 1.24             # g/cm3

# ---- Derived
BODY_H = HEIGHT - CAP_H
R_FOOT, R_TOP = FOOT_D / 2, TOP_D / 2
SLOPE = (R_TOP - R_FOOT) / BODY_H          # how fast the body's radius grows with height


def body_solid():
    """The body as a solid: what the slicer needs for vase mode."""
    return Pos(0, 0, BODY_H / 2) * Cone(R_FOOT, R_TOP, BODY_H)


PLUG_SINK = PLUG_UNDERSIZE / ((TOP_D - FOOT_D) / 2 / (HEIGHT - CAP_H))   # how far below the rim the plug's top sits


def cap():
    """The cap where it sits on the pin: plug top PLUG_SINK below the rim, knob top at HEIGHT."""
    z_top = BODY_H - PLUG_SINK                                # top face of the plug
    r_top = (R_FOOT + SLOPE * z_top) - LINE_W                 # = inside of the wall at that height
    r_low = r_top - SLOPE * PLUG_T
    plug = Pos(0, 0, z_top - PLUG_T / 2) * Cone(r_low, r_top, PLUG_T)
    knob_h = HEIGHT - z_top
    knob = Pos(0, 0, z_top + (knob_h - KNOB_FILLET_H) / 2) * Cylinder(KNOB_D / 2, knob_h - KNOB_FILLET_H)
    knob += Pos(0, 0, HEIGHT - KNOB_FILLET_H / 2) * Cone(KNOB_D / 2, KNOB_D / 2 - KNOB_FILLET_H, KNOB_FILLET_H)
    return plug + knob


def body_mass_com():
    """Mass (g) and centre-of-mass height (mm) of the vase-mode body: side wall + bottom."""
    slant = math.hypot(BODY_H, R_TOP - R_FOOT)
    wall = math.pi * (R_FOOT + R_TOP) * slant * LINE_W            # mm3
    wall_z = BODY_H / 3 * (R_FOOT + 2 * R_TOP) / (R_FOOT + R_TOP)
    bottom = math.pi * R_FOOT ** 2 * BOTTOM_T
    m_wall, m_bot = wall * PLA / 1000, bottom * PLA / 1000
    return m_wall + m_bot, (m_wall * wall_z + m_bot * BOTTOM_T / 2) / (m_wall + m_bot)


def spec(cap_part):
    mb, zb = body_mass_com()
    mc = cap_part.volume * PLA / 1000
    zc = cap_part.center().Z
    m = mb + mc
    return dict(height=HEIGHT / 1e3, width=TOP_D / 1e3, base_r=R_FOOT / 1e3, band_h=CAP_H / 1e3,
                band_z=(BODY_H + CAP_H / 2) / 1e3, band_d=KNOB_D / 1e3, spacing=RACK_SPACING / 1e3,
                mass=round(m / 1e3, 5), cap_mass=round(mc / 1e3, 5), body_mass=round(mb / 1e3, 5),
                cap_z=round(zc / 1e3, 5), com_z=round((mb * zb + mc * zc) / m / 1e3, 5))


def draw_section(path, sp):
    """Half cross-section with the main dimensions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 8.6))
    z0 = BODY_H
    for sgn in (1, -1):
        ax.fill([sgn * R_FOOT, sgn * R_TOP, sgn * (R_TOP - LINE_W * 2.5), sgn * (R_FOOT - LINE_W * 2.5)],
                [0, z0, z0, 0], color="0.75", lw=0)                      # wall, drawn thicker than it is
        zp = z0 - PLUG_SINK
        rp = R_FOOT + SLOPE * zp - LINE_W
        ax.fill([0, sgn * rp, sgn * (rp - SLOPE * PLUG_T), 0], [zp, zp, zp - PLUG_T, zp - PLUG_T], color="#c8322d", lw=0)
        ax.fill([0, sgn * KNOB_D / 2, sgn * KNOB_D / 2, sgn * (KNOB_D / 2 - KNOB_FILLET_H), 0],
                [zp, zp, HEIGHT - KNOB_FILLET_H, HEIGHT, HEIGHT], color="#c8322d", lw=0)
    ax.fill([-R_FOOT, R_FOOT, R_FOOT, -R_FOOT], [0, 0, 2.0, 2.0], color="0.75", lw=0)
    ax.axhline(0, color="k", lw=1)
    ax.plot([-R_TOP - 14, R_TOP + 4], [sp["com_z"] * 1e3] * 2, "k--", lw=0.8)
    ax.text(-R_TOP - 14, sp["com_z"] * 1e3 + 1.2, f"centre of mass {sp['com_z']*1e3:.0f} mm", fontsize=9)
    arrow = dict(arrowstyle="<->", color="k", lw=1.0, shrinkA=0, shrinkB=0)
    ax.annotate("", (R_TOP + 8, 0), (R_TOP + 8, HEIGHT), arrowprops=arrow)
    ax.text(R_TOP + 9.5, HEIGHT / 2, f"{HEIGHT:.0f}", va="center", fontsize=10)
    ax.annotate("", (-R_TOP, HEIGHT + 5), (R_TOP, HEIGHT + 5), arrowprops=arrow)
    ax.text(0, HEIGHT + 6.5, f"{TOP_D:.0f}", ha="center", fontsize=10)
    ax.annotate("", (-R_FOOT, -5), (R_FOOT, -5), arrowprops=arrow)
    ax.text(0, -10.5, f"foot {FOOT_D:.0f}", ha="center", fontsize=10)
    ax.annotate("", (-R_TOP - 5, z0), (-R_TOP - 5, HEIGHT), arrowprops=arrow)
    ax.text(-R_TOP - 6.5, z0 + CAP_H / 2, f"red knob {CAP_H:.0f} x {KNOB_D:.0f}", ha="right", va="center", fontsize=10)
    ax.set_title(f"Top-heavy pin: {sp['mass']*1e3:.1f} g (body {sp['body_mass']*1e3:.1f} g, cap {sp['cap_mass']*1e3:.1f} g)",
                 fontsize=11)
    ax.set_aspect("equal")
    ax.set_xlim(-R_TOP - 30, R_TOP + 20)
    ax.set_ylim(-14, HEIGHT + 12)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    for sub in ("step", "stl_print"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    body, c = body_solid(), cap()
    # print orientation: both as modelled, body foot down and cap plug down
    cap_print = Pos(0, 0, -(BODY_H - PLUG_SINK - PLUG_T)) * c
    export_stl(body, str(out / "stl_print" / "pin_body_vase.stl"), tolerance=0.01, angular_tolerance=0.05)
    export_stl(cap_print, str(out / "stl_print" / "pin_cap.stl"), tolerance=0.01, angular_tolerance=0.05)
    export_step(body, str(out / "step" / "pin_body_vase.step"))
    export_step(c, str(out / "step" / "pin_cap.step"))
    sp = spec(c)
    (out / "pin_spec.json").write_text(json.dumps(sp, indent=1) + "\n")
    draw_section(out / "pin_section.png", sp)
    bb = cap_print.bounding_box()
    tip_deg = math.degrees(math.atan(R_FOOT / (sp["com_z"] * 1e3)))
    print(f"body: {BODY_H:.0f} mm tall, {FOOT_D:.0f} to {TOP_D:.0f} mm, vase mode -> {sp['body_mass']*1e3:.1f} g")
    print(f"cap : {bb.size.X:.1f} x {bb.size.Y:.1f} x {bb.size.Z:.1f} mm as printed, solid -> {sp['cap_mass']*1e3:.1f} g")
    print(f"pin : {sp['mass']*1e3:.1f} g, centre of mass {sp['com_z']*1e3:.1f} mm up ({sp['com_z']*1e3/HEIGHT:.0%}), "
          f"tips past {tip_deg:.1f} deg")
    print(f"wrote {out}")
