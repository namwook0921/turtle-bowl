# Printable parts: the bat, and the pins

- `bat/`: a 35 cm bat for the TurtleBot3 Burger (below).
- `pins/`: small top-heavy bowling pins the camera can find ([Pins](#pins)).
- `turtlebot3_burger/`: the ROBOTIS meshes the bat was fitted against.

# Bat

A 35 cm bat that bolts to the right-hand edge of the robot's third waffle plate, arches over
the right wheel and puts a flat 40 mm tall strike face 12 to 52 mm above the floor. That band
covers the centre of any ball from a golf ball (43 mm) to a 70 mm toy ball; it is drawn with
the 65 mm street hockey ball the sim does best with. It matches the sim bat (`BatSpec` in
`ros2_ws/src/turtlebowl/turtlebowl/sim/tb3_model.py`): the tip is 350 mm from the centre of
the wheel axle and the strike face is 10 mm in front of the axle line.

An earlier version of this bat had its blade 30 to 70 mm up, for a 10 cm ball. If you printed
that one, it will clip the top of a small ball: reprint `bat_mount` and `bat_outer`.

![bat on the robot](bat/out/renders/iso.png)

| | |
|---|---|
| ![front view](bat/out/renders/front.png) | ![clamp sections](bat/out/renders/clamp_sections.png) |

The design was checked against the ROBOTIS mesh in `turtlebot3_burger/`, not against a real
robot, and it has not been test-printed. Do the two-minute check below before printing.

## Check your robot first

The clamp uses the two free lug holes on the right edge of the third plate (the plate the
Raspberry Pi sits on). Looking at the robot's right side, that edge has four lugs. On a stock
Burger the rearmost one carries the standoff coming up from below, the frontmost one carries
the standoff going up to the lidar plate, and the two in the middle are empty.

1. The two middle lug holes on the third plate's right edge are empty, 24 mm apart.
2. Nothing (cable, zip tie, the camera mount from Lab 6) sits on the plate edge between the
   two standoffs, or on the top or underside of the plate within 17 mm of that edge.
3. The plate is 9.0 mm thick and its underside is 95 mm above the floor. The height only moves
   the blade up or down; the thickness matters for the fit.

If any of these is off, change the `CHECK` parameters at the top of `bat/bat.py` and rebuild.
Printing `clamp_fit_test.stl` (10 g) and trying it on the robot settles all three.

## Print

Files are in `bat/out/stl_print/`, already lying the right way up. Don't rotate them.

| part | bed footprint | height | PLA | lies on |
|---|---|---|---|---|
| `bat_mount.stl` | 97 x 172 mm | 70 mm | 86 g | its strike face |
| `bat_outer.stl` | 40 x 172 mm | 20 mm | 60 g | its back face |
| `clamp_fit_test.stl` (optional) | 52 x 24 mm | 23 mm | 10 g | the spine |

PLA or PETG, 0.2 mm layers, 4 walls, 20 % infill, no supports. That comes to about 146 g,
which is what the sim's bat weighs. The only bridges are the two nut slots (5.8 mm) and the
screw holes. `bat/out/step/` has STEP files if you want to edit in CAD.

The long edges of the blade and arch have a 3 mm fillet (`EDGE_R`). On each part one set of
those edges touches the bed, where a fillet starts out as a shallow overhang: the first 0.9 mm
(4 layers) will come out a little rough. It is cosmetic. A smaller `EDGE_R` reduces it.

## Hardware

- 4x M3 x 12 screws (M3 x 16 also fit), socket head or pan head
- 4x M3 hex nuts
- 2x M3 washers (optional, under the two clamp screw heads)
- 2.5 mm hex key

## Assemble

1. Slide a nut into each of the two slots in the mount's tongue (one from the top edge, one
   from the bottom edge). Lay the outer blade's tongue behind it and put two screws in from
   the back. The strike face stays unbroken.
2. Press a nut into the hex pocket under the mount's bottom jaw; pulling it in with a screw
   from the other side is easiest. Drop a nut into the pocket on top of the top jaw.
3. Slide the clamp onto the plate edge from the right. The bottom jaw goes under the plate at
   the rear lug, the top jaw goes over the plate at the front lug. Push until the spine
   touches the lugs.
4. Rear screw: from above, down through the lug into the nut under the jaw.
   Front screw: from below, up through the lug into the nut on top of the jaw.
   Keep the mount pushed against the plate edge while you tighten.
   No plate has to come off: there is a 38.5 mm gap above and below the third plate. Put the
   short arm of the hex key in the screw and let the long arm stick out to the right. For the
   front screw the long arm runs between the top of the wheel and the underside of the mount
   and has about a quarter turn of swing, so turn, reseat, turn. Hold a finger on the top nut
   while you start that screw.
5. Spin the right wheel by hand. It should clear the mount by about 5 mm, above and beside.
   The blade should sit 12 mm off the floor along its whole length. If the tip sags lower than
   about 8 mm it will drag on carpet: check the clamp is seated flat on the plate.

## Tell the software

The bat's numbers live in `ros2_ws/src/turtlebowl/config/robot_bat.yaml` (`bat_tip_r`,
`bat_face_x`, `bat_half_thick`) and already match this model. What does need measuring on the
robot is how the bat throws: see "On the real robot" in `ros2_ws/src/turtlebowl/README.md`.

## Change it

`bat/bat.py` is the model: parameters at the top, one function per printed part. It needs
`build123d`; the checks and renders also need `trimesh`, `scipy`, `rtree`, `matplotlib` and `mujoco`.

```bash
cd cad/bat
python bat.py              # rebuild, write out/step and out/stl_*
python -I check_fit.py     # fit against the robot mesh, fasteners, printability (about 40 s)
python -I render.py        # out/renders/*.png
python -I draw_clamp.py    # out/renders/clamp_sections.png
```

`TIP_R` sets the length. It is measured from the wheel-axle centre, like `tip_r` in the sim,
so the blade outside the wheel is 256 mm long. `BLADE_Z0` and `BLADE_Z1` set the blade's
height band. `python bat.py` also writes `out/bat_spec.json`, the numbers the sim copies; a
test in `ros2_ws/src/turtlebowl/test` fails if the two drift apart. The split between the two parts moves
with it so they stay the same length; past about `TIP_R = 360` they no longer fit a 180 mm bed.

If Anaconda prints a long "compiled using NumPy 1.x" warning when a script starts, it comes
from an unrelated package and the script still runs.

## How it holds on

Each waffle-plate lug is half the plate's thickness. The rear lug fills the bottom half, the
front lug the top half. So the mount has a bottom jaw under the rear lug and a top jaw over
the front lug, and each screw clamps one lug flat against one jaw. Nothing has to squeeze
across an air gap, and the jaws being offset means a slightly tight slot still goes on.

Margins against the mesh: 0.05 to 0.15 mm around the plate, 1.05 mm from the top jaw to the
front standoff (the tightest spot), 5.2 mm to the wheel.

A strike pushes the tip backwards, which tries to twist the clamp on the plate. The two screws
are only 24 mm apart, so clamp friction does most of the work: tighten them properly, and
check them after the first few shots.

# Pins

![pin section](pins/out/pin_section.png)

Ten of these make a rack: 95 mm tall, 30 mm across the top, 20 mm foot, about 10.5 g, set
76 mm apart. Two printed parts each:

| part | colour | how to print | PLA |
|---|---|---|---|
| `pins/out/stl_print/pin_body_vase.stl` | white | **spiral vase mode**, line width 0.5 mm, 3 bottom layers | 4.3 g |
| `pins/out/stl_print/pin_cap.stl` | red | normal, 100 % infill, as oriented (plug down) | 6.2 g |

Push the cap's plug into the top of the body until it wedges; it stops 2 to 3 mm below the rim.
A drop of glue keeps it there.

Why this shape:

- **Top-heavy.** The cap is 60 % of the mass, so the centre of mass is 66 mm up (69 % of the
  height) over a 20 mm foot. The pin tips past 8.6 degrees. In sim it falls where a toy pin of
  the same mass gets shoved along the carpet.
- **A narrow red knob.** The camera finds pins by a red mark and ranges them by the mark's
  height above the foot. From 4.5 cm up, the pins of a rack overlap in the image; a red band
  as wide as the pin merged into one stripe and only 22 % of pins were found. A 14 mm knob
  leaves a gap between neighbours and doubles that. The plug sits below the rim so that only
  the knob shows red from the side.
- **Taller than the spacing.** The pins stand 76 mm apart and are 95 mm tall, so a falling
  pin reaches its neighbours.

The body must be white or light, and the floor darker than it: the camera follows the body
down from the knob to find the foot. `python pins/pin.py` rebuilds everything and writes
`out/pin_spec.json`, which the sim's `PINS["print95"]` copies (also checked by a test).

Not printed or tried yet. Things to check on the first one: the cap wedges at the right depth
(change `PLUG_UNDERSIZE`), the pin stands on your carpet without rocking (a larger `FOOT_D`
is steadier and harder to knock down), and it weighs about 10.5 g.

# Side-carriage U (`u/`)

A funnel beside the robot's LEFT wheel for pushing the ball: the alternative to the bat, which is
on the right, so both can be on the robot at once. One printed part,
`u/out/stl_print/u_carriage.stl`, about 105 g of PLA (estimate: 1.6 mm walls, 20 % infill), plus
two M3 screws and nuts. It is the sim's `sidecar_u` mount, drawn to a 65 mm ball (`BALL_D` in
`u/u.py`).

- **Clamp.** Z-jaws on the two free lug holes of the 3rd waffle plate on the left edge. The left
  lugs are the right ones mirrored with the upper and lower halves swapped, so this clamp is not
  the bat's clamp turned over: x = -44 is an UPPER lug here (screw up from below, nut on top of
  the top jaw, a diamond hole in the bottom jaw for the head and the hex key) and x = -20 is a
  LOWER lug (screw down from above, nut under the bottom jaw). The standoffs are at the same x
  on both sides (-56 under the plate, -8 above it). A beam 85 to 109 mm above the floor runs out
  behind the wheel, and a riser takes it down to the U. Nothing is under the beam except air
  behind the tyre.
- **U.** Inside width 77 mm (6 mm of play each side of the ball), 3 mm walls 52 mm tall, bottom
  edge 4 mm above the floor. The ball's centre is on the wheel-axle line, so turning on the spot
  moves the U along its own axis instead of sideways. The back plate is at x = -32.5 mm, the
  walls reach 26 mm in front of the axle, and 25 mm lips flare out at 30 degrees to funnel the
  ball in. Centre of the U: 136.6 mm out from the robot's centreline, on the left (+y).
- **Clearances.** The U stays 6 mm from the tyre. Closest approach is 2.4 mm, where the lip on
  the wheel side passes the front of the tyre.
- **Print.** Rear face on the bed, so every feature is an extrusion upward and nothing needs
  supports (the lips lean 30 degrees, well under the 45 degree limit). Footprint 105 x 139 mm,
  99 mm tall.
- **Tell the software.** `python u/u.py` writes `u/out/u_spec.json`; a test
  (`test_sim_sidecar_u_matches_the_cad`) compares it with the sim's `u_geometry`. The sim's
  `u_mass` default is 30 g, which is below the printed weight.

```
python u/u.py              # rebuild, write u/out/step, stl_print, stl_robot_frame
python -I u/check_fit.py   # fit against the robot mesh, screws, ball position, printability
python -I u/render.py      # u/out/renders/*.png
```

Not printed or tried yet. Check first: the clamp seats flat on the plate (the U hangs 100 mm
out, so a loose clamp tilts it onto the carpet), the U is level with 4 mm under it, and the
ball rolls in past the lips without catching. The side carriage is untuned in sim.
