# Printable bat for the TurtleBot3 Burger

A 35 cm bat that bolts to the right-hand edge of the robot's third waffle plate, arches over
the right wheel and puts a flat 40 mm tall strike face at ball-centre height. It matches the
sim bat (`RobotParams(attachment="bat", bat_length=0.35)`): the tip is 350 mm from the centre
of the wheel axle and the strike face is 10 mm in front of the axle line.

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
| `bat_mount.stl` | 79 x 172 mm | 70 mm | 81 g | its strike face |
| `bat_outer.stl` | 40 x 172 mm | 20 mm | 60 g | its back face |
| `clamp_fit_test.stl` (optional) | 52 x 24 mm | 23 mm | 10 g | the spine |

PLA or PETG, 0.2 mm layers, 4 walls, 20 % infill, no supports. That comes to about 141 g,
close to the 150 g bat in the sim. The only bridges are the two nut slots (5.8 mm) and the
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
5. Spin the right wheel by hand. It should clear the arch by about 5 mm all round. The blade
   should sit 30 mm off the floor.

## Tell the planner

In `ros2_ws/src/tb3_bowling/config/real.yaml`:

```yaml
bat_length: 0.35
bat_hit_r: 0.31      # 4 cm in from the tip, as in the sim
bat_bias_deg: 2.8    # sim value for the 35 cm bat; retune with practice shots
```

`bat_half_thick` (0.010) already matches.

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

`TIP_R` sets the length. It is measured from the wheel-axle centre, like `bat_length` in the
sim, so the blade outside the wheel is 256 mm long. The split between the two parts moves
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
