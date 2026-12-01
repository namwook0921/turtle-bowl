# TurtleBot3 Burger reference model

`meshes/` holds the official ROBOTIS meshes for the TurtleBot3 Burger, the same files the
URDF (`turtlebot3_burger.urdf.ref` in the repo root) points at. They are in millimetres.

| file | what | where it goes in `base_footprint` (mm) |
|---|---|---|
| `burger_base.stl` | plates, standoffs, motors, boards | translate by (-32, 0, 10) |
| `left_tire.stl`, `right_tire.stl` | wheels | centre at (0, +80, 33) and (0, -80, 33) |
| `lds.stl` | lidar | translate by (-32, 0, 182) |

`base_footprint` is the floor point under the middle of the wheel axle: x forward, y left, z up.

Source: <https://github.com/ROBOTIS-GIT/turtlebot3>, `turtlebot3_description/meshes/`
(`main` at `0d4e59c`, downloaded 2026-11-30; the meshes themselves date from commit `8fa0166`).
Licence: Apache-2.0, copyright ROBOTIS.

## What the mesh is and isn't

It is ROBOTIS's own model and it is dimensionally right: 138 mm long, 178 mm across the
wheels, 192 mm tall, matching the spec sheet. But it is the simplified *visual* mesh. The
waffle plates are solid slabs in it: the grid of holes in the middle of each plate is not
modelled. The lugs around the plate edges (with their M3 holes and nut pockets) are.

For the full-detail CAD, ROBOTIS publishes the Burger on Onshape (free account needed to export):
<https://cad.onshape.com/documents/2586c4659ef3e7078e91168b/w/14abf4cb615429a14a2732cc/e/9ae9841864e78c02c4966c5e>

## Dimensions measured from the mesh (mm, `base_footprint` frame)

| feature | value |
|---|---|
| Waffle plate layers (bottom to top of each) | 10 to 19, 47.5 to 56.5, 95 to 104, 142.5 to 151.5 |
| Plate thickness | 9.0 |
| Plate stack footprint | x from -100.8 to +36.8, y from -68.8 to +68.8 |
| Plate edge between lugs | y = ±64 |
| Edge lugs | stick out to y = ±68.77, 4.5 thick (half the plate), 3.2 hole + M3 nut pocket |
| Lug holes on the right side | (x, y) = (-56, -64), (-44, -64), (-20, -64), (-8, -64), on every layer |
| ... which half of the plate each lug is | -56 upper, -44 lower, -20 upper, -8 lower |
| Standoffs on the right side | (-56, -64) between layers 2 and 3; (-8, -64) between layers 3 and 4 |
| Free right-side lug holes on layer 3 | (-44, -64) and (-20, -64) |
| Wheels | radius 33, 18.2 wide, y from ±70.9 to ±89.1, top at z = 66 |
| Right motor | x from -35.2 to 11.2, y from -69 to -35, z from 19 to 47.5 |

A "lower" lug fills the bottom half of the plate thickness and has its nut pocket underneath;
an "upper" lug fills the top half and has its pocket on top. That is how two plates lock together.
