# TurtleBowl with a bat

This package can bowl two ways. `mode: push` is the U pusher described in [README.md](README.md).
`mode: bat`, described here, uses the printed 35 cm bat from `cad/bat`: the robot stands beside
the ball, swings, and the ball rolls into the pins by itself.

**Status: simulation only.** Nothing here has run on the robot. **To put it on a robot, follow [DEPLOY.md](DEPLOY.md)** (blue ball, 68.5 % pins: `config/robot_bat.yaml`, `ros2 launch turtlebowl bat_real.launch.py`). The bat and the pins have not
been printed. The ROS nodes for this mode were written on a machine without ROS and have never
been launched; everything below was run through `tools/bat_dev_loop.py`, which feeds the same
perception and game code from the sim without ROS in between.

![one frame](docs/bat/frame_strip.jpg)

Videos of one frame each, overview on the left and the robot's webcam with detections on the
right: `docs/bat/bat_seed10.mp4` (a median frame: 8 then 2 pins) and
`docs/bat/sidecar_u_seed4.mp4` (the side-carriage U, also a median frame: 0 then 4 pins, the
4 with the robot touching a standing pin).

## How one ball goes

`batgame.py` is the state machine. Perception (`vision.py`, shared with the U pusher) gives
ball and pin positions; `rack.py` fits the ten-pin triangle to them; `shot.py` picks the throw.

| state | what the robot does |
|---|---|
| SEARCH | Turns in 30° steps, stopping to look, until it has seen the ball and three pins. If it sees the ball but not the pins it drives to 1 m from the ball and looks again. |
| PLAN | Fits the rack, chooses the launch direction and the stance. |
| STAGE | Drives to the start of the run-in, around the ball and the rack. Wherever it may turn on the spot it is planned as a 37 cm disc, because the bat sticks out 35 cm. |
| OBSERVE | Stopped 75 cm before the stance, looking between ball and pins: fits the rack again from here and plans again. |
| APPROACH | Straight run-in. The bat arrives broadside, 2 cm behind the ball. |
| LOOK | Turns clockwise (the bat moves away from the ball) to face the ball from 22 cm and measures it. |
| CORRECT | If the predicted path misses the aim point by more than 1.2 cm: turns back and creeps forward or back by a few cm. |
| BACKSWING | Turns clockwise until the bat is 150° behind the ball. |
| SWING | Spins counter-clockwise at the firmware's rate limit, through the ball and 50° past it. |
| WATCH, SCORE | Waits 4 s, faces the pins, counts the red knobs still up. |
| WAIT_NEXT | A person clears the fallen pins, puts the next ball down and publishes `/bowl/next`. |

Setting up a ball (the sim's referee follows the same rules):

- The ball goes **0.33 to 0.60 m in front of the nearest pin**. Closer and the bat cannot swing
  without reaching a pin, so the robot refuses the shot. Further and the ball arrives slowly.
- The robot starts, and the next ball is put down, **at least 0.6 m from the robot's centre to
  any pin and 0.45 m to the ball**: its first move is a turn on the spot.

## Run it

```bash
cd ros2_ws/src/turtlebowl          # needs mujoco, numpy, opencv-python
python tools/bat_dev_loop.py 10 --video /tmp/bat.mp4    # one frame (two balls) without ROS, about 2 min
python tools/compare_mounts.py sidecar_u --seeds 4 --video /tmp/sidecar.mp4   # the same for a U mount
python tools/bat_dev_loop.py 0-15 --jobs 8              # 16 frames and a summary, about 9 min on 8 cores
python tools/compare_mounts.py side_u sidecar_u bat --seeds 0-15 --jobs 8
python tools/bat_strike.py balls                        # open-loop swings: speed and reach per ball
python tools/bat_check_vision.py 40                     # detector and rack fit against ground truth
python -m pytest test -q                                # 15 tests of the ROS-free code
```

Through ROS (written, not run):

```bash
ros2 launch turtlebowl sim_bowl.launch.py mount:=bat ball:=hockey65 pins:=print95 seed:=3
python3 src/turtlebowl/tools/run_episodes.py /tmp/runs/bat --seeds 0-15 --mount bat --ball hockey65 --pins print95 --jobs 4
```

The sim robot is ROBOTIS's own MuJoCo model (`robotis_mujoco_menagerie/robotis_tb3` at the
repository root) with the bat from `cad/bat`. If the folder is somewhere else, set
`TURTLEBOWL_TB3_DIR`.

## Files

| file | what |
|---|---|
| `turtlebowl/batgame.py` | the state machine above; `BatParams` is every tunable |
| `turtlebowl/shot.py` | how the bat throws (`StrikeModel`), the outcome model, the shot planner |
| `turtlebowl/rack.py` | fits the ten-pin triangle to pin detections |
| `turtlebowl/bat_swing_node.py` | `ros2 run turtlebowl bat_swing`: one practice swing, for calibration |
| `turtlebowl/sim/tb3_model.py` | the ROBOTIS robot + bat (or side-carriage U) for the sim |
| `turtlebowl/sim/bat_setup.py` | bat layouts, node parameters, the referee |
| `config/strike_<ball>.json` | launch tables measured in sim |
| `config/robot_bat.yaml` | parameters for the real robot (`tools/bat_make_config.py` writes it) |
| `tools/bat_*.py`, `tools/compare_mounts.py` | the experiments below |
| `test/test_bat.py` | unit tests, including "sim and CAD agree" |

Changes to the existing files are additive and off by default: `vision.py` (two optional ball
ranging corrections), `game.py` (one parameter for the side carriage), `sim/world.py` (new pin
type, ball, mounts, floor slope), `sim/robot.py` (counts contact with standing pins),
`sim/presets.py`, `sim_node.py`, `bowler_node.py`, `sim_bowl.launch.py` (dispatch on the mount).
The world XML of the four existing mounts is byte-for-byte what it was.

## Results in sim

Each row is 16 frames of two balls (seeds 0 to 15) through the whole pipeline: random layout,
carpet rolling resistance between 0.03 and 0.065, lighting, a webcam with lens distortion, noise
and JPEG, Wi-Fi-like delays, odometry from encoders and IMU yaw. Printed pins throughout. The
per-ball results are in `docs/bat/results/`.

| condition | pins per frame (mean ± s.e.) | ball 1 | all ten down | miss at the aim point (median) | balls refused |
|---|---|---|---|---|---|
| **hockey ball, as designed** | **9.2 ± 0.2** | 7.9 | 9 of 16 frames | 1.6 cm | 2 of 30 |
| floor sloped up to 0.2°, camera mis-measured by 1.5° and 1 cm | 8.5 ± 0.3 | 6.1 | 4 | 1.6 cm | 1 |
| launch table off by 3° | 8.3 ± 0.2 | 6.4 | 2 | 2.1 cm | 1 |
| no close look at the ball | 8.6 ± 0.4 | 6.9 | 6 | 2.2 cm | 1 |
| aim at the nearest pin instead of planning | 8.0 ± 0.4 | 5.4 | 3 | 1.7 cm | 2 |
| aim at the middle of the pins instead of planning | 8.1 ± 0.4 | 5.8 | 4 | 1.4 cm | 3 |
| billiard ball (168 g) instead of the hockey ball | 7.8 ± 0.4 | 6.2 | 3 | 1.4 cm | 1 |

- **The bat never touched a standing pin**, in any of these 112 frames.
- **A ball is "refused"** when no stance keeps the bat clear of the pins and of what the LiDAR
  sees. Nine of the eleven were second balls. The one I traced (seed 12) had been put next to
  furniture at the edge of the open patch; before the LiDAR check the robot drove into it.
- **A ball takes about 45 s**, from the first look to the count afterwards.
- **The robot's own score**, counting knobs after each swing, was exact for 16 of 28 balls and
  off by 0.4 pins on average.
- **The planner earns about one pin per frame** over either simple aiming rule, nearly all of it
  on the first ball (7.9 against 5.4 and 5.8).

### Against the U pusher, and the U as a side carriage

Same printed pins, each mount through its own pipeline (`tools/compare_mounts.py`). The U
mounts get a ball anywhere in the patch and push it up to the pins; the bat gets a ball 0.33 to
0.60 m in front of them.

| mount | ball | pins per frame (mean ± s.e.) | ball 1 | ball 2 | robot touched a standing pin |
|---|---|---|---|---|---|
| `side_u`: U in front, 4.5 cm left of centre | billiard | 2.6 ± 0.6 | 1.8 | 0.8 | 1 of 32 balls |
| `sidecar_u`: U beside the left wheel (on the right it scored 4.2 ± 0.7, 13 of 32 touched, so the mirror works) | billiard | 3.8 ± 0.6 | 2.4 | 1.4 | 10 of 32 balls |
| `bat` | hockey | 9.2 ± 0.2 | 7.9 | 1.6 | 0 of 30 balls |

![the two robots](docs/bat/mounts_closeup.jpg)

**The side carriage was not tuned.** It ran with the front U's push logic and settings
(release gap, speeds, "aim at the pin nearest the ball"); only the staging distance and the
keep-out radii were changed so that it works at all, and its geometry (ball on the axle line,
6 mm from the wheel, 25 mm lips) was picked once. Read its row as a first pass.

As it stands, the side carriage scores more than the front U only because the robot knocks pins over itself.
Its 19 clean throws averaged 0.9 pins; the front U's 31 averaged 1.2. With the U beside the
wheel the robot's body runs 13 cm to the left of the ball's line, and that is where the rest of
the rack is by the time the ball is 3.5 cm from the head pin. It does keep the camera's view
clear. Both U mounts are limited by the same thing: released at 0.2 m/s the ball rolls 4 to
15 cm on this carpet. The bat releases at 0.9 m/s.

The side-carriage runs also found a crash in `game.py` (CHECK planned with no target after a
track was reset); it now goes back to SEARCH.

### What the sim showed

- **The bat slings the ball.** The ball rides along the strike face for 17 to 20 cm and leaves
  near the tip at about the tip's speed: 0.93 m/s for the 50 g hockey ball, 0.76 m/s for the
  billiard ball (the robot is light, and the heavier ball slows it more). With nothing in the
  way that rolls 1.4 m and 0.95 m on carpet with rolling resistance 0.05.
- **Then the ball hooks left.** It leaves the bat skidding and curves until it rolls: 2.3 cm
  left of the tangent at 0.32 m and 6.2 cm at 0.60 m. The launch table is that curve.
- **Aim is where the robot's centre is**, not where it points. One centimetre of the centre
  along the throw direction turns the throw by 2.2°.
- **What the swing does not care about:** the backswing angle (40° to 240° gave the same speed
  and direction within 2°), the bat's friction and bounce, and the gap between bat and ball
  (2 to 25 mm). It does need 40° of follow-through; with 25° the ball left 13 % slower.
- **Open-loop calibration was not enough.** In the full pipeline the ball went 2.4 cm further
  left at 0.32 m than swings from a standing start had measured. One round of 16 practice
  frames (`--calibrate`) brought that to 0.2 cm.
- **A swing moves the robot** by a few centimetres that odometry does not see (3.5 cm median
  error at the swing, 9.8 cm at the 90th percentile). So the pins are mapped afresh for every
  ball, and everything close to the swing is measured in the robot's own frame.
- **Top-heavy pins fall.** In open-loop swings from 0.5 m the printed pin lost 7.6 of 10 per
  swing. The same pin with its weight at the bottom lost 2.6, and the 15 cm toy pin 4.3
  (`cad/README.md`).
- **The red mark has to be narrower than the pin.** With a red band as wide as the pin the
  detector found 22 % of the pins in view from 0.9 to 1.5 m; with the 14 mm knob, 46 % (the
  rest are hidden behind others). The rack fit then puts the ten spots within 0.8 cm (median).
- **A ball away from the image centre looks bigger.** Ranging by apparent size read 6 % short
  at 16° off axis. With the correction (`ball_offaxis`) the median range error is 0.3 cm.

### Which ball

A 65 mm orange street hockey ball. It scored 9.2 pins per frame against the billiard ball's
7.8, it leaves the bat 20 % faster and rolls half as far again, and at a third of the weight it
is much easier on the printed clamp. Its mass (50 g assumed, makes vary from 50 to 70 g) and
its rolling resistance on this carpet are unmeasured. The billiard ball works too
(`--ball billiard`, `config/strike_billiard.json`).

## On the real robot

`config/robot_bat.yaml` holds the sim's numbers. In this order:

1. **Print and mount** the bat and ten pins (`cad/README.md`). Check the blade is 12 mm off
   the carpet along its whole length.
2. **Measure** every `MEASURE` line: lens position, ball diameter and mass, a pin.
3. **Colours.** Tune `ball_hsv` and `band_hsv` on a real frame (`/bowl/debug/compressed`).
4. **Ball range.** Put the ball at a taped 0.50 m from the lens and change `ball_r_bias_px`
   until `/bowl/detections` reads 0.50. Then a pin at 0.60 m and `pin_width`.
5. **How the bat throws.** This is the one that decides whether it hits anything.
   Put the robot down with the ball beside it (see `bat_swing_node.py`), mark the floor under
   the axle's middle and under the ball, and run `ros2 run turtlebowl bat_swing` five times,
   filming from above. Measure how far left of the tangent the ball is at 0.2, 0.32, 0.44 and
   0.6 m and put the means in `strike_y`. If you only have time for one number, aim the whole
   pipeline at a single pin and set `strike_trim_deg`.
6. **Carpet.** With nothing in the way, a full swing rolls the hockey ball about 1.4 m in sim
   (rolling resistance 0.05). If yours stops after `d` metres, set `crr = 0.05 * 1.15 / (d - 0.25)`.
7. **One pin, then the rack.** `ros2 launch turtlebowl bowl.launch.py params_file:=.../robot_bat.yaml`.

In sim the first version of step 5 mattered more than anything else: the launch table measured
with open-loop swings was 2.4 cm off at 0.32 m once the whole pipeline ran, because the robot
shifts a little while it turns. Sixteen practice frames corrected it.

## Limits

- **Sim only**, and MuJoCo's pin action is optimistic: `audit/REPORT.md` found pin counts jump
  with 1 cm of offset. Trust the comparisons more than the totals.
- **Unmeasured numbers** the results rest on: the carpet's rolling resistance for this ball
  (0.03 to 0.065 assumed), the hockey ball's mass (50 g assumed), friction between pin and
  carpet, and how fast the real robot gets back up to speed while it pushes the ball.
- **The ball has to start within reach.** There is no "putt" yet to bring a far ball closer.
- **Later balls only know the pins they can see.** A pin hidden behind another is not planned
  around. The first ball is: the rack fit supplies the hidden ones.
- **The score estimate** counts visible knobs, so a hidden pin reads as down.
