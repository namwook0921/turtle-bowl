# Deploying TurtleBowl (bat) on the real TurtleBot3

For: TurtleBot3 Burger with the printed bat (`cad/bat`) on the right and, optionally, the U (`cad/u`)
on the left; a blue light ball; red pins (all red, no knob) printed at 68.5 % of the CAD (65 mm tall). Everything below was written
and tested in simulation and on saved images. **No ROS node has run on a robot yet**, so the first
session is a shake-down: go in order, and stop at the first step that does not behave.

Two computers:

- **Pi** (on the robot, Ubuntu 22.04 + ROS 2 Humble): motors, odometry, LiDAR, webcam.
- **Workstation** (laptop, ROS 2 Humble, same Wi-Fi, same `ROS_DOMAIN_ID`): perception, the game, the safety node.

## 0. Before you power anything

| What | Where it goes | How |
|---|---|---|
| Ball mass (g) (diameter is measured: 2.8 in = 71.1 mm; it is a wiffle ball, estimated 28 g) | `ball_mass` (and `ball_radius` if you re-measure) | kitchen scale; calipers to re-check the diameter. Then `python tools/bat_make_config.py --ball-d MM --ball-mass G` rewrites `config/robot_bat.yaml` (keep a copy if you edited it by hand) |
| One pin: height, width at the top, mass | `pin_height`, `band_width` (= the width at the top, 21 mm), `pin_mass` | defaults are 68.5 % of the CAD (65.1 mm, 21 mm, 3.4 g). Calipers on one pin; weigh it if you can |
| Rack spacing (centre to centre) | `rack_spacing` | whatever you set the pins up at; default 52 mm (0.685 x 76) |
| Camera: lens position and height | `cam_x`, `cam_y`, `cam_z` | tape measure from the wheel axle line, the robot's centre line and the floor |
| Bat blade 12 mm off the floor | | check along the whole blade, on the carpet you will play on |

The pins are **all red with no knob**, so the detector (`pin_solid: true`, already set in `config/robot_bat.yaml`) finds each pin from its red
silhouette: the top edge and the foot give the range. This is harder than a knob on a white body (`--pins print685`, `pin_scaled: true`).
In sim it finds about 75 to 85 % of the nearest pin and roughly half of the other pins that are not hidden behind another (range median 1 cm),
and the rack fit succeeds in about 70 % of views, with fewer detections beyond 1.4 m. So: **set the rack up within about 1.2 m of where the robot
looks at it**, keep the lighting even, and expect the robot to look from a second place when the first view is not enough. Pins hidden behind
others are not reported by design; the rack fit fills them in.

Fasteners and printing: `cad/README.md`. Mount the bat (two lug screws on the right plate edge) and
keep a 35 cm circle around the robot clear: the bat sweeps all of it.

## 1. Pi

```bash
# on the Pi, once per boot
export ROS_DOMAIN_ID=30                  # same number on the workstation
bash tools/pi_bringup.sh                 # robot.launch.py (motors, odom, LiDAR) + usb_cam; Ctrl-C stops both
```

The camera needs a `camera_info`, or perception waits forever (fx = 0). Make one from the Lab 6 calibration and copy it to the Pi:

```bash
python tools/make_camera_info.py --mode centred --out camera_info.yaml
scp camera_info.yaml <pi>:~/camera_info.yaml
```

`centred` keeps the calibrated focal lengths (664 / 663 px) and puts the principal point at the image centre
with no distortion: the Lab 6 principal point (271, 203) and distortion are under-constrained (`audit/REPORT.md` #3: an equally good fit
gives (337, 248)), and trusting them can put bearings off by 4 to 5 degrees. **The default `/camera_info` of the lab image
(700, 320, 240) is wrong for this webcam too.** Step 3 checks whichever you use. If your lab image already starts the camera, skip
that half of `pi_bringup.sh` (`SKIP_CAMERA=1`) but make sure the `camera_info` it publishes is this one.

## 2. Workstation

```bash
cd ros2_ws
colcon build --packages-select turtlebowl --symlink-install     # symlink: yaml edits take effect without rebuilding
source tools/ws_env.sh                                          # or: source install/setup.bash + the same ROS_DOMAIN_ID
ros2 run turtlebowl preflight
```

`preflight` listens for six seconds and prints PASS / WARN / FAIL for: odometry, LiDAR, camera rate,
camera clock skew, `camera_info`, perception output, and whether anything listens on `/cmd_vel`.
Fix every FAIL before going on. (A `WARN` about frame age usually means the Pi's clock is off: `chronyc`/`ntpdate` both machines.)

## 3. Look at what the camera sees (robot stationary, no motors)

Under the lights you will play in, with the ball and a few pins in view at 0.5 to 1.2 m:

```bash
ros2 run turtlebowl grab_frame --ros-args -p out_dir:=frames -p n:=5 -p period_s:=1.0
python tools/hsv_tune.py frames/frame_0.jpg ball     # sliders; press s to print the yaml line, q to quit
python tools/hsv_tune.py frames/frame_0.jpg pin
python tools/check_frames.py frames --params src/turtlebowl/config/robot_bat.yaml --out frames/annotated
```

Edit `ball_hsv` / `band_hsv` in the yaml until the ball is the only thing in the ball mask and every
pin (the whole red silhouette) is in the pin mask, then rerun `check_frames.py` and look at
`frames/annotated/*.jpg` (picture on top, the two masks below). Two things to watch for: blue things
that are not the ball (a jacket, a monitor) and the red of anything else in the room.

**Ball range.** Put the ball at a taped 0.50 m from the lens, run `check_frames.py`, read the range, then

```bash
python tools/calib_calc.py ball-bias --read 0.53 --true 0.50 --fx <camera_info k[0]> --ball-r 0.03556 --old-bias -0.6
```

and put the printed `ball_r_bias_px` in the yaml. Then check the geometry with the ball on tape marks: **0.3, 0.5 and 0.8 m straight ahead, and
the same distances with the ball at the left and right edges of the picture**. Ranges should agree within about 1.5 cm and bearings
within 1 degree. Errors that grow toward the edges mean the lens model is wrong: recalibrate with a checkerboard held in
all parts of the image, especially the bottom third. Then one pin at 0.60 m: the range should be within about 1.5 cm;
if not, change `pin_width` (the detector adds half of it to the range to reach the pin's axis; it was fitted in sim, so correct it first), then check `pin_height` and `cam_z`. One pixel of foot position is 3 to 5 cm of range at 1.2 to 1.5 m: do not expect better than that far out.

## 4. How the bat throws (the step that decides whether it hits anything)

The launch table in the yaml is the simulator's (blue 71 mm ball, motors at 57 rpm). The real swing
will differ, so measure it. Robot on the carpet, **no pins**, the ball 26.5 cm from the middle of the axle on the
right and about 6 cm ahead of the axle line; mark the floor under the axle and under the ball.

```bash
ros2 launch turtlebowl bat_real.launch.py speed_scale:=0.5      # first: everything half speed, watch only (Ctrl-C when it starts to search)
ros2 run turtlebowl bat_swing                                   # one practice swing, five times, filmed from above
```

Measure how far to the left of the tangent the ball is at 0.2, 0.32, 0.44 and 0.6 m (`README_BAT.md`, step 5);
put the means in `strike_y` (or, with little time, aim at one pin and set `strike_trim_deg`:
`python tools/calib_calc.py trim --miss 4 --distance 1.1`). A full swing with nothing in the way:
`python tools/calib_calc.py crr --distance <metres rolled>` gives `crr`.

Expect the real swing to be slower than the sim's: the XL430 motors do 57 rpm no load, so the
robot spins at about 2.4 rad/s, not 2.84. The table above already assumes 57 rpm.

## 5. Dry runs, then the game

1. **One pin, slow.** One pin standing 0.8 m from the ball, `speed_scale:=0.5`. It should search, plan, drive round, swing.
2. **One pin, full speed.** `ros2 launch turtlebowl bat_real.launch.py` (uses `config/robot_bat.yaml`).
3. **The rack.** Ten pins at the spacing in the yaml, ball 0.33 to 0.60 m in front of the nearest pin. After a ball:
   clear the fallen pins, put the next ball down, `ros2 topic pub --once /bowl/next std_msgs/msg/Empty`.
4. Add `record:=true` to keep a bag of every run (`bags/<time>/`): the first thing to look at when something went wrong.

Options of `bat_real.launch.py`: `params_file`, `speed_scale`, `record`, `use_safety`, `namespace`
(Lab 4 robots are namespaced: `/<ROBOT>/image_raw/compressed`; also set `image_topic` and `camera_info_topic` in the yaml).

## 6. Safety

- **Emergency stop:** `ros2 topic pub --once /bowl/estop std_msgs/msg/Empty` (latches zero velocity); `/bowl/resume` clears it. Keep a terminal ready with the command typed. Also keep a hand near the power switch for the first runs.
- The **safety node** sits between the game and `/cmd_vel`: clamps speed to the Burger's limits (times `speed_scale`), sends zero when the game stops talking for 0.5 s, and stops forward driving if the LiDAR sees something within 15 cm ahead. The LiDAR plane is 18 cm up: it does **not** see the ball, the pins, or anything shorter than that, and it does not watch the bat's circle. Keep people and feet out of the 35 cm circle.
- If the game node crashes, the safety node zeroes the robot after 0.5 s. If the *safety* node or the workstation dies, the Burger firmware's own timeout stops it, but do not rely on it: unplug or switch off.

## 7. When it goes wrong

| What you see | Likely cause |
|---|---|
| `preflight`: no camera frames | usb_cam not running on the Pi, wrong `ROS_DOMAIN_ID`, firewall (DDS needs multicast on the Wi-Fi) |
| preflight: frame age > 0.5 s | clocks differ between Pi and workstation, or Wi-Fi is saturated: use `compressed: true` (default) |
| robot spins and never finds the ball | `ball_hsv` too tight under these lights: `check_frames.py` on a frame |
| it finds some pins but plans nothing | fewer than `min_pins` (3) pins detected: pin mask in `check_frames.py`; move the rack closer (under 1.2 m) |
| ball is hit but passes left or right of the pins | `strike_trim_deg` (step 4) |
| ball stops short of the pins | `crr`; or a slower swing than the table says: redo `strike_v` from a practice swing |
| robot refuses shots ("no stance") | ball closer than 0.33 m to the pins, or a wall within 0.37 m: the bat needs the clear circle |
| bat hits a standing pin | `rack_spacing` or `bat_tip_r` in the yaml wrong; ball too close to the rack |

## What is not verified

- Nothing here has run on the robot. The ROS nodes have never been launched (no ROS on the dev machine).
- Ball mass, diameter, the carpet's rolling resistance, real pin friction: assumed. Sections 0, 3, 4 are the measurements.
- All-red pins are the hardest case for the detector: in sim it finds about half of the pins that are not hidden, and the nearest pin 75 to 85 % of the time. The real webcam's focus, exposure, the real carpet and the lighting will change this. Section 3 is where you find out. If it is too weak, the quickest fixes are a closer rack, even lighting, and (if you can) a white card behind the pins.
