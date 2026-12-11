# tb3_bowling: same ROS 2 code in MuJoCo and on the TurtleBot

```
             SIM                                   REAL
  mujoco_bridge  (this package)         turtlebot3_bringup + camera driver
        │  /camera/image_raw  or  /camera/depth/image_rect_raw,  ▲ /cmd_vel
        │  camera_info, /odom, /tf                              │
        ▼                                                       │
  perception ── /bowling/ball, /bowling/pins ──► bowler ────────┘
  (identical nodes; only config/sim.yaml vs config/real.yaml differ)
```

| node | in | out |
|---|---|---|
| `mujoco_bridge` (sim only) | `/cmd_vel` | `/camera/image_raw`, `/camera/depth/image_rect_raw` (32FC1 m), both `camera_info`s, `/odom`, `/tf`, `/clock`, `/sim/*` ground truth |
| `perception` | depth image (`method:=cloud`) or RGB image (`method:=color`) + info | `/bowling/ball` (PointStamped), `/bowling/pins` (PoseArray), `/bowling/head_pin` (PointStamped), `/bowling/debug_image` |
| `bowler` | `/odom`, detections, `/bowling/start` | `/cmd_vel`, `/bowling/state` |

The robot-specific logic is in plain Python under `tb3_bowling/core/`
(`pointcloud.py`, `perception.py`, `planner.py`), with no ROS imports, so it can be unit-tested
and run in the fast closed-loop harness (`tools/closed_loop_test.py`).

## Perception: two methods
**`cloud` (default in sim): depth camera point cloud, the HW5 approach** (`core/pointcloud.py`)
1. Depth image → 3D points in `base_footprint` (intrinsics + camera mount).
2. **RANSAC plane fit** for the floor (3-point samples, only near-horizontal planes,
   1.2 cm inlier threshold), then a **least-squares refit** on the inliers (SVD).
3. Heights are measured from the *fitted* floor, so a wrong camera pitch or height
   is corrected automatically (the node logs the fitted values; a 3° pitch error
   moves the ball estimate by only 0.5 cm, vs ~10 cm for the colour method).
4. Points 1.5–45 cm above the floor are clustered on a 2 cm grid (connected components).
5. Each cluster is classified by shape: **ball** = top at ≈2R, ≈2R wide, and a sphere fit
   (fixed-radius Gauss-Newton for the centre, free algebraic fit must give R ± 1.5 cm);
   **pins** = 12–27 cm tall, wide clusters split on a 1 cm grid, centre = visible
   surface pushed back by the pin radius.

No colours, so lighting, floor texture and white walls don't matter. Needs a depth
camera (ASSUMPTION: an Intel RealSense D435/D435i-class camera, 424×240, on the camera
mount; a stock Burger's LDS LiDAR scans at ~17 cm and can't see a 10 cm ball).

**`color`: RGB camera** (`core/perception.py`): HSV ball + white pins, pixel rays
intersected with the floor. Works with just the Pi camera, but needs colour/lighting
tuning and an accurate camera pitch.

## Realistic sim (`realistic:=true`, default)
Wood plank floor (procedural texture), room walls, 3 randomised ceiling lights,
per-episode camera exposure/white balance/gamma, sensor noise, motion blur while
turning, JPEG artefacts; depth noise like a D435 (σ = 1.5 mm + 0.3%·z², no returns
under 0.2 m, edge dropouts, 2% random holes).

## What the bowler does
1. **SCAN**: turn in 35° steps, stop, look, until it has seen the ball and the pins.
2. **GOTO_OBS**: drive to 45 cm behind the ball and 15 cm to the side, looking down the lane
   (from straight behind, a 10 cm ball hides the head pin from a 9.5 cm-high camera).
3. **OBSERVE**: re-measure ball and pins from close up and re-plan. Head pin = front-most
   pin (point cloud) or the centre of the rack's spread (colour).
4. Strike
   - **ram**: go to 40 cm behind the ball on the ball→head-pin line, **CHECK** the ball again
     from there and shift the start if it's more than 8 mm off the line (up to twice), then
     drive straight at 0.22 m/s. A 2 cm offset was enough to make the ball glance off the head pin.
   - **bat**: go to a point beside the ball, rotate so the bat points away, back into the
     strike pose (ball 21 cm out on the bat side), then spin CCW at 2.84 rad/s.
Everything is in the `odom` frame; detections are only trusted while the robot is stopped.

## Sim results (10 random starts per mode, robot starts 0.5–0.9 m from the ball facing anywhere)
Realistic room, point-cloud perception (`tools/closed_loop_test.py`, `PERCEPTION=cloud REALISTIC=1`):

| mode | finished | hit the pins | pins down (mean) | ball speed | time to strike | head-pin aim error (lateral) |
|---|---|---|---|---|---|---|
| ram + clear cover | 10/10 | 10/10 | 1.3 | 0.21 m/s | ~35 s | 0.2 cm |
| bat 25 cm + clear cover | 10/10 | 10/10 | 3.9 | 0.45 m/s | ~30 s | 0.3 cm |

For comparison, the colour method in the same realistic room: bat finished 5/9 and hit
2/9 (white walls and lighting confuse the white-pin mask). In the plain checker-floor
scene it does fine (ram 9/10 hit, bat 10/10).

Static check from 30 random poses (`tools/check_pointcloud.py`): ball seen 30/30 with
<1 cm error, nearest pin 1.3 cm mean; floor fit recovers camera height to 1 mm and
pitch to 0.1°. Videos in `results/`.

## Run in sim
```bash
# ROS 2 Jazzy (Humble should also work), plus: pip install mujoco opencv-python numpy
cd ros2_ws && colcon build && source install/setup.bash
ros2 launch tb3_bowling sim_bowling.launch.py mode:=ram      # or mode:=bat
#   perception:=cloud|color  realistic:=true|false
ros2 run rqt_image_view rqt_image_view /bowling/debug_image  # see what the robot sees
ros2 topic echo /bowling/state
```
Without ROS: `PERCEPTION=cloud REALISTIC=1 python tools/closed_loop_test.py ram 5` runs the same
perception + planner directly against MuJoCo (add `VIDEO=out_dir` for MP4s).
`python tools/check_pointcloud.py out_dir 30 3` checks the point-cloud detector against
ground truth (last argument: deliberate camera pitch error in degrees).

## Run on the real robot
```bash
# on the TurtleBot
ros2 launch turtlebot3_bringup robot.launch.py
ros2 run camera_ros camera_node      # or v4l2_camera; any driver publishing an Image
# or, with a depth camera:
ros2 launch realsense2_camera rs_launch.py depth_module.depth_profile:=424x240x15
# on the robot or your laptop (same ROS_DOMAIN_ID)
ros2 launch tb3_bowling real_bowling.launch.py mode:=ram     # camera topics default to /kiwi/...
ros2 launch tb3_bowling real_bowling.launch.py mode:=ram perception:=cloud \
    depth_topic:=/camera/camera/depth/image_rect_raw depth_info_topic:=/camera/camera/depth/camera_info
ros2 topic pub --once /bowling/start std_msgs/msg/Empty
```

## Pin recognition with the RGB camera (`core/pins.py`)
Publishes `/bowling/pins` (PoseArray, pin centres, nearest first) and `/bowling/head_pin`
(PointStamped, the nearest pin) in `base_footprint`, next to `/bowling/ball`.

How it works: a colour mask (whole white pins, or a coloured tape band) → each pin head is a
peak of a blob's top outline, so touching pins still come out one by one → the pin's
distance comes from the **known pin height**: the top of the pin and its foot must both be
where a real pin standing there would put them. That rejects walls, glare, tape lines and the
ball, and because a camera pitch error moves the top and the foot in opposite directions, the
pins also **measure the pitch error** and correct it every frame (logged, so you can fix
`cam_pitch_deg`). When the feet are hidden (e.g. behind the ball) the last correction is reused.

Sim check (`tools/check_pins_sim.py`, 30 random views of a 10-pin rack 1.1–2 m away):

| scene / pins | camera pitch error | head pin found within 5 cm | per-pin error (median) | false pins |
|---|---|---|---|---|
| plain floor, white pins, old detector | 0° / +2° / −2° | 24 / 0 / 0 of 30 | 3.1 / 47 / 92 cm | 11/186, 196/198, 19/19 |
| plain floor, white pins, new | 0° / +2° / −2° | 29 / 28 / 28 of 30 | 1.3 / 1.3 / 1.3 cm | 11/200, 12/196, 16/166 |
| light-grey room, red tape round the pin tops (`pin_color: hsv`) | +2° | 24 of 30 | 1.3 cm | 10/229 |
| light-grey room, white pins | 0° | 0 of 30 | | white wall merges with the pins |

So: **white pins need a darker floor and a darker background behind them.** If the wall
behind the lane is light, wrap a 2–4 cm band of red, orange or green tape (not blue: that's the
ball) round the top of each pin and use `pin_color: hsv`.

### Tune it on kiwi (class PC, distrobox; every terminal: `export ROS_DOMAIN_ID=23`)
```bash
cd ~/ros_workspaces/project/turtle-bowl/ros2_ws
colcon build --packages-select tb3_bowling && source install/setup.bash
# robot bringup running (camera comes up with it). Pins on the lane, robot ~1 m behind them:
python3 src/tb3_bowling/tools/save_frame.py /kiwi/image_raw pins.png      # writes pins.png + pins.json
# box ONE pin (x0 y0 x1 y1 in pixels, from any image viewer); add --mark ... for tape
python3 src/tb3_bowling/tools/tune_pins.py pins.png 300 200 330 290
python3 src/tb3_bowling/tools/tune_pins.py pins.png 300 200 330 290 --mark 305 200 325 212
# put the printed values + your pin's height/width in config/real.yaml, then check offline:
python3 src/tb3_bowling/tools/check_pins.py pins.png                       # -> pins_pins.png
python3 src/tb3_bowling/tools/check_pins.py pins.png pin_v_min=150         # try a value
# live (robot does not move):
colcon build --packages-select tb3_bowling && source install/setup.bash
ros2 launch tb3_bowling perception.launch.py
ros2 run rqt_image_view rqt_image_view /bowling/debug_image     # second terminal
ros2 topic echo /bowling/head_pin                                # third terminal
```
In the debug image the pin mask is magenta, the head pin a green triangle with its x,y, other
pins red, rejected candidates grey crosses. `check_pins.py` also prints why candidates were
rejected (`short`: mask covers too little of a pin, `tall`/`wide`: bigger than a pin, `far`).

## What needs retuning on the real robot (all in `config/real.yaml`)
| what | why | how |
|---|---|---|
| Camera intrinsics | sim camera is a perfect pinhole | `ros2 run camera_calibration cameracalibrator` with a checkerboard, so `camera_info` is right |
| `cam_x`, `cam_z` | camera mount position | tape measure, from the floor point under the axle to the lens |
| `cam_pitch_deg` | range to everything depends on it (1° ≈ 10+ cm at 1 m) | ball at a measured distance, `tools/calibrate_pitch.py` |
| `ball_hsv_lo/hi` | real colours/lighting differ from the sim | `tools/save_frame.py` then `tools/tune_hsv.py` |
| `pin_height`, `pin_width`, `pin_base_radius` | ranging uses the pin's real size | measure one pin |
| `pin_color`, `pin_s_max`/`pin_v_min` or `pin_hsv_lo/hi` | real colours/lighting; a light floor or wall confuses white pins | `tools/tune_pins.py`, then `tools/check_pins.py` (see above) |
| `depth_cam_x/y/z`, `depth_cam_pitch_deg` (cloud) | depth camera mount | tape measure; pitch/height are then refined by the floor fit (copy the logged values) |
| `pin_height_range`, `pin_radius` (cloud) | your pins | measure |
| `plane_threshold` (cloud) | floor flatness, depth noise | raise to ~2 cm on carpet or if the floor fit flickers |
| `cmd_vel_stamped` | some TB3 Jazzy setups use TwistStamped | `ros2 topic info /cmd_vel` on the robot |
| `front_x`, bat geometry, `bat_bias_deg` | must match what you build | measure; bias from a few practice shots |
| Odometry slip | sim odometry has 1% noise; real floor may slip more | check that a 1 m `cmd_vel` drive reads ~1 m in `/odom` |

Things the sim does **not** model: lens distortion, rolling shutter, camera latency
(handled by stamping, but large lag will hurt), reflective or black surfaces that
give no depth, IR interference between depth cameras, and your actual room.
