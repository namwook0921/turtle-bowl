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
| `perception` | depth image (`method:=cloud`) or RGB image (`method:=color`) + info | `/bowling/ball` (PointStamped), `/bowling/pins` (PoseArray), `/bowling/debug_image` |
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
ros2 launch tb3_bowling real_bowling.launch.py mode:=ram image_topic:=/camera/image_raw
ros2 launch tb3_bowling real_bowling.launch.py mode:=ram perception:=cloud \
    depth_topic:=/camera/camera/depth/image_rect_raw depth_info_topic:=/camera/camera/depth/camera_info
ros2 topic pub --once /bowling/start std_msgs/msg/Empty
```

## Bat demo: hit the ball, no pins (`bat_demo`)

For the printed 35 cm bat in `cad/bat` (branch `bat-cad-and-tb3-mujoco-model`): bolted to the
right side, tip 0.35 m from the axle centre, strike face 10 mm ahead of the axle line, blade
12-52 mm off the floor. Only the ball is used (pin detection is off). The ball has to be in the
camera view at start; it is hit along the line from the robot through the ball.

What the robot does: ball fix -> backs up if the ball is closer than 47 cm -> drives to a point
behind and to the left of the ball -> faces the ball, re-measures -> straight 35 cm run-in so the
bat stops broadside 3 cm behind the ball, 26 cm out along the bat -> turns clockwise to look at
the ball (bearing only) -> clockwise backswing until the bat is 150 deg behind the ball ->
spins counter-clockwise at 2.84 rad/s through the ball and 60 deg past it -> stops.

```bash
ros2 launch tb3_bowling bat_demo.launch.py                  # use_odom:=false if /odom is unreliable
ros2 topic pub -w 1 --once /bowling/start std_msgs/msg/Empty
```

Launch args: `image_topic` / `camera_info_topic` (default `/kiwi/...`), `use_odom`, `aim_deg`
(+ = left of the start line), `launch_trim_deg`, `hit_r`, `w_swing`, `look`, `ball_radius`
(0.033), `compressed`, `cmd_vel_stamped`.

Calibrate `launch_trim_deg` (28 in the sim: the bat drags the ball round with it for a while, so
it leaves ~24 deg left of the face normal). After a few swings: ball goes LEFT of the start
line by A deg -> raise `launch_trim_deg` by A; right -> lower it.

Sim (`python tools/bat_demo_test.py 12 [video_dir] [--no-odom]`, robot 0.35-0.9 m from a 66 mm
57 g ball, ball anywhere in view, odom 1 % noise): 12/12 hit with odometry, direction error
+0.4 +- 1.8 deg; 12/12 with `--no-odom` (dead reckoning from the commands), +1.1 +- 1.0 deg.
Ball leaves at ~0.9 m/s. Nothing touches the ball before the swing in any run.
The sim's dead reckoning is optimistic: the sim wheels follow cmd_vel more closely than a real
TB3 on carpet will.

## What needs retuning on the real robot (all in `config/real.yaml`)
| what | why | how |
|---|---|---|
| Camera intrinsics | sim camera is a perfect pinhole | `ros2 run camera_calibration cameracalibrator` with a checkerboard, so `camera_info` is right |
| `cam_x`, `cam_z` | camera mount position | tape measure, from the floor point under the axle to the lens |
| `cam_pitch_deg` | range to everything depends on it (1° ≈ 10+ cm at 1 m) | ball at a measured distance, `tools/calibrate_pitch.py` |
| `ball_hsv_lo/hi` | real colours/lighting differ from the sim | `tools/save_frame.py` then `tools/tune_hsv.py` |
| `pin_s_max`, `pin_v_min` | pins are found as "white"; a white/grey floor or walls will confuse it | test on your floor; if it fails, use coloured pins or a coloured band and a hue threshold |
| `depth_cam_x/y/z`, `depth_cam_pitch_deg` (cloud) | depth camera mount | tape measure; pitch/height are then refined by the floor fit (copy the logged values) |
| `pin_height_range`, `pin_radius` (cloud) | your pins | measure |
| `plane_threshold` (cloud) | floor flatness, depth noise | raise to ~2 cm on carpet or if the floor fit flickers |
| `cmd_vel_stamped` | some TB3 Jazzy setups use TwistStamped | `ros2 topic info /cmd_vel` on the robot |
| `front_x`, bat geometry, `bat_bias_deg` | must match what you build | measure; bias from a few practice shots |
| Odometry slip | sim odometry has 1% noise; real floor may slip more | check that a 1 m `cmd_vel` drive reads ~1 m in `/odom` |

Things the sim does **not** model: lens distortion, rolling shutter, camera latency
(handled by stamping, but large lag will hurt), reflective or black surfaces that
give no depth, IR interference between depth cameras, and your actual room.
