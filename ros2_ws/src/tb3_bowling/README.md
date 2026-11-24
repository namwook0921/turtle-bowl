# tb3_bowling: same ROS 2 code in MuJoCo and on the TurtleBot

```
             SIM                                   REAL
  mujoco_bridge  (this package)         turtlebot3_bringup + camera driver
        │  /camera/image_raw, /camera/camera_info, /odom, /tf   ▲ /cmd_vel
        ▼                                                       │
  perception ── /bowling/ball, /bowling/pins ──► bowler ────────┘
  (identical nodes; only config/sim.yaml vs config/real.yaml differ)
```

| node | in | out |
|---|---|---|
| `mujoco_bridge` (sim only) | `/cmd_vel` | `/camera/image_raw`, `/camera/camera_info`, `/odom`, `/tf`, `/clock`, `/sim/*` ground truth |
| `perception` | camera image + info | `/bowling/ball` (PointStamped), `/bowling/pins` (PoseArray, pin feet), `/bowling/debug_image` |
| `bowler` | `/odom`, detections, `/bowling/start` | `/cmd_vel`, `/bowling/state` |

The robot-specific logic is in plain Python under `tb3_bowling/core/`
(`perception.py`, `planner.py`), with no ROS imports, so it can be unit-tested
and run in the fast closed-loop harness (`tools/closed_loop_test.py`).

## What the bowler does
1. **SCAN**: turn in 35° steps, stop, look, until it has seen the ball and the pins.
2. **GOTO_OBS**: drive to 45 cm behind the ball and 15 cm to the side, looking down the lane
   (from straight behind, a 10 cm ball hides the head pin from a 9.5 cm-high camera).
3. **OBSERVE**: re-measure ball and pins from close up and re-plan.
4. Strike
   - **ram**: go to 40 cm behind the ball on the ball→head-pin line, then drive straight at 0.22 m/s.
   - **bat**: go to a point beside the ball, rotate so the bat points away, back into the
     strike pose (ball 21 cm out on the bat side), then spin CCW at 2.84 rad/s.
Everything is in the `odom` frame; detections are only trusted while the robot is stopped.

## Sim results (10 random starts per mode, robot starts 0.5–0.9 m from the ball facing anywhere)
| mode | finished | hit the pins | pins down (mean) | ball speed | time to strike |
|---|---|---|---|---|---|
| ram + clear cover | 10/10 | 9/10 | 1.0 | 0.22 m/s | ~27 s |
| bat 25 cm + clear cover | 10/10 | 10/10 | 3.3 | 0.46 m/s | ~30 s |

Head-pin estimate from the observation pose: ±2.4 cm sideways (1σ), ball ±1.4 cm
(`tools/check_aim.py`, `tools/check_perception.py`). Videos in `results/`.

## Run in sim
```bash
# ROS 2 Jazzy (Humble should also work), plus: pip install mujoco opencv-python numpy
cd ros2_ws && colcon build && source install/setup.bash
ros2 launch tb3_bowling sim_bowling.launch.py mode:=ram      # or mode:=bat
ros2 run rqt_image_view rqt_image_view /bowling/debug_image  # see what the robot sees
ros2 topic echo /bowling/state
```
Without ROS: `python tools/closed_loop_test.py ram 5` runs the same perception + planner
directly against MuJoCo (add `VIDEO=out_dir` for MP4s).

## Run on the real robot
```bash
# on the TurtleBot
ros2 launch turtlebot3_bringup robot.launch.py
ros2 run camera_ros camera_node      # or v4l2_camera; any driver publishing an Image
# on the robot or your laptop (same ROS_DOMAIN_ID)
ros2 launch tb3_bowling real_bowling.launch.py mode:=ram image_topic:=/camera/image_raw
ros2 topic pub --once /bowling/start std_msgs/msg/Empty
```

## What needs retuning on the real robot (all in `config/real.yaml`)
| what | why | how |
|---|---|---|
| Camera intrinsics | sim camera is a perfect pinhole | `ros2 run camera_calibration cameracalibrator` with a checkerboard, so `camera_info` is right |
| `cam_x`, `cam_z` | camera mount position | tape measure, from the floor point under the axle to the lens |
| `cam_pitch_deg` | range to everything depends on it (1° ≈ 10+ cm at 1 m) | ball at a measured distance, `tools/calibrate_pitch.py` |
| `ball_hsv_lo/hi` | real colours/lighting differ from the sim | `tools/save_frame.py` then `tools/tune_hsv.py` |
| `pin_s_max`, `pin_v_min` | pins are found as "white"; a white/grey floor or walls will confuse it | test on your floor; if it fails, use coloured pins or a coloured band and a hue threshold |
| `cmd_vel_stamped` | some TB3 Jazzy setups use TwistStamped | `ros2 topic info /cmd_vel` on the robot |
| `front_x`, bat geometry, `bat_bias_deg` | must match what you build | measure; bias from a few practice shots |
| Odometry slip | sim odometry has 1% noise; real floor may slip more | check that a 1 m `cmd_vel` drive reads ~1 m in `/odom` |

Things the sim does **not** model: motion blur, auto-exposure, lens distortion,
camera latency (handled by stamping, but large lag will hurt), shadows/reflections
of your room, and pins that don't look like the sim's.
