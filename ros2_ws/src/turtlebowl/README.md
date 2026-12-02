# turtlebowl

TurtleBot3 Burger bowling, built to run the **same workstation code** in sim and on the real robot.

This file is the U pusher (`mode: push`, the default). The same nodes can instead swing the printed
bat from `cad/bat` (`mode: bat`): see [README_BAT.md](README_BAT.md), which also compares the two and a
side-carriage version of the U.

```
 Raspberry Pi (real)                         workstation (real AND sim)
 ─────────────────────                       ─────────────────────────────
 turtlebot3_bringup robot.launch.py   ┐      perception_node  (classical CV, vision.py)
 usb_cam usb_cam.launch.py            ├──►   bowler_node      (state machine, game.py)
                                      │          │
 sim: sim_node (MuJoCo) replaces both ┘   ◄──────┘ /cmd_vel
      + Wi-Fi delays + the referee
```

| topic | type | from | note |
|---|---|---|---|
| `/cmd_vel` | geometry_msgs/Twist | bowler | Humble `burger.yaml`: `enable_stamped_cmd_vel: false` |
| `/odom`, `/tf` | nav_msgs/Odometry | robot | odom → base_footprint, encoders + IMU yaw |
| `/scan` | sensor_msgs/LaserScan | robot | LDS at 18 cm: sees walls and desk legs, **not** 15 cm pins or the ball |
| `/image_raw/compressed`, `/camera_info` | CompressedImage, CameraInfo | usb_cam | `/<ROBOT>/...` on namespaced robots (Lab 4) |
| `/bowl/detections` | std_msgs/String (JSON) | perception | ball + pins in base_footprint at the image stamp |
| `/bowl/state` | std_msgs/String (JSON) | bowler | state machine state |
| `/bowl/next` | std_msgs/Empty | person / referee | "the next ball is down" |
| `/clock` | rosgraph_msgs/Clock | sim only | the sim runs slower than real time |

## Run it in sim

```bash
cd ros2_ws
colcon build --packages-select turtlebowl --symlink-install
source /opt/ros/humble/setup.bash && source install/setup.bash
export PYTHONPATH=$HOME/venvs/bowl/lib/python3.10/site-packages:$PYTHONPATH   # mujoco for the ROS python
export MUJOCO_GL=osmesa LP_NUM_THREADS=2                                       # headless software rendering
ros2 launch turtlebowl sim_bowl.launch.py mount:=side_u seed:=3 video:=/tmp/run3.mp4 results:=/tmp/run3.json
```

One launch = one frame (two balls). It ends by itself once the referee has scored both balls.
Useful arguments: `mount:=center_low|side_u|side_cam|high_cam` (and `sidecar_u`, `bat`: README_BAT.md), `ball:=billiard|toy70`,
`pins:=toy15|toy15_slim|paper15|tube10`, `crr:=0.05` (carpet), `release_gap:=0.025`,
`pitch_err:=1.5` / `z_err:=0.01` (mis-measured camera mount), `latency_scale:=2` (worse Wi-Fi),
`camera_info_mode:=default` (uncalibrated fx=fy=700 camera_info).

Many episodes in parallel (each in its own ROS_DOMAIN_ID):

```bash
python3 src/turtlebowl/tools/run_episodes.py /tmp/runs/side_u --seeds 0-15 --mount side_u --jobs 4 --video-first 2
```

Without ROS (fast debugging only; the ROS launch is the real test):
`python tools/dev_loop.py SEED MOUNT [video.mp4]`, `tools/check_vision.py`, `tools/physics_sweep.py`, `tools/mount_views.py`.

## Run it on the robot

On the Pi (ssh): `ros2 launch turtlebot3_bringup robot.launch.py` and `ros2 launch usb_cam usb_cam.launch.py` (as in Lab 4).
On the workstation: measure and fill in `config/robot.yaml`, then

```bash
ros2 launch turtlebowl bowl.launch.py params_file:=/path/to/robot.yaml
ros2 topic pub --once /bowl/next std_msgs/msg/Empty   # after putting the ball down for ball 2
```

Check first: `ros2 topic list` shows `/image_raw/compressed` (needs `ros-humble-compressed-image-transport` on the Pi;
otherwise set `compressed: false` and `image_topic: /image_raw`, and expect dropped frames over Wi-Fi).

## What the sim models, and what it guesses

Measured or from documentation: Burger dimensions, wheel/LDS/IMU positions (URDF), firmware speed limits,
LDS geometry, webcam focal length (Lab 6), camera tilt (Lab 4 staff value), billiard ball on loop-pile carpet
rolling resistance (Brearley & de Mestre, ANZIAM J.).

Guessed (tagged `UNMEASURED` in `sim/world.py`): carpet rolling resistance for *our* carpet and ball, the toy
pins' mass/shape, pin–carpet friction, camera height (4.5 cm), U pusher size, lighting, room layout,
Wi-Fi delays, lens distortion. The sim randomises the most important of these per episode.
