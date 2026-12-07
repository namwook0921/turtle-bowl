#!/usr/bin/env bash
# Run ON THE RASPBERRY PI (Ubuntu 22.04 + ROS 2 Humble): TurtleBot3 bringup + the USB camera.
#   ROS_DOMAIN_ID=30 ./pi_bringup.sh          (Ctrl-C stops both)
# NOTE: the Lab 4 staff launch may already start the camera (and publish /image_raw/compressed
# and /camera_info). Check with `ros2 topic list` first; if so run with SKIP_CAMERA=1.
# Env overrides: ROS_DOMAIN_ID (30), SKIP_CAMERA, CAMERA_DEV (/dev/video0), CAM_W (640), CAM_H (480),
#                CAM_FPS (30.0), CAM_INFO (~/camera_info.yaml), TB3_WS (~/turtlebot3_ws)

source /opt/ros/humble/setup.bash
[ -f "${TB3_WS:-$HOME/turtlebot3_ws}/install/setup.bash" ] && source "${TB3_WS:-$HOME/turtlebot3_ws}/install/setup.bash"
export TURTLEBOT3_MODEL=burger
export LDS_MODEL=LDS-01
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}"
echo "pi_bringup: ROS_DOMAIN_ID=$ROS_DOMAIN_ID TURTLEBOT3_MODEL=$TURTLEBOT3_MODEL LDS_MODEL=$LDS_MODEL"

PIDS=()
cleanup() {
  trap - INT TERM EXIT
  echo "pi_bringup: stopping ..."
  # send zero velocity so a half-finished command does not keep the wheels turning
  timeout 3 ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}" >/dev/null 2>&1
  for p in "${PIDS[@]}"; do kill -INT "$p" 2>/dev/null; done
  sleep 1
  for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done
  wait 2>/dev/null
}
trap cleanup INT TERM EXIT

ros2 launch turtlebot3_bringup robot.launch.py &
PIDS+=($!)

if [ -z "$SKIP_CAMERA" ]; then
  # camera_info.yaml: the calibration file (Lab 4 / camera_calibration). Without it fx=0 and perception waits forever.
  # Parameter names are for usb_cam 0.6-0.8 (ros-humble-usb-cam). Check yours: `ros2 param list /usb_cam` after start.
  #   pixel_format:  mjpeg2rgb (0.7+, decodes MJPEG; needed for /image_raw/compressed to be cheap)
  #                  mjpeg or yuyv on 0.6.x -> use `-p pixel_format:=mjpeg` there
  #   Alternative launch:  ros2 launch usb_cam camera.launch.py   (0.7+; edit its params yaml instead)
  #   Alternative node:    ros2 run v4l2_camera v4l2_camera_node --ros-args -p video_size:="[640,480]"
  ros2 run usb_cam usb_cam_node_exe --ros-args \
    -p video_device:="${CAMERA_DEV:-/dev/video0}" \
    -p image_width:="${CAM_W:-640}" -p image_height:="${CAM_H:-480}" \
    -p pixel_format:=mjpeg2rgb \
    -p framerate:="${CAM_FPS:-30.0}" \
    -p camera_info_url:="file://${CAM_INFO:-$HOME/camera_info.yaml}" &
  PIDS+=($!)
else
  echo "pi_bringup: SKIP_CAMERA set, not starting usb_cam"
fi

wait
