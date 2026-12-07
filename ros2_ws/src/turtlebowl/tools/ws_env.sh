# source this on the WORKSTATION:   source ros2_ws/src/turtlebowl/tools/ws_env.sh
# Same ROS_DOMAIN_ID as the Pi (tools/pi_bringup.sh); override with `ROS_DOMAIN_ID=12 source ...`.
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}"
export TURTLEBOT3_MODEL=burger
# Both machines must use the same RMW. Humble's default (fastrtps) works; if discovery is flaky over Wi-Fi try
#   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp      (on BOTH, then restart all nodes and `ros2 daemon stop`)
# export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
# Pi and workstation clocks should agree (chrony/ntp): `ros2 run turtlebowl preflight` reports "image age".

[ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash
_ws_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
_ws_root="$(cd "$_ws_here/../../.." && pwd)"          # .../ros2_ws
if [ -f "$_ws_root/install/setup.bash" ]; then
  source "$_ws_root/install/setup.bash"
else
  echo "ws_env: $_ws_root/install/setup.bash not found: run  colcon build --symlink-install  in $_ws_root"
fi
unset _ws_here _ws_root
echo "ws_env: ROS_DOMAIN_ID=$ROS_DOMAIN_ID TURTLEBOT3_MODEL=$TURTLEBOT3_MODEL RMW=${RMW_IMPLEMENTATION:-default}"
