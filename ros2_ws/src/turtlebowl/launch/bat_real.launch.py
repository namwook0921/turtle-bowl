"""Workstation side of the REAL robot: perception + bowler (+ safety filter, static camera TF, bag).

  ros2 launch turtlebowl bat_real.launch.py                         # robot_bat.yaml, safety on
  ros2 launch turtlebowl bat_real.launch.py speed_scale:=0.3        # slow dry-run
  ros2 launch turtlebowl bat_real.launch.py record:=true            # also ros2 bag record into bags/<timestamp>
  ros2 launch turtlebowl bat_real.launch.py namespace:=tb3_1        # Lab-4 robots: /tb3_1/image_raw/compressed ...
  ros2 launch turtlebowl bat_real.launch.py params_file:=/path/my.yaml use_safety:=false

On the Pi first (tools/pi_bringup.sh): turtlebot3_bringup robot.launch.py + the camera. Then `ros2 run turtlebowl preflight`.
With use_safety the bowler's /cmd_vel is remapped to /bowl/cmd_vel_raw and safety_node publishes the real /cmd_vel.
Emergency stop:  ros2 topic pub --once /bowl/estop std_msgs/msg/Empty     resume: /bowl/resume
"""
import math
import os
import time

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

CAM_DEFAULTS = dict(cam_x=0.044, cam_y=0.0, cam_z=0.045, cam_pitch_up_deg=8.12, cam_roll_deg=0.0)
BAG_TOPICS = ["/odom", "/scan", "/image_raw/compressed", "/camera_info", "/bowl/detections", "/bowl/state",
              "/bowl/safety", "/cmd_vel", "/bowl/cmd_vel_raw"]


def camera_params(path):
    """cam_* values from <params file>: bowl_perception.ros__parameters, with the defaults as fallback."""
    out = dict(CAM_DEFAULTS)
    try:
        with open(path) as f:
            p = ((yaml.safe_load(f) or {}).get("bowl_perception") or {}).get("ros__parameters") or {}
        out.update({k: float(p[k]) for k in CAM_DEFAULTS if k in p})
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        pass
    return out


def ns_topic(ns, topic):
    ns = ns.strip("/")
    return f"/{ns}{topic}" if ns else topic


def truthy(s):
    return str(s).strip().lower() in ("1", "true", "yes", "on")


def setup(context):
    arg = lambda k: LaunchConfiguration(k).perform(context)
    params_file, ns = arg("params_file"), arg("namespace").strip("/")
    scale, safety, record = float(arg("speed_scale")), truthy(arg("use_safety")), truthy(arg("record"))
    T = lambda t: ns_topic(ns, t)
    cam = camera_params(params_file)

    perc_params = [params_file]
    if ns:      # the params file names the global topics; a namespaced robot overrides them
        perc_params.append(dict(image_topic=T("/image_raw/compressed"), camera_info_topic=T("/camera_info")))
    sensor_map = [("/odom", T("/odom")), ("/scan", T("/scan"))] if ns else []
    cmd_out = T("/cmd_vel")

    nodes = [
        Node(package="turtlebowl", executable="perception_node", name="bowl_perception", output="screen",
             parameters=perc_params),
        Node(package="turtlebowl", executable="bowler_node", name="bowler", output="screen",
             parameters=[params_file],
             remappings=sensor_map + [("/cmd_vel", "/bowl/cmd_vel_raw" if safety else cmd_out)]),
        # for RViz (perception uses its own cam_* parameters, read from the same file as here)
        Node(package="tf2_ros", executable="static_transform_publisher", name="camera_tf",
             arguments=["--x", str(cam["cam_x"]), "--y", str(cam["cam_y"]), "--z", str(cam["cam_z"]),
                        "--roll", str(math.radians(cam["cam_roll_deg"])),
                        "--pitch", str(-math.radians(cam["cam_pitch_up_deg"])),
                        "--yaw", "0", "--frame-id", "base_link", "--child-frame-id", "camera"]),
    ]
    if safety:
        nodes.append(Node(package="turtlebowl", executable="safety_node", name="safety", output="screen",
                          parameters=[dict(speed_scale=scale)],
                          remappings=([("/scan", T("/scan"))] if ns else []) + [("/cmd_vel", cmd_out)]))
    elif scale != 1.0:
        nodes.append(LogInfo(msg="WARNING: speed_scale only works with use_safety:=true; it is ignored"))

    bag = f"bags/{time.strftime('%Y%m%d_%H%M%S')}"
    if record:
        os.makedirs("bags", exist_ok=True)
        topics = [T(t) if t in ("/odom", "/scan", "/image_raw/compressed", "/camera_info", "/cmd_vel") else t
                  for t in BAG_TOPICS]
        nodes.append(ExecuteProcess(cmd=["ros2", "bag", "record", "-o", bag] + topics, output="screen"))

    nodes.insert(0, LogInfo(msg=(
        f"\nturtlebowl real robot: params={os.path.basename(params_file)} cam=({cam['cam_x']}, {cam['cam_y']}, "
        f"{cam['cam_z']}) pitch_up={cam['cam_pitch_up_deg']} deg  safety={'on, speed_scale=%g' % scale if safety else 'OFF'}"
        f"  ns='{ns}'{'  recording ' + bag if record else ''}\n"
        "  1. On the Pi: tools/pi_bringup.sh (bringup + camera).   2. Here: ros2 run turtlebowl preflight\n"
        "  3. Place the ball, then watch /bowl/debug/compressed (rqt_image_view) and /bowl/state.\n"
        "  Next ball:  ros2 topic pub --once /bowl/next std_msgs/msg/Empty\n"
        "  STOP:       ros2 topic pub --once /bowl/estop std_msgs/msg/Empty    (resume: /bowl/resume)\n"
        "  Hand on the robot's power switch for the first runs.")))
    return nodes


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("turtlebowl"), "config", "robot_bat.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=cfg),
        DeclareLaunchArgument("speed_scale", default_value="1.0", description="<1 slows every command (dry-runs)"),
        DeclareLaunchArgument("record", default_value="false", description="ros2 bag record into bags/<timestamp>"),
        DeclareLaunchArgument("use_safety", default_value="true"),
        DeclareLaunchArgument("namespace", default_value="", description="robot namespace, e.g. tb3_1"),
        OpaqueFunction(function=setup),
    ])
