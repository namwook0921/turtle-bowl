"""Perception only (ball + pins), for checking pin recognition on the real robot. Robot
bringup (camera) already running; nothing moves:
  ros2 launch tb3_bowling perception.launch.py
  ros2 run rqt_image_view rqt_image_view /bowling/debug_image   # pins tinted magenta, HEAD in green
  ros2 topic echo /bowling/head_pin
Args: image_topic, camera_info_topic (default /kiwi/...), compressed, params_file (default
config/real.yaml). To try other pin settings, edit a copy of real.yaml and pass
params_file:=/path/to/copy.yaml (no rebuild needed).
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("tb3_bowling"), "config", "real.yaml")
    L = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument("image_topic", default_value="/kiwi/image_raw"),
        DeclareLaunchArgument("camera_info_topic", default_value="/kiwi/camera_info"),
        DeclareLaunchArgument("compressed", default_value="false"),
        DeclareLaunchArgument("params_file", default_value=cfg),
        Node(package="tb3_bowling", executable="perception", name="bowling_perception", output="screen",
             parameters=[L("params_file"), {"method": "color",
                                            "compressed": ParameterValue(L("compressed"), value_type=bool)}],
             remappings=[("camera/image_raw", L("image_topic")),
                         ("camera/image_raw/compressed", [L("image_topic"), "/compressed"]),
                         ("camera/camera_info", L("camera_info_topic"))]),
    ])
