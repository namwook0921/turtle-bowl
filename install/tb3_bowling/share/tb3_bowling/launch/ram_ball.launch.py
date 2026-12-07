"""Ball-only ram on the real robot (no pins needed). Robot bringup + camera already running:
  ros2 launch tb3_bowling ram_ball.launch.py
  ros2 topic pub --once /bowling/start std_msgs/msg/Empty      # go (again to repeat)
Args: image_topic, camera_info_topic (default /kiwi/...), ram_speed, overshoot, max_distance,
      compressed (true if only .../compressed is published), cmd_vel_stamped.
Pin detection is switched off (pin_v_min 256) so the room can't produce false pins.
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
    args = [("image_topic", "/kiwi/image_raw"), ("camera_info_topic", "/kiwi/camera_info"),
            ("compressed", "false"), ("ram_speed", "0.15"), ("overshoot", "0.20"),
            ("max_distance", "1.0"), ("cmd_vel_stamped", "false")]
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args] + [
        Node(package="tb3_bowling", executable="perception", name="bowling_perception",
             parameters=[cfg, {"method": "color", "pin_v_min": 256,
                               "compressed": ParameterValue(L("compressed"), value_type=bool)}],
             output="screen",
             remappings=[("camera/image_raw", L("image_topic")),
                         ("camera/image_raw/compressed", [L("image_topic"), "/compressed"]),
                         ("camera/camera_info", L("camera_info_topic"))]),
        Node(package="tb3_bowling", executable="ram_ball", name="ram_ball", output="screen",
             parameters=[{"ram_speed": ParameterValue(L("ram_speed"), value_type=float),
                          "overshoot": ParameterValue(L("overshoot"), value_type=float),
                          "max_distance": ParameterValue(L("max_distance"), value_type=float),
                          "cmd_vel_stamped": ParameterValue(L("cmd_vel_stamped"), value_type=bool)}]),
    ])
