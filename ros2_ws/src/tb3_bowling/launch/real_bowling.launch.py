"""Real robot. First, on the TurtleBot:  ros2 launch turtlebot3_bringup robot.launch.py
and start your camera driver (e.g. ros2 run camera_ros camera_node, or v4l2_camera).
Then (robot or laptop on the same ROS_DOMAIN_ID):
  ros2 launch tb3_bowling real_bowling.launch.py mode:=ram
  ros2 topic pub --once /bowling/start std_msgs/msg/Empty      # go
Remap camera topics with image_topic:=... if your driver uses other names.
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("tb3_bowling"), "config", "real.yaml")
    mode = LaunchConfiguration("mode")
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="ram"),
        DeclareLaunchArgument("image_topic", default_value="/camera/image_raw"),
        DeclareLaunchArgument("camera_info_topic", default_value="/camera/camera_info"),
        Node(package="tb3_bowling", executable="perception", name="bowling_perception",
             parameters=[cfg], output="screen",
             remappings=[("camera/image_raw", LaunchConfiguration("image_topic")),
                         ("camera/image_raw/compressed", [LaunchConfiguration("image_topic"), "/compressed"]),
                         ("camera/camera_info", LaunchConfiguration("camera_info_topic"))]),
        Node(package="tb3_bowling", executable="bowler", name="bowler",
             parameters=[cfg, {"mode": mode, "autostart": False}], output="screen"),
    ])
