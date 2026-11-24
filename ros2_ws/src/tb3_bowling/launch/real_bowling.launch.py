"""Real robot. First, on the TurtleBot:  ros2 launch turtlebot3_bringup robot.launch.py
and start your camera driver (e.g. ros2 run camera_ros camera_node, or v4l2_camera).
Then (robot or laptop on the same ROS_DOMAIN_ID):
  ros2 launch tb3_bowling real_bowling.launch.py mode:=ram
  ros2 topic pub --once /bowling/start std_msgs/msg/Empty      # go
Remap camera topics with image_topic:=... if your driver uses other names.

perception:=cloud uses a depth camera instead (e.g. RealSense D435:
  ros2 launch realsense2_camera rs_launch.py depth_module.depth_profile:=424x240x15
and depth_topic:=/camera/camera/depth/image_rect_raw for that driver's default names).
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("tb3_bowling"), "config", "real.yaml")
    mode = LaunchConfiguration("mode")
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="ram"),
        DeclareLaunchArgument("image_topic", default_value="/camera/image_raw"),
        DeclareLaunchArgument("camera_info_topic", default_value="/camera/camera_info"),
        DeclareLaunchArgument("perception", default_value="color", description="color | cloud"),
        DeclareLaunchArgument("depth_topic", default_value="/camera/depth/image_rect_raw"),
        DeclareLaunchArgument("depth_info_topic", default_value="/camera/depth/camera_info"),
        Node(package="tb3_bowling", executable="perception", name="bowling_perception",
             parameters=[cfg, {"method": LaunchConfiguration("perception")}], output="screen",
             remappings=[("camera/image_raw", LaunchConfiguration("image_topic")),
                         ("camera/image_raw/compressed", [LaunchConfiguration("image_topic"), "/compressed"]),
                         ("camera/camera_info", LaunchConfiguration("camera_info_topic")),
                         ("camera/depth/image_rect_raw", LaunchConfiguration("depth_topic")),
                         ("camera/depth/camera_info", LaunchConfiguration("depth_info_topic"))]),
        Node(package="tb3_bowling", executable="bowler", name="bowler",
             parameters=[cfg, {"mode": mode, "autostart": False,
                                          "head_method": PythonExpression(["'front' if '", LaunchConfiguration("perception"), "' == 'cloud' else 'spread'"])}], output="screen"),
    ])
