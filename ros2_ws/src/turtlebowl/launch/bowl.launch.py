"""Workstation side: perception + bowler (+ the static base_link -> camera TF, as in Lab 4).
Real robot: on the Pi run `ros2 launch turtlebot3_bringup robot.launch.py` and
`ros2 launch usb_cam usb_cam.launch.py`, then here: `ros2 launch turtlebowl bowl.launch.py`.
"""
import math
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("turtlebowl"), "config", "robot.yaml")
    params = LaunchConfiguration("params_file")
    sim = LaunchConfiguration("use_sim_time")
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=cfg),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        Node(package="turtlebowl", executable="perception_node", name="bowl_perception", output="screen",
             parameters=[params, {"use_sim_time": sim}]),
        Node(package="turtlebowl", executable="bowler_node", name="bowler", output="screen",
             parameters=[params, {"use_sim_time": sim}]),
        # for RViz only (perception uses its own cam_* parameters); keep in sync with robot.yaml
        Node(package="tf2_ros", executable="static_transform_publisher", name="camera_tf",
             arguments=["--x", "0.044", "--y", "0", "--z", "0.035", "--pitch", str(-math.radians(8.12)),
                        "--frame-id", "base_link", "--child-frame-id", "camera"],
             parameters=[{"use_sim_time": sim}]),
    ])
