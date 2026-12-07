"""Live view of what the robot sees: perception + RViz. Does NOT start the bowler, so nothing
publishes /cmd_vel and the robot never moves.

Robot (ssh): ros2 launch turtlebot3_bringup robot.launch.py ; ros2 launch usb_cam usb_cam.launch.py
Here:        ros2 launch turtlebowl view.launch.py robot:=apple cam_x:=0.05 cam_z:=0.045 \
                 calibration_file:=$HOME/.../lab_ref/calibration/calibration.json

robot:=NAME uses /NAME/image_raw and /NAME/camera_info (Lab 4's namespaced cameras); leave it
empty for /image_raw. compressed:=true subscribes to .../image_raw/compressed instead (needs
the compressed transport on the robot). Everything else comes from params_file (robot.yaml).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def perception(context):
    L = lambda k: LaunchConfiguration(k).perform(context)
    ns = "/" + L("robot").strip("/") if L("robot").strip("/") else ""
    compressed = L("compressed").lower() == "true"
    over = {"compressed": compressed,
            "image_topic": f"{ns}/image_raw" + ("/compressed" if compressed else ""),
            "camera_info_topic": f"{ns}/camera_info",
            "debug_hz": float(L("debug_hz"))}
    if L("calibration_file").strip():
        over["calibration_file"] = L("calibration_file")
    if L("capped").strip():                                  # pins with (true) or without (false) the red cap
        over.update(dict(pin_height=0.0646, knob_height=0.0082) if L("capped").lower() == "true"
                    else dict(pin_height=0.0564, knob_height=0.0))
    for k in ("cam_x", "cam_z", "cam_pitch_up_deg"):        # ruler numbers without editing robot.yaml
        if L(k).strip():
            over[k] = float(L(k))
    return [Node(package="turtlebowl", executable="perception_node", name="bowl_perception", output="screen",
                 parameters=[L("params_file"), over])]


def generate_launch_description():
    share = get_package_share_directory("turtlebowl")
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=os.path.join(share, "config", "robot.yaml")),
        DeclareLaunchArgument("robot", default_value="apple", description="robot name for namespaced camera topics"),
        DeclareLaunchArgument("compressed", default_value="false"),
        DeclareLaunchArgument("calibration_file", default_value="",
                              description="Lab 6 calibration.json; empty = robot.yaml's"),
        DeclareLaunchArgument("debug_hz", default_value="10.0"),
        DeclareLaunchArgument("cam_x", default_value="", description="lens forward of the wheel axle (m); empty = robot.yaml"),
        DeclareLaunchArgument("cam_z", default_value="", description="lens height above the floor (m); empty = robot.yaml"),
        DeclareLaunchArgument("cam_pitch_up_deg", default_value="", description="camera tilt up (deg); empty = robot.yaml"),
        DeclareLaunchArgument("capped", default_value="", description="true: pins with the red cap, false: body only; empty = robot.yaml"),
        DeclareLaunchArgument("rviz", default_value="true"),
        OpaqueFunction(function=perception),
        Node(package="rviz2", executable="rviz2", name="bowl_rviz", output="log",
             arguments=["-d", os.path.join(share, "config", "view.rviz")],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
