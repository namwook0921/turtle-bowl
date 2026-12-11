"""Bat bowling on the real robot: perception + bat bowler + safety filter (+ RViz).

Robot (ssh): ros2 launch turtlebot3_bringup robot.launch.py ; ros2 launch usb_cam usb_cam.launch.py
Here:        ros2 launch turtlebowl bat.launch.py            (apple, its Lab 6 calibration, robot.yaml's mount)
             ros2 launch turtlebowl bat.launch.py speed_scale:=0.4 cam_z:=0.056    (slow; override the mount)

The bowler publishes to /bowl/cmd_vel_raw; safety_node turns that into /cmd_vel:
  speed_scale:=0.4     slow everything down (dry runs). 1.0 = full speed, needed for a real swing
  STOP:   ros2 topic pub --once /bowl/estop std_msgs/msg/Empty      resume: /bowl/resume
  Next ball:  ros2 topic pub --once /bowl/next std_msgs/msg/Empty
Also stops by itself: no bowler command for 0.5 s, no odometry for 0.5 s, LiDAR return < 15 cm
ahead while driving forward, and on Ctrl+C.

capped:=true uses the pins with their red cap (64.6 mm, knob); default is the body only (56.4 mm).
Camera topics are /<robot>/image_raw and /<robot>/camera_info (Lab 4); /odom, /scan, /cmd_vel
are not namespaced on the lab robots.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

CAPPED = dict(pin_height=0.0646, knob_height=0.0082)       # cad/pins at 68 % with the red cap in
PLAIN = dict(pin_height=0.0564, knob_height=0.0)           # body only


def setup(context):
    L = lambda k: LaunchConfiguration(k).perform(context)
    share = get_package_share_directory("turtlebowl")
    ns = "/" + L("robot").strip("/") if L("robot").strip("/") else ""
    compressed = L("compressed").lower() == "true"
    capped = L("capped").lower() == "true"
    pins = CAPPED if capped else PLAIN
    perc = {"compressed": compressed,
            "image_topic": f"{ns}/image_raw" + ("/compressed" if compressed else ""),
            "camera_info_topic": f"{ns}/camera_info",
            "debug_hz": 5.0, **pins}
    if L("calibration_file").strip():
        perc["calibration_file"] = L("calibration_file")
    for k in ("cam_x", "cam_z", "cam_pitch_up_deg"):
        if L(k).strip():
            perc[k] = float(L(k))
    bowl = {"pin_height": pins["pin_height"], "start_mode": L("start")}
    if L("min_pins").strip():
        bowl["min_pins"] = int(L("min_pins"))
    if L("spare").lower() == "true":
        bowl["spare_only"] = True
    if L("pin_sightings").strip():
        bowl["pin_sightings"] = int(L("pin_sightings"))
    scale = float(L("speed_scale"))
    nodes = [
        LogInfo(msg=f"\nbat bowling{' SPARE ONLY' if L('spare').lower() == 'true' else ''} ({L('start')} start): camera {perc['image_topic']}, pins {'capped' if capped else 'plain'} "
                    f"({pins['pin_height']*1000:.1f} mm), speed_scale {scale}\n"
                    "  STOP: ros2 topic pub --once /bowl/estop std_msgs/msg/Empty   (resume: /bowl/resume)\n"
                    "  next ball: ros2 topic pub --once /bowl/next std_msgs/msg/Empty\n"),
        Node(package="turtlebowl", executable="perception_node", name="bowl_perception", output="screen",
             parameters=[L("params_file"), perc]),
        Node(package="turtlebowl", executable="bowler_node", name="bowler", output="screen",
             parameters=[L("bat_params_file"), bowl],
             remappings=[("/cmd_vel", "/bowl/cmd_vel_raw")]),
        Node(package="turtlebowl", executable="safety_node", name="safety", output="screen",
             parameters=[{"speed_scale": scale, "max_wheel": float(L("max_wheel"))}]),
    ]
    if L("rviz").lower() == "true":
        nodes.append(Node(package="rviz2", executable="rviz2", name="bowl_rviz", output="log",
                          arguments=["-d", os.path.join(share, "config", "view.rviz")]))
    return nodes


def generate_launch_description():
    share = get_package_share_directory("turtlebowl")
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=os.path.join(share, "config", "robot.yaml"),
                              description="perception parameters"),
        DeclareLaunchArgument("bat_params_file", default_value=os.path.join(share, "config", "bat.yaml"),
                              description="bowler (bat) parameters"),
        DeclareLaunchArgument("robot", default_value="apple", description="robot name for namespaced camera topics"),
        DeclareLaunchArgument("compressed", default_value="false"),
        DeclareLaunchArgument("calibration_file", default_value="", description="empty = robot.yaml's"),
        DeclareLaunchArgument("cam_x", default_value=""),
        DeclareLaunchArgument("cam_z", default_value=""),
        DeclareLaunchArgument("cam_pitch_up_deg", default_value=""),
        DeclareLaunchArgument("capped", default_value="false", description="true: pins with the red cap"),
        DeclareLaunchArgument("min_pins", default_value="", description="steady pins needed to fix the map; empty = bat.yaml (2)"),
        DeclareLaunchArgument("spare", default_value="false",
                              description="true: every ball is a spare: 1+ pins, aimed through the most pins (simple mode)"),
        DeclareLaunchArgument("pin_sightings", default_value="", description="still sightings that make a pin steady; empty = 3"),
        DeclareLaunchArgument("start", default_value="search",
                              description="search: turn/seek to find ball and pins | view: placed with ball and rack in view, "
                                          "look without moving | explore: also drive around the ball to find far pins"),
        DeclareLaunchArgument("speed_scale", default_value="1.0", description="<1 slows every command"),
        DeclareLaunchArgument("max_wheel", default_value="0.208",
                              description="fastest wheel speed the motors accept (m/s); tools/spin_probe.py measures it"),
        DeclareLaunchArgument("rviz", default_value="true"),
        OpaqueFunction(function=setup),
    ])
