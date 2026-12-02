"""Full pipeline in sim: the MuJoCo robot (stands in for the Pi's bringup + usb_cam) and
the unchanged workstation nodes, talking over ROS topics with Wi-Fi-like delays.
  ros2 launch turtlebowl sim_bowl.launch.py mount:=side_u seed:=3 video:=/tmp/run.mp4
  ros2 launch turtlebowl sim_bowl.launch.py mount:=bat ball:=hockey65 pins:=print95 seed:=3    (the bat)
Ends (and shuts everything down) when the referee has scored the frame."""
import json
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = dict(mount="side_u", ball="billiard", pins="toy15", seed="0", crr="-1", results="", video="",
            latency_scale="1.0", camera_info_mode="true", pitch_err="0.0", z_err="0.0",
            release_gap="0.025", max_rtf="0.0", ball_timeout="180.0", pin_spacing="-1")


def setup(context):
    from turtlebowl.sim import presets
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    ws = presets.world(a["mount"], a["ball"], a["pins"], int(a["seed"]), float(a["crr"]), float(a["pin_spacing"]))
    perc, bowl = presets.node_params(ws, errors={"cam_pitch_up_deg": float(a["pitch_err"]), "cam_z": float(a["z_err"])})
    if ws.mount.tool == "bat":
        bowl["mode"] = "bat"                 # bowler_node then runs batgame.BatGame
    else:
        bowl["release_gap"] = float(a["release_gap"])
    sim = Node(package="turtlebowl", executable="sim_node", name="turtlebowl_sim", output="screen",
               parameters=[dict(mount=a["mount"], ball=a["ball"], pins=a["pins"], seed=int(a["seed"]),
                                crr=float(a["crr"]), results=a["results"], video=a["video"],
                                latency_scale=float(a["latency_scale"]), camera_info_mode=a["camera_info_mode"],
                                max_rtf=float(a["max_rtf"]), ball_timeout=float(a["ball_timeout"]),
                                pin_spacing=float(a["pin_spacing"]))])
    return [
        sim,
        Node(package="turtlebowl", executable="perception_node", name="bowl_perception", output="screen",
             parameters=[dict(perc, use_sim_time=True, compressed=True,
                              image_topic="/image_raw/compressed", camera_info_topic="/camera_info")]),
        Node(package="turtlebowl", executable="bowler_node", name="bowler", output="screen",
             parameters=[dict(bowl, use_sim_time=True)]),
        RegisterEventHandler(OnProcessExit(target_action=sim, on_exit=[Shutdown(reason="frame over")])),
    ]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()] +
                             [OpaqueFunction(function=setup)])
