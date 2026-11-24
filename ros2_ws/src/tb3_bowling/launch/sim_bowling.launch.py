"""Full stack in MuJoCo:  ros2 launch tb3_bowling sim_bowling.launch.py mode:=ram|bat
Optional: robot_x/robot_y/robot_yaw (start pose, world), ball_y, seed, real_time_factor.
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(ctx):
    cfg = os.path.join(get_package_share_directory("tb3_bowling"), "config", "sim.yaml")
    a = lambda k: LaunchConfiguration(k).perform(ctx)
    mode = a("mode")
    sim_params = {
        "use_sim_time": False,
        "attachment": "bat" if mode == "bat" else "none",
        "camera_mode": "cover",
        "robot_start": [float(a("robot_x")), float(a("robot_y")), float(a("robot_yaw"))],
        "ball_xy": [0.0, float(a("ball_y"))],
        "lane_distance": float(a("lane")),
        "seed": int(a("seed")),
        "real_time_factor": float(a("real_time_factor")),
    }
    return [
        Node(package="tb3_bowling", executable="mujoco_bridge", name="mujoco_bridge",
             parameters=[sim_params], output="screen"),
        Node(package="tb3_bowling", executable="perception", name="bowling_perception",
             parameters=[cfg, {"use_sim_time": True}], output="screen"),
        Node(package="tb3_bowling", executable="bowler", name="bowler",
             parameters=[cfg, {"use_sim_time": True, "mode": mode, "autostart": True}], output="screen"),
    ]


def generate_launch_description():
    args = [("mode", "ram"), ("robot_x", "-0.6"), ("robot_y", "0.2"), ("robot_yaw", "1.0"),
            ("ball_y", "0.0"), ("lane", "1.0"), ("seed", "0"), ("real_time_factor", "1.0")]
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args] +
                             [OpaqueFunction(function=_nodes)])
