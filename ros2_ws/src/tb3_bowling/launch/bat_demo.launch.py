"""Ball-only bat demo on the real robot (no pins, no pin perception). Robot bringup + camera running:
  ros2 launch tb3_bowling bat_demo.launch.py                    # use_odom:=false if /odom is unreliable
  ros2 topic pub -w 1 --once /bowling/start std_msgs/msg/Empty  # go (again to repeat)
Args: image_topic, camera_info_topic (default /kiwi/...), compressed, use_odom, aim_deg (+ = left),
      launch_trim_deg (calibrate), hit_r, w_swing, look, cmd_vel_stamped, ball_radius.
Ball defaults: the blue-taped tennis ball (r 0.033) with the HSV tuned on kiwi.
Pin detection is switched off (pin_v_min 256).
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
            ("compressed", "false"), ("use_odom", "true"), ("aim_deg", "0.0"),
            ("launch_trim_deg", "28.0"), ("hit_r", "0.26"), ("w_swing", "2.84"), ("look", "true"),
            ("cmd_vel_stamped", "false"), ("ball_radius", "0.033")]
    f = lambda k: ParameterValue(L(k), value_type=float)
    b = lambda k: ParameterValue(L(k), value_type=bool)
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args] + [
        Node(package="tb3_bowling", executable="perception", name="bowling_perception",
             parameters=[cfg, {"method": "color", "pin_v_min": 256, "compressed": b("compressed"),
                               "ball_radius": f("ball_radius"),
                               "ball_hsv_lo": [95, 60, 50], "ball_hsv_hi": [130, 255, 255],
                               "ball_min_circularity": 0.3, "max_range": 1.5}],
             output="screen",
             remappings=[("camera/image_raw", L("image_topic")),
                         ("camera/image_raw/compressed", [L("image_topic"), "/compressed"]),
                         ("camera/camera_info", L("camera_info_topic"))]),
        Node(package="tb3_bowling", executable="bat_demo", name="bat_demo", output="screen",
             parameters=[{"use_odom": b("use_odom"), "aim_deg": f("aim_deg"),
                          "launch_trim_deg": f("launch_trim_deg"), "hit_r": f("hit_r"),
                          "w_swing": f("w_swing"), "look": b("look"),
                          "ball_radius": f("ball_radius"),
                          "cmd_vel_stamped": b("cmd_vel_stamped")}]),
    ])
