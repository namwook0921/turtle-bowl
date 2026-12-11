"""Save one camera frame (and its camera_info) from ROS:
  python3 tools/save_frame.py [/kiwi/image_raw] [out.png]
Writes out.png and out.json (intrinsics + distortion, for tools/check_pins.py).
"""
import sys, json, rclpy, cv2
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from tb3_bowling.ros_utils import image_to_rgb

topic = sys.argv[1] if len(sys.argv) > 1 else "/kiwi/image_raw"
out = sys.argv[2] if len(sys.argv) > 2 else "frame.png"
info_topic = topic.rsplit("/", 1)[0] + "/camera_info"
rclpy.init()
n = rclpy.create_node("save_frame")
got = {}
def on_img(m):
    if "img" not in got:
        got["img"] = image_to_rgb(m)
        print("got image", m.width, "x", m.height, m.encoding)
def on_info(m):
    if "info" not in got:
        got["info"] = dict(fx=m.k[0], fy=m.k[4], cx=m.k[2], cy=m.k[5], dist=list(m.d),
                           width=m.width, height=m.height)
qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
n.create_subscription(Image, topic, on_img, qos)
n.create_subscription(CameraInfo, info_topic, on_info, qos)
t0 = n.get_clock().now().nanoseconds
while "img" not in got or ("info" not in got and n.get_clock().now().nanoseconds - t0 < 3e9):
    rclpy.spin_once(n, timeout_sec=0.5)
cv2.imwrite(out, cv2.cvtColor(got["img"], cv2.COLOR_RGB2BGR))
print("wrote", out)
if "info" in got:
    js = out.rsplit(".", 1)[0] + ".json"
    json.dump(got["info"], open(js, "w"), indent=1)
    print("wrote", js, "from", info_topic)
else:
    print("no camera_info on", info_topic, "(check_pins.py will use real.yaml's fx/fy/cx/cy)")
rclpy.shutdown()
