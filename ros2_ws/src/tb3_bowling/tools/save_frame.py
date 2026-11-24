"""Save one camera frame from ROS to frame.png:  python3 tools/save_frame.py [/camera/image_raw]"""
import sys, rclpy, cv2
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from tb3_bowling.ros_utils import image_to_rgb

rclpy.init()
n = rclpy.create_node("save_frame")
done = []
def cb(m):
    cv2.imwrite("frame.png", cv2.cvtColor(image_to_rgb(m), cv2.COLOR_RGB2BGR)); done.append(1)
    print("wrote frame.png", m.width, "x", m.height, m.encoding)
n.create_subscription(Image, sys.argv[1] if len(sys.argv) > 1 else "/camera/image_raw", cb,
                      QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
while not done:
    rclpy.spin_once(n, timeout_sec=1.0)
rclpy.shutdown()
