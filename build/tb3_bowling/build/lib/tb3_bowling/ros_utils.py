"""Small ROS helpers shared by the nodes (no cv_bridge needed)."""
import math
import numpy as np
import cv2
from sensor_msgs.msg import Image


def image_to_rgb(msg: Image) -> np.ndarray:
    """sensor_msgs/Image -> HxWx3 uint8 RGB. Handles rgb8, bgr8, rgba8, bgra8, mono8, yuv422_yuy2."""
    enc = msg.encoding.lower()
    buf = np.frombuffer(msg.data, np.uint8)
    h, w = msg.height, msg.width
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, msg.step)[:, : w * 3].reshape(h, w, 3)
        return img if enc == "rgb8" else img[..., ::-1].copy()
    if enc in ("rgba8", "bgra8"):
        img = buf.reshape(h, msg.step)[:, : w * 4].reshape(h, w, 4)[..., :3]
        return img if enc == "rgba8" else img[..., ::-1].copy()
    if enc == "mono8":
        g = buf.reshape(h, msg.step)[:, :w]
        return np.repeat(g[..., None], 3, axis=2)
    if enc in ("yuv422_yuy2", "yuyv"):
        yuyv = buf.reshape(h, msg.step)[:, : w * 2].reshape(h, w, 2)
        return cv2.cvtColor(yuyv, cv2.COLOR_YUV2RGB_YUYV)
    if enc in ("uyvy", "yuv422"):
        uyvy = buf.reshape(h, msg.step)[:, : w * 2].reshape(h, w, 2)
        return cv2.cvtColor(uyvy, cv2.COLOR_YUV2RGB_UYVY)
    raise ValueError(f"unsupported image encoding {msg.encoding}")


def depth_to_metres(msg: Image) -> np.ndarray:
    """Depth image -> float32 metres, 0 = no return. 32FC1 (m) or 16UC1 (mm, RealSense/OAK default)."""
    enc = msg.encoding.upper()
    h, w = msg.height, msg.width
    if enc == "32FC1":
        z = np.frombuffer(msg.data, np.float32 if not msg.is_bigendian else ">f4").reshape(h, msg.step // 4)[:, :w]
        z = np.nan_to_num(z.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return z
    if enc in ("16UC1", "MONO16"):
        z = np.frombuffer(msg.data, np.uint16 if not msg.is_bigendian else ">u2").reshape(h, msg.step // 2)[:, :w]
        return z.astype(np.float32) * 0.001
    raise ValueError(f"unsupported depth encoding {msg.encoding}")


def compressed_to_rgb(msg) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def rgb_to_image(rgb: np.ndarray, stamp, frame_id: str, encoding="rgb8") -> Image:
    m = Image()
    m.header.stamp = stamp
    m.header.frame_id = frame_id
    m.height, m.width = rgb.shape[:2]
    m.encoding = encoding
    m.is_bigendian = 0
    m.step = m.width * 3
    m.data = np.ascontiguousarray(rgb).tobytes()
    return m


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def quat_from_yaw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def stamp_to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9
