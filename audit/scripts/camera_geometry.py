"""Camera geometry for the real mount vs the sim's assumption.

  1. floor blind zone and where the 2" ball leaves the image, vs camera height
     (real: pitch +8.12 deg UP, Lab 6 K/D; sim: 15 deg DOWN, 9.5 cm, fovy 48.8, no distortion)
  2. ground-plane ranging (the only option without a depth camera): range error
     of a ball on the floor from pitch / height / intrinsics / distortion errors
  3. renders: the sim's robot camera vs the measured mount, in the repo scene and
     in a proposal-scale lane, next to a real Lab 6 frame
Writes audit/data/camera_geometry.json and audit/figs/fig_camera_*.png
"""
import json, math, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auditlib import *  # noqa
from auditlib import _patch  # noqa
from scene import _visuals  # noqa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(ROOT, "audit", "figs")
DATA = os.path.join(ROOT, "audit", "data")
cal = json.load(open(os.path.join(ROOT, "lab_ref", "calibration", "calibration.json")))
K_LAB6, D_LAB6 = np.array(cal["K"]), np.array(cal["dist"]).ravel()
K_DEF, D_DEF = np.array([[700, 0, 320], [0, 700, 240], [0, 0, 1.0]]), np.zeros(5)
refit = json.load(open(os.path.join(DATA, "calib_check.json")))["constrained"]
K_REFIT, D_REFIT = np.array(refit["K"]), np.array(refit["dist"])
W, H = 640, 480
PITCH_UP = 8.12
CAM_X = 0.115          # Lab 4 value, NOT measured
BALL_R = INCH          # 2" ball
R_OPT = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def R_mount(pitch_up_deg, roll_deg=0.0):
    a = math.radians(pitch_up_deg)
    Ry = np.array([[math.cos(-a), 0, math.sin(-a)], [0, 1, 0], [-math.sin(-a), 0, math.cos(-a)]])
    r = math.radians(roll_deg)
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])  # about optical axis
    return Ry @ R_OPT @ Rz


def project(pts_b, h, pitch_up, K, D, cam_x=CAM_X):
    R = R_mount(pitch_up)
    c = np.array([cam_x, 0, h])
    po = (np.atleast_2d(pts_b) - c) @ R           # base -> optical  (R^T p)
    front = po[:, 2] > 1e-6
    uv = np.full((len(po), 2), np.nan)
    if front.any():
        im, _ = cv2.projectPoints(po[front].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
        uv[front] = im.reshape(-1, 2)
    return uv


def pixel_to_plane(u, v, z_plane, h, pitch_up, K, D, cam_x=CAM_X):
    n = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, D).ravel()
    d = R_mount(pitch_up) @ np.array([n[0], n[1], 1.0])
    if d[2] >= -1e-9:
        return None
    t = (z_plane - h) / d[2]
    return np.array([cam_x, 0, h]) + t * d


def sphere_pts(x, y, r, n=400):
    g = np.random.default_rng(0).normal(size=(n, 3)); g /= np.linalg.norm(g, axis=1, keepdims=True)
    return g * r + np.array([x, y, r])


def ball_visibility(h, pitch_up, K, D, cam_x=CAM_X):
    """distance (lens -> ball centre, horizontal) at which the ball is (a) fully in the image,
    (b) completely gone below the bottom edge."""
    full, gone = None, None
    for dist in np.arange(1.5, 0.0, -0.002):
        uv = project(sphere_pts(cam_x + dist, 0.0, BALL_R), h, pitch_up, K, D, cam_x)
        if np.isnan(uv).any():
            inside = np.zeros(len(uv), bool)
        else:
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        if full is None and not inside.all():
            full = dist + 0.002
        if not inside.any():
            gone = dist
            break
    return full, gone


def nearest_floor(h, pitch_up, K, D, cam_x=CAM_X):
    p = pixel_to_plane(W / 2, H - 1, 0.0, h, pitch_up, K, D, cam_x)
    return None if p is None else p[0] - cam_x


def part1():
    hs = np.round(np.arange(0.06, 0.255, 0.01), 3)
    out = dict(h=hs.tolist())
    for name, (pu, K, D) in {"real_lab6K": (PITCH_UP, K_LAB6, D_LAB6), "real_defaultK": (PITCH_UP, K_DEF, D_DEF),
                             "real_refitK": (PITCH_UP, K_REFIT, D_REFIT),
                             "real_pitch_6": (6.12, K_LAB6, D_LAB6), "real_pitch_10": (10.12, K_LAB6, D_LAB6)}.items():
        fl, full, gone = [], [], []
        for h in hs:
            fl.append(nearest_floor(h, pu, K, D))
            a, b = ball_visibility(h, pu, K, D)
            full.append(a); gone.append(b)
        out[name] = dict(floor=fl, full=full, gone=gone)
    # the sim's own camera (15 deg down, 9.5 cm, fovy 48.8 -> fy = 240/tan(24.4))
    fy = 240 / math.tan(math.radians(48.8 / 2))
    Ks = np.array([[fy, 0, 319.5], [0, fy, 239.5], [0, 0, 1]])
    a, b = ball_visibility(0.095, -15.0, Ks, np.zeros(5), cam_x=0.0515)
    out["sim"] = dict(h=0.095, floor=nearest_floor(0.095, -15.0, Ks, np.zeros(5), 0.0515), full=a, gone=b,
                      ball10cm_full=None)
    # planner CHECK pose: ball centre 0.40 m ahead of base origin -> lens distance
    out["check_pose_lens_dist"] = 0.40 - CAM_X
    return out


def part2(h=0.15):
    """range error of a ball on the floor straight ahead (and 15 deg to the side) at true lens
    distance D, when the detector assumes something wrong."""
    Ds = np.round(np.arange(0.25, 1.61, 0.05), 3)
    truth = (PITCH_UP, K_LAB6, D_LAB6, h)
    cases = {
        "pitch +1 deg": (PITCH_UP + 1, K_LAB6, D_LAB6, h),
        "height +1 cm": (PITCH_UP, K_LAB6, D_LAB6, h + 0.01),
        "default camera_info K (fx=700, cy=240), no distortion": (PITCH_UP, K_DEF, D_DEF, h),
        "Lab 6 K but distortion ignored": (PITCH_UP, K_LAB6, np.zeros(5), h),
        "equally good re-fit of the same Lab 6 images": (PITCH_UP, K_REFIT, D_REFIT, h),
        "pitch sign flipped (8.12 used as 'down', perception.py convention)": (-PITCH_UP, K_LAB6, D_LAB6, h),
    }
    out = dict(D=Ds.tolist(), h=h)
    for side_deg in (0, 15):
        for name, (pu, K, D, hh) in cases.items():
            errs, lat = [], []
            for dist in Ds:
                s = math.radians(side_deg)
                p = np.array([CAM_X + dist * math.cos(s), dist * math.sin(s), BALL_R])
                uv = project(p, h, PITCH_UP, K_LAB6, D_LAB6)[0]
                if np.isnan(uv).any() or not (0 <= uv[0] < W and 0 <= uv[1] < H):
                    errs.append(None); lat.append(None); continue
                q = pixel_to_plane(uv[0], uv[1], BALL_R, hh, pu, K, D)
                if q is None:
                    errs.append(float("inf")); lat.append(None); continue
                errs.append(float(np.hypot(*(q[:2] - p[:2]))))
                lat.append(float(q[1] - p[1]))
            out[f"{side_deg}|{name}"] = dict(err=errs, lat=lat)
    return out


# ------------------------------------------------------------- renders
def _cam_quat(pitch_up_deg):
    a = math.radians(pitch_up_deg)
    f = np.array([math.cos(a), 0, math.sin(a)]); u = np.array([-math.sin(a), 0, math.cos(a)]); r = np.array([0, -1.0, 0])
    M = np.stack([r, u, -f], axis=1)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, M.ravel()); return q


def render_view(scene: str, cam: str, ball_ahead: float, h=0.12, seed=3):
    """scene: repo | proposal ; cam: sim | real"""
    if scene == "repo":
        sp = SceneParams(lane_distance=1.0, visual="realistic", visual_seed=seed)
        rp = RobotParams(camera_mode="cover")
        xml = build_xml(rp, sp, ball_xy=(0.0, 0.0), robot_xy=(-ball_ahead, 0.0))
    else:
        pp = Proposal(lane_distance=1.0)
        sp = SceneParams(ball_radius=BALL_R, ball_mass=0.06, pin_scale=pp.pin_scale, pin_mass=pp.pin_mass,
                         lane_distance=1.0, visual="realistic", visual_seed=seed)
        rp = RobotParams(camera_mode="exposed")
        xml = build_xml(rp, sp, ball_xy=(0.0, 0.0), robot_xy=(-ball_ahead, 0.0))
        xml = _patch(xml, replace(pp, rails=True, lane_distance=1.0))
        # the rails in _patch start at x=0.25 in world; shift the rails to start at the foul line (ball)
        xml = xml.replace('pos="1.050 0.1275', 'pos="0.550 0.1275').replace('pos="1.050 -0.1275', 'pos="0.550 -0.1275')
    m = mujoco.MjModel.from_xml_string(xml)
    if scene == "proposal":
        m.geom_rgba[m.geom("ball").id] = [0.9, 0.15, 0.1, 1]
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    cid = m.camera("robot_cam").id
    Hr, Wr, crop = H, W, None
    if cam == "real":
        # MuJoCo cameras have a centred principal point; render a larger frame and crop
        # so that the result has the Lab 6 principal point (cx=271, cy=203) and fy.
        fy, cx, cy = K_LAB6[1, 1], K_LAB6[0, 2], K_LAB6[1, 2]
        hy, hx = int(math.ceil(max(cy, H - cy))), int(math.ceil(max(cx, W - cx)))
        Hr, Wr = 2 * hy, 2 * hx
        crop = (int(round(hy - cy)), int(round(hx - cx)))
        m.cam_fovy[cid] = math.degrees(2 * math.atan(hy / fy))
        m.cam_pos[cid] = [CAM_X, 0.0, h - 0.033]
        m.cam_quat[cid] = _cam_quat(PITCH_UP)
        mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, Hr, Wr)
    r.update_scene(d, camera=cid)
    img = r.render().copy()
    r.close()
    if crop is not None:
        img = img[crop[0]:crop[0] + H, crop[1]:crop[1] + W]
    return img


def renders():
    lab6 = cv2.cvtColor(cv2.imread(os.path.join(ROOT, "lab_ref", "calibration", "undistorted", "img_0010.png"))[:, :640],
                        cv2.COLOR_BGR2RGB)
    panels = [
        (render_view("repo", "sim", 0.40), "SIM as built: repo camera 15° DOWN at 9.5 cm, fovy 48.8°;\n10 cm ball 0.40 m ahead (planner CHECK pose)"),
        (render_view("repo", "real", 0.40), "Same scene, measured mount: 8.12° UP, x=0.115 m (Lab 4),\nh=0.12 m (assumed), Lab 6 fy and principal point"),
        (lab6, "A real frame from the robot's camera (Lab 6 capture,\ndesk height; caption/dots drawn by the Lab 6 script)"),
        (render_view("proposal", "real", 0.80), "Proposal lane (2\" ball, ¼-scale pins, 25 cm rails), measured\nmount; ball 0.80 m ahead of base: ball + pins in view"),
        (render_view("proposal", "real", 0.50), "Ball 0.50 m ahead of base: already cut by the\nbottom edge (h=0.12 m)"),
        (render_view("proposal", "real", 0.40), "Ball 0.40 m ahead (planner CHECK / run-up start):\nonly a sliver; at 0.37 m it is gone"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), constrained_layout=True)
    for ax, (im, t) in zip(axes.flat, panels):
        ax.imshow(im); ax.set_title(t, fontsize=9.5); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("What the robot camera sees: the sim's assumed camera vs the measured mount", fontsize=12)
    fig.savefig(os.path.join(FIG, "fig_camera_views.png"), dpi=95)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    out = dict(part1=part1(), part2=part2())
    json.dump(out, open(os.path.join(DATA, "camera_geometry.json"), "w"), default=float, indent=1)
    p1 = out["part1"]
    for i, h in enumerate(p1["h"]):
        print(f"h={h:.2f}  floor visible from {p1['real_lab6K']['floor'][i]:.2f} m (default K {p1['real_defaultK']['floor'][i]:.2f})"
              f"  ball fully visible beyond {p1['real_lab6K']['full'][i]:.2f}, gone inside {p1['real_lab6K']['gone'][i]:.2f}")
    print("sim camera:", p1["sim"])
    p2 = out["part2"]
    for k, v in p2.items():
        if "|" in k:
            e = v["err"]
            print(k, "err at D=0.5/1.0/1.5 m:", [None if e[i] is None else round(100 * e[i], 1) for i in (5, 15, 25)], "cm")
    if "--render" in sys.argv:
        renders()
