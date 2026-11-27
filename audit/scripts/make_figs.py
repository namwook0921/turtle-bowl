"""Figures for audit/REPORT.md from audit/data/*.json (+ the repo's committed trials.csv)."""
import csv, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon
from auditlib import ROOT, roll_ode, INCH
import camera_geometry as cg

D = os.path.join(ROOT, "audit", "data")
F = os.path.join(ROOT, "audit", "figs")
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False})
load = lambda n: json.load(open(os.path.join(D, n)))


def lbl(ax, x, y, s, c=INK, **kw):
    ax.annotate(s, (x, y), fontsize=9, color=c, **kw)


# ---------------------------------------------------------------- 1. slope + rolling resistance
def fig_slope():
    pc = load("physics_checks.json")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    ax = axes[0]
    slopes = np.linspace(0, 0.3, 31)
    for crr, c in ((0.001, C1), (0.002, C3), (0.003, C2), (0.005, C4)):
        ys = []
        for s in slopes:
            ok, y, *_ = roll_ode(0.21, crr, 0.4, slope_lat_deg=s, x_target=0.94)
            ys.append(100 * y if ok else np.nan)
        ax.plot(slopes, ys, c=c, label=f"ODE, Crr {crr:g}" + ("  (never arrives at these slopes)" if np.all(np.isnan(ys)) else ""))
    for r in pc["cm"]:
        if r["crr"] == 0.002 and r["y_mujoco"] is not None:
            ax.plot(r["slope"], 100 * r["y_mujoco"], "o", ms=8, mfc="white", mec=C3, mew=2)
    ax.plot([], [], "o", ms=8, mfc="white", mec=C3, mew=2, label="MuJoCo full shot, Crr 0.002 (ball also creeps before the hit)")
    ax.axhspan(0, 12.5, color="#f2f2f2", zorder=0)
    ax.axhline(12.5, c=GRAY, lw=1, ls="--"); lbl(ax, 0.005, 13.2, "rail (half of a 25 cm lane)", c=INK2)
    ax.axhline(4.0, c=GRAY, lw=1, ls=":"); lbl(ax, 0.005, 4.6, "±4 cm: still touches the head pin", c=INK2)
    ax.set_xlim(0, 0.3); ax.set_ylim(0, 40)
    ax.set_xlabel("sideways floor slope (degrees)   [0.1° = 1.7 mm drop per metre]")
    ax.set_ylabel("sideways miss at the head pin (cm)")
    ax.set_title("A 0.1° sideways tilt moves a 0.21 m/s ball 14–20 cm over 1 m")
    ax.legend(loc="upper left", fontsize=8.5)
    ax = axes[1]
    crrs = np.linspace(0.0005, 0.012, 60)
    for v0, c, name in ((0.186, C2, "0.19 m/s (robot at 11.1 V, datasheet)"), (0.21, C1, "0.21 m/s (sim robot, fresh battery)"),
                        (0.30, C3, "0.30 m/s (needs a launcher)")):
        d = v0 ** 2 * 1.4 / (2 * 9.81 * crrs)
        ax.plot(crrs, d, c=c, label=name)
    ax.axhline(0.94, c=INK2, lw=1, ls="--"); lbl(ax, 0.0072, 1.03, "needed: 1 m from release to head pin", c=INK2)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.axvline(0.002, c=GRAY, lw=1, ls=":"); lbl(ax, 0.00205, 0.2, "repo's value\n(10 cm ball)", c=INK2)
    ax.axvline(0.0039, c=GRAY, lw=1, ls=":"); lbl(ax, 0.00395, 0.2, "same setting on\na 2\" ball", c=INK2)
    ax.set_yscale("log"); ax.set_ylim(0.15, 6); ax.set_xlim(0, 0.012)
    ax.set_yticks([0.2, 0.5, 1, 2, 5]); ax.set_yticklabels(["0.2", "0.5", "1", "2", "5"])
    ax.set_xlabel("rolling-resistance coefficient Crr of ball on floor (unmeasured)")
    ax.set_ylabel("distance rolled on a level floor (m, log)")
    ax.set_title("Whether the ball reaches the pins hinges on one unmeasured number")
    fig.savefig(os.path.join(F, "fig_slope_rolling.png"), dpi=110)


# ---------------------------------------------------------------- 2. lane / rack geometry
def rack(ax, scale, x0, ball_r, ball_x, col, label):
    p = 0.3048 * scale; rb = 0.0605 * scale
    for row in range(4):
        for j in range(row + 1):
            ax.add_patch(Circle((x0 + row * p * math.sqrt(3) / 2, (-row / 2 + j) * p), rb, fc="none", ec=col, lw=1.8))
    ax.add_patch(Circle((ball_x, 0), ball_r, fc=col, ec="none", alpha=0.85))


def fig_geometry():
    fig = plt.figure(figsize=(12, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0])
    ax.add_patch(Rectangle((-0.2, -0.125), 1.6, 0.25, fc="#f4f4f4", ec="none", zorder=0))
    for s in (1, -1):
        ax.plot([-0.2, 1.4], [0.125 * s] * 2, c=INK2, lw=2.5)
    lbl(ax, -0.18, 0.14, "proposal lane: 25 cm between foam rails", c=INK2)
    rack(ax, 0.5, 1.0, 0.05, 0.0, C2, "")
    rack(ax, 0.24, 1.0, INCH, 0.45, C1, "")
    lbl(ax, -0.05, -0.22, "repo sim: 10 cm ball, ½-scale pins, 15.2 cm spacing\n(rack 52 cm wide; 6 of 10 pins sit outside the lane)", c=C2)
    lbl(ax, 0.35, 0.06, "proposal: 2\" ball, 0.24-scale pins,\n7.3 cm spacing (rack just fits 25 cm)", c=C1)
    ax.set_aspect("equal"); ax.set_xlim(-0.2, 1.55); ax.set_ylim(-0.45, 0.45)
    ax.set_xlabel("m along lane"); ax.set_ylabel("m across lane")
    ax.set_title("Top view: the sim's rack is 52 cm wide; the proposal's lane is 25 cm")
    ax.grid(False)
    # side view
    ax = fig.add_subplot(gs[1])
    ax.add_patch(Rectangle((-0.102, 0.009), 0.14, 0.15, fc="#dddddd", ec="none"))
    ax.add_patch(Circle((0, 0.033), 0.033, fc="#555555", ec="none"))
    ax.add_patch(Rectangle((-0.072, 0.159), 0.11, 0.032, fc="#bbbbbb", ec="none"))
    ax.plot([-0.1, 1.5], [0.1755, 0.1755], c=C4, lw=1.5, ls="--")
    lbl(ax, 0.62, 0.182, "LiDAR scan plane ≈ 17.5 cm: sees neither 2\" ball nor ¼-scale pins", c=C4)
    h, cx = 0.12, 0.115
    ax.plot(cx, h, "s", c=INK, ms=7)
    fy, cy = cg.K_LAB6[1, 1], cg.K_LAB6[1, 2]
    lo = math.radians(8.12) - math.atan((480 - cy) / fy)
    hi = math.radians(8.12) + math.atan(cy / fy)
    d0 = h / math.tan(-lo)
    ax.add_patch(Polygon([(cx, h), (cx + d0, 0), (1.5, 0), (1.5, h + (1.5 - cx) * math.tan(hi))], fc=C1, alpha=0.08, ec="none"))
    ax.plot([cx, cx + d0], [h, 0], c=C1, lw=1.2); ax.plot([cx, 1.5], [h, h + (1.5 - cx) * math.tan(hi)], c=C1, lw=1.2)
    lbl(ax, 0.05, 0.28, "camera: tilted 8.12° UP (measured), h = 12 cm (assumed),\nLab 6 intrinsics → floor visible from 0.45 m ahead of lens", c=C1)
    ax.add_patch(Rectangle((cx, 0), d0, 0.004, fc=C2, ec="none")); lbl(ax, cx + 0.03, -0.02, "blind floor", c=C2)
    ax.add_patch(Circle((0.40, INCH), INCH, fc=C2, ec="none"))
    lbl(ax, 0.35, 0.065, "2\" ball at planner's CHECK pose", c=INK)
    for x in (1.30, 1.363, 1.426):
        ax.add_patch(Rectangle((x - 0.0145, 0), 0.029, 0.0914, fc="white", ec=INK2, lw=1.2))
    ax.add_patch(Rectangle((1.45, 0), 0.012, 0.19, fc="#cccccc", ec="none"))
    ax.add_patch(Rectangle((1.4615, 0.095), 0.004, 0.15 * 0.6, fc=INK, ec="none"))
    lbl(ax, 1.12, 0.11, "¼-scale pins (9 cm),\nbackstop + tag", c=INK)
    ax.plot([-0.1, 1.5], [0, 0], c=INK, lw=1)
    ax.set_aspect("equal"); ax.set_xlim(-0.12, 1.52); ax.set_ylim(-0.04, 0.34)
    ax.set_xlabel("m ahead of wheel axle"); ax.set_ylabel("height (m)")
    ax.set_title("Side view: what each sensor can see"); ax.grid(False)
    fig.savefig(os.path.join(F, "fig_lane_geometry.png"), dpi=105)


# ---------------------------------------------------------------- 3. blind zone
def fig_blind():
    g = load("camera_geometry.json")["part1"]
    h = np.array(g["h"]) * 100
    fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    ax.plot(h, g["real_lab6K"]["full"], c=C1)
    i = list(h).index(18.0); lbl(ax, 18.0, g["real_lab6K"]["full"][i], "ball fully in view beyond this", xytext=(6, -16), textcoords="offset points")
    ax.plot(h, g["real_lab6K"]["gone"], c=C2)
    lbl(ax, 18.0, g["real_lab6K"]["gone"][i], "ball completely out of view inside this", xytext=(6, -16), textcoords="offset points")
    ax.fill_between(h, g["real_pitch_6"]["full"], g["real_pitch_10"]["full"], color=C1, alpha=0.15, lw=0)
    lbl(ax, 21.2, 1.0, "band: tilt 6–10°", c=INK2)
    ax.plot(h, g["real_defaultK"]["full"], c=C1, ls="--", lw=1.5)
    lbl(ax, 8.3, 0.66, "dashed: 'fully in view' computed with the\nrobot's default camera_info K instead", c=INK2)
    ax.axhline(g["check_pose_lens_dist"], c=INK2, lw=1, ls=":")
    lbl(ax, 8.2, g["check_pose_lens_dist"] - 0.045, "planner's CHECK / run-up start (ball 0.40 m from axle)", c=INK2)
    s = g["sim"]
    ax.plot(9.5, s["full"], "D", ms=9, c=C3)
    lbl(ax, 9.9, s["full"] - 0.06, "sim camera (15° down, 9.5 cm): sees the ball to 0.12 m", c=INK)
    ax.set_xlabel("camera lens height above floor (cm) — unmeasured")
    ax.set_ylabel("distance ahead of the lens (m)")
    ax.set_title("2\" ball visibility with the measured 8.12° up-tilt (Lab 6 intrinsics)")
    ax.set_ylim(0, 1.4); ax.set_xlim(8, 25)
    fig.savefig(os.path.join(F, "fig_blind_zone.png"), dpi=110)


# ---------------------------------------------------------------- 4. ranging
def fig_ranging():
    g = load("camera_geometry.json")["part2"]
    Dd = np.array(g["D"])
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    cases = [("pitch +1 deg", C1, "pitch off by 1°"), ("height +1 cm", C3, "height off by 1 cm"),
             ("Lab 6 K but distortion ignored", GRAY, "distortion ignored"),
             ("default camera_info K (fx=700, cy=240), no distortion", C2, "default /camera_info K (700, 320, 240)"),
             ("equally good re-fit of the same Lab 6 images", C4, "Lab 6 K vs an equally good re-fit")]
    for k, c, name in cases:
        e = np.array([np.nan if v is None or v == float("inf") else 100 * v for v in g[f"0|{k}"]["err"]])
        ax.plot(Dd, e, c=c)
        if c in (C2, C4):
            j = np.where(np.isclose(Dd, 0.8))[0][0]
            lbl(ax, Dd[j], e[j], name, xytext=(-60 if c == C4 else 10, 12 if c == C4 else -16), textcoords="offset points")
        else:
            i = np.where(~np.isnan(e) & (e < 300))[0][-1]
            lbl(ax, Dd[i], e[i], " " + name, xytext=(3, 0), textcoords="offset points")
    ax.axhline(7.3, c=INK2, lw=1, ls=":"); lbl(ax, 1.62, 6.0, "one pin spacing (7.3 cm)", c=INK2)
    ax.set_yscale("log"); ax.set_ylim(0.5, 300); ax.set_xlim(0.45, 1.9)
    ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
    ax.set_xlabel("true distance from lens to ball (m)")
    ax.set_ylabel("range error (cm, log)")
    ax.set_title("Floor-plane ranging (no depth camera) at h = 15 cm, 8.12° up: error per assumption")
    fig.savefig(os.path.join(F, "fig_ranging_errors.png"), dpi=110)


# ---------------------------------------------------------------- 5. calibration coverage
def fig_calib():
    cc = load("calib_check.json")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)
    ax = axes[0]
    ax.add_patch(Rectangle((0, 0), 640, 480, fc="none", ec=INK2))
    ax.add_patch(Rectangle((0, cc["corner_v_max"]), 640, 480 - cc["corner_v_max"], fc=C2, alpha=0.15, ec="none"))
    lbl(ax, 10, 470, f"no checkerboard corners below v = {cc['corner_v_max']:.0f}", c=INK)
    for h, c in ((0.10, C3), (0.15, C1), (0.20, C4)):
        vs, ds = [], np.arange(0.3, 2.01, 0.05)
        for d in ds:
            uv = cg.project(np.array([cg.CAM_X + d, 0, INCH]), h, cg.PITCH_UP, cg.K_LAB6, cg.D_LAB6)[0]
            vs.append(uv[1])
        vs = np.array(vs); ok = vs < 480
        us = np.array([cg.project(np.array([cg.CAM_X + d, 0, INCH]), h, cg.PITCH_UP, cg.K_LAB6, cg.D_LAB6)[0][0] for d in ds])
        ax.plot(us[ok] + (h - 0.15) * 400, vs[ok], "o-", c=c, ms=4, lw=1,
                label=f"ball dead ahead, 0.3–2 m, camera h = {h*100:.0f} cm (offset sideways for clarity)")
    ax.set_xlim(0, 640); ax.set_ylim(480, 0); ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Where the ball appears vs where the calibration has data"); ax.set_xlabel("u (px)"); ax.set_ylabel("v (px)")
    ax.grid(False)
    ax = axes[1]
    lo, hi, lab = cc["boot_lo"], cc["boot_hi"], cc["boot_labels"]
    ax.add_patch(Rectangle((lo[2], lo[3]), hi[2] - lo[2], hi[3] - lo[3], fc=C1, alpha=0.12, ec=C1, lw=1))
    lbl(ax, lo[2] + 2, hi[3] - 2, "bootstrap 5–95% box, same images", c=INK2)
    pts = [((271.1, 203.2), C2, "Lab 6 calibration.json"), ((cc["K"][0][2], cc["K"][1][2]), C1, "my re-run, same images"),
           ((cc["constrained"]["K"][0][2], cc["constrained"]["K"][1][2]), C3, "re-run, no tangential/k3"),
           ((320, 240), INK, "robot's /camera_info default")]
    for (x, y), c, name in pts:
        ax.plot(x, y, "o", c=c, ms=9, label=name)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_xlim(255, 365); ax.set_ylim(265, 190); ax.set_aspect("equal")
    ax.set_xlabel("principal point cx (px)"); ax.set_ylabel("cy (px)")
    ax.set_title("All fit the corners to ~0.7 px; 37 px in cy ≈ 3.2° of pitch")
    fig.savefig(os.path.join(F, "fig_calibration.png"), dpi=110)


# ---------------------------------------------------------------- 6. contact
def fig_contact():
    cc = load("contact_checks.json")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    ax = axes[0]
    for cam, c, name in (("exposed", C2, "repo ram, exposed camera (10 cm ball)"), ("cover", C4, "repo ram, clear cover (10 cm ball)")):
        rs = sorted([r for r in cc["repo"] if r["cam"] == cam], key=lambda r: r["dy"])
        ax.plot([100 * r["dy"] for r in rs], [r["heading"] for r in rs], "o-", c=c, ms=6, label=name)
    rs = sorted([r for r in cc["proposal"] if r["kind"] == "dy"], key=lambda r: r["val"])
    ax.plot([100 * r["val"] for r in rs], [r["heading_deg"] for r in rs], "o-", c=C1, ms=6, label="flat bumper, 2\" ball (proposal)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlabel("ball offset from robot centreline (cm)"); ax.set_ylabel("ball launch heading (deg)")
    ax.set_title("Off-centre hits: only the flat bumper is benign")
    ax = axes[1]
    rs = sorted([r for r in cc["proposal"] if r["kind"] == "zlo"], key=lambda r: r["val"])
    z = [100 * r["val"] for r in rs]
    ax.plot(z, [r.get("v_roll") or 0 for r in rs], "o-", c=C1, ms=6)
    ax.axvline(2.54, c=INK2, lw=1, ls=":"); lbl(ax, 2.6, 0.06, "ball centre\n2.54 cm", c=INK2)
    lbl(ax, 3.4, 0.02, "ball wedged\nunder bumper", c=INK2)
    ax.set_ylim(0, 0.25); ax.set_xlabel("bumper bottom edge above floor (cm)"); ax.set_ylabel("ball rolling speed after hit (m/s)")
    ax.set_title("Bumper height is forgiving up to ~3.8 cm")
    ax = axes[2]
    br = cc["brake"]
    for cx, c, name in ((-0.032, C1, "COM 3.2 cm behind axle (repo)"), (0.0, C2, "COM on axle (URDF inertial)")):
        rs = sorted([r for r in br if r["com_x"] == cx], key=lambda r: r["bumper_mass"])
        ax.plot([1000 * r["bumper_mass"] for r in rs], [r["max_pitch_deg"] for r in rs], "o-", c=c, ms=6, label=name)
    ax.legend(loc="center right", fontsize=8)
    lbl(ax, 5, 6.4, "at ~8° a 1 cm-clearance\nbumper hits the floor", c=INK2)
    ax.set_ylim(0, 10); ax.set_xlabel("bumper mass (g), 7.5 cm ahead of axle"); ax.set_ylabel("max nose-down pitch on stop (deg)")
    ax.set_title("Hard stop: pitch depends on the COM")
    fig.savefig(os.path.join(F, "fig_contact.png"), dpi=105)


# ---------------------------------------------------------------- 7. pin action
def fig_pins():
    g = load("pin_action_crr0.0003.json")["grid"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
    for pm, c in ((0.006, C1), (0.012, C3), (0.030, C2)):
        rs = sorted([r for r in g if r["v_cmd"] == 0.21 and r["pin_mass"] == pm], key=lambda r: r["y0"])
        ax.plot([100 * r["y0"] for r in rs], [r["pins"] for r in rs], "o-", c=c, ms=5, lw=1.5, label=f"{pm*1000:.0f} g pins")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(-10.5, 10.5); ax.set_ylim(-0.2, 10)
    ax.axhline(10, c=INK2, lw=1, ls=":"); lbl(ax, -10, 9.4, "strike", c=INK2)
    ax.set_xlabel("where the ball arrives, relative to the head pin (cm)")
    ax.set_ylabel("pins down")
    ax.set_title("Proposal scale, ball arriving at 0.21 m/s: 0–5 pins, never a strike (sim)")
    fig.savefig(os.path.join(F, "fig_pin_action.png"), dpi=110)


# ---------------------------------------------------------------- 8. too clean
def fig_clean():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "all_lane2m", "trials.csv"))))
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    for n, c, name in (("servo_MG996R_arm15cm_head20g", C1, "MG996R kicker: heading = 0.99 × start yaw, R² = 1.00"),
                       ("ram_drive_plastic_cover", C4, "ram + cover: 0.55 × start yaw, R² = 0.84"),
                       ("ram_drive_exposed_cam", C2, "ram, exposed camera: uncorrelated (R² = 0.02)")):
        R = [r for r in rows if r["name"] == n]
        ax.plot(np.degrees([float(r["dr_yaw0"]) for r in R]), [float(r["heading_deg"]) for r in R], "o", c=c, ms=5,
                alpha=0.8, label=name)
    ax.plot([-2, 2], [-2, 2], c=GRAY, lw=1, ls="--")
    ax.set_xlabel("robot start yaw injected by domain randomisation (deg)")
    ax.set_ylabel("measured ball launch heading (deg)")
    ax.set_title("The '~1° direction spread' is the randomiser's own ±2° input")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.savefig(os.path.join(F, "fig_dr_circular.png"), dpi=110)


if __name__ == "__main__":
    for f in (fig_slope, fig_geometry, fig_blind, fig_ranging, fig_calib, fig_contact, fig_pins, fig_clean):
        f(); print("ok", f.__name__)
