"""Render MP4 clips of a configuration (nominal, no randomisation).

usage: xvfb-run -a python video.py OUT_DIR   (on a Mac: MUJOCO_GL=cgl python video.py OUT_DIR)
Each clip = slow-motion close-up of the hit (1/4 speed) + wide real-time shot to the pins.
"""
import os, sys, math, subprocess
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from sim import Config, run_trial
from scene import RobotParams, SceneParams

LANE = float(os.environ.get("LANE", "1.0"))
W, H = 1280, 720
CLIPS = {
    "ram_clear_cover": ("Ram (drive 0.22 m/s) with clear camera cover",
        Config("ram_clear_cover", "drive", scene=SceneParams(lane_distance=LANE), robot=RobotParams(camera_mode="cover"))),
    "bat25_clear_cover": ("Spin in place (2.84 rad/s cmd), 25 cm bat, clear camera cover",
        Config("bat25_clear_cover", "spin", scene=SceneParams(lane_distance=LANE),
               robot=RobotParams(attachment="bat", bat_length=0.25, bat_mass=0.15, camera_mode="cover"))),
}

try:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 26)
except OSError:
    FONT = ImageFont.load_default()


def label(img, lines):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 16 + 34 * len(lines)], fill=(0, 0, 0))
    for i, s in enumerate(lines):
        dr.text((16, 10 + 34 * i), s, fill=(255, 255, 255), font=FONT)
    return np.asarray(im)


def render_clip(key, title, cfg, out):
    # pass 1: find contact time and aim calibration (same as experiments.py)
    if cfg.robot.attachment == "bat":
        h = run_trial(cfg, None)["heading_deg"]
        cfg.aim_y = -(cfg.scene.lane_distance - 0.06) * math.tan(math.radians(h))
    res = run_trial(cfg, None)
    tc = res["t_contact"]
    renderer = {}
    frames = []
    state = dict(next_close=max(0.0, tc - 0.5), next_wide=0.0, vmax=0.0)
    slow_fps_dt = 1 / 120      # rendered every 1/120 s, played at 30 fps -> 1/4 speed

    def cams(m, d):
        close = mujoco.MjvCamera()
        bp = d.xpos[m.body("ball").id]
        close.lookat[:] = [bp[0] * 0.5 + 0.05, bp[1] * 0.5, 0.07]
        close.distance, close.azimuth, close.elevation = 0.75, -125, -28
        wide = mujoco.MjvCamera()
        wide.lookat[:] = [LANE / 2 + 0.1, 0.0, 0.05]
        wide.distance, wide.azimuth, wide.elevation = 1.0 + LANE * 0.8, -35, -28
        return close, wide

    def on_step(m, d):
        if "r" not in renderer:
            renderer["r"] = mujoco.Renderer(m, H, W)
        r = renderer["r"]
        bv = np.hypot(*d.qvel[m.jnt_dofadr[m.joint("ball_j").id]:][:2])
        state["vmax"] = max(state["vmax"], bv)
        close, wide = cams(m, d)
        if tc - 0.5 <= d.time <= tc + 0.6 and d.time >= state["next_close"]:
            state["next_close"] += slow_fps_dt
            r.update_scene(d, close)
            frames.append(("close", label(r.render(), [title, f"1/4 speed   t = {d.time:5.2f} s   ball {bv:4.2f} m/s"])))
        if d.time >= state["next_wide"]:
            state["next_wide"] += 1 / 30
            r.update_scene(d, wide)
            frames.append(("wide", label(r.render(), [title, f"real time   t = {d.time:5.2f} s   ball {bv:4.2f} m/s"])))

    res2 = run_trial(cfg, None, on_step=on_step)
    seq = [f for k, f in frames if k == "close"] + [f for k, f in frames if k == "wide"]
    w = imageio_ffmpeg.write_frames(out, (W, H), fps=30, quality=8, macro_block_size=8,
                                    output_params=["-pix_fmt", "yuv420p"])
    w.send(None)
    for f in seq:
        w.send(np.ascontiguousarray(f))
    w.close()
    print(key, "contact", round(tc, 2), "pins down", res2["pins_down"], "v", round(res2["v_ball_max"], 3), "frames", len(seq), out)


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "results/videos"
    os.makedirs(out_dir, exist_ok=True)
    for k, (title, cfg) in CLIPS.items():
        render_clip(k, title, cfg, os.path.join(out_dir, f"{k}_lane{LANE:g}m.mp4"))
