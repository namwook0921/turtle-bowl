"""Render a still of each attachment for the README (needs EGL/OSMesa or a display)."""
import os, sys, mujoco, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sim import Config, _setup, sample_dr
from scene import RobotParams
cfgs = [Config("bat", "spin", robot=RobotParams(attachment="bat", bat_length=0.35)),
        Config("kicker", "servo", robot=RobotParams(attachment="pendulum", pend_arm_len=0.15)),
        Config("camera cover", "drive", robot=RobotParams(camera_mode="cover"))]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
for ax, c in zip(axes, cfgs):
    m, *_ = _setup(c, sample_dr(None)); d = mujoco.MjData(m)
    if c.robot.attachment == "pendulum": d.qpos[m.jnt_qposadr[m.joint("kick").id]] = 1.0
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0.1, -0.05, 0.06]; cam.distance = 0.75; cam.azimuth = -130; cam.elevation = -25
    r.update_scene(d, cam); ax.imshow(r.render()); ax.set_title(c.name); ax.axis("off")
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "configs.png"), dpi=110)
