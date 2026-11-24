"""Interactive MuJoCo viewer for one configuration.
macOS: run with `mjpython view.py bat` (mjpython ships with the mujoco pip package).
"""
import sys, time, numpy as np, mujoco, mujoco.viewer
import sim
from sim import Config, WHEEL, SERVOS, _servo_pos, Motor
from scene import RobotParams

PRESETS = {
    "bat": Config("bat", "spin", robot=RobotParams(attachment="bat", bat_length=0.35, bat_mass=0.15)),
    "servo": Config("servo", "servo", robot=RobotParams(attachment="pendulum", pend_arm_len=0.15)),
    "spring": Config("spring", "spring", robot=RobotParams(attachment="pendulum", pend_spring_k=0.3, pend_head_mass=0.1)),
    "ram": Config("ram", "drive"),
    "cover": Config("cover", "drive", robot=RobotParams(camera_mode="cover")),
}
cfg = PRESETS[sys.argv[1] if len(sys.argv) > 1 else "bat"]
m, rp, sp = sim._setup(cfg, sim.sample_dr(None))
d = mujoco.MjData(m)
kick = rp.attachment == "pendulum"
if kick:
    kq, kv = m.jnt_qposadr[m.joint("kick").id], m.jnt_dofadr[m.joint("kick").id]
    d.qpos[kq] = cfg.cock_angle
ql, qr = m.jnt_dofadr[m.joint("wheel_l_j").id], m.jnt_dofadr[m.joint("wheel_r_j").id]
r, ht = rp.wheel_radius, rp.wheel_track / 2
with mujoco.viewer.launch_passive(m, d) as v:
    t0 = time.time()
    while v.is_running():
        go = d.time > 1.0  # 1 s pause so you can look first
        wl = wr = 0.0
        if go and cfg.mode == "spin" and d.time < 2.4: wl, wr = -cfg.ang_cmd * ht / r, cfg.ang_cmd * ht / r
        if go and cfg.mode == "drive" and d.time < 3.0: wl = wr = cfg.lin_cmd / r
        d.ctrl[0] = WHEEL.torque(wl, d.qvel[ql]); d.ctrl[1] = WHEEL.torque(wr, d.qvel[qr])
        if kick:
            if cfg.mode == "servo":
                d.ctrl[2] = _servo_pos(SERVOS[cfg.servo], cfg.kick_target if go else cfg.cock_angle, d.qpos[kq], d.qvel[kv])
            else:
                d.ctrl[2] = 0.0 if go else _servo_pos(Motor(5, 50, 50), cfg.cock_angle, d.qpos[kq], d.qvel[kv])
        mujoco.mj_step(m, d)
        if d.time % 0.01 < m.opt.timestep:
            v.sync()
            dt = d.time - (time.time() - t0)
            if dt > 0: time.sleep(dt)
