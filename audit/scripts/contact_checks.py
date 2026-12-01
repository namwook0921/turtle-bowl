"""Contact geometry: where does the robot touch the ball, does an off-centre hit
steer the ball or turn the robot, and what does braking do with a bumper on?

  R. the repo's own ram (10 cm ball, exposed camera / clear cover): contact
     geoms and contact height vs ball centre; ball heading vs lateral offset
  P. the proposal: flat bumper + 2" ball. bumper bottom-edge height sweep,
     lateral offset sweep, hitting while still correcting heading
  B. braking after the hit: forward pitch and lowest bumper point vs bumper mass
     and chassis COM position (repo: 3.2 cm behind axle; URDF: on the axle)
Writes audit/data/contact_checks.json
"""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auditlib import *  # noqa
import sim as repo_sim
from sim import Config, run_trial

OUT = os.path.join(ROOT, "audit", "data")


# ------------------------------------------------------------- R. repo ram
def _repo(args):
    cam, dy = args
    base = repo_sim.sample_dr(None)
    orig = repo_sim.sample_dr
    repo_sim.sample_dr = lambda rng: dict(base, ball_dy=dy)
    contacts = []
    ball_g = []

    def on_step(m, d):
        if not ball_g:
            ball_g.append(m.geom("ball").id)
        bg = ball_g[0]
        rb = {m.body(n).id for n in ("base", "wheel_l", "wheel_r")}
        for i in range(d.ncon):
            c = d.contact[i]
            if bg in (c.geom1, c.geom2):
                o = c.geom2 if c.geom1 == bg else c.geom1
                if m.geom_bodyid[o] in rb:
                    bc = d.xpos[m.body("ball").id]
                    contacts.append((m.geom(o).name, float(c.pos[2] - bc[2]), float(c.pos[1] - bc[1])))
    cfg = Config("r", "drive", robot=RobotParams(camera_mode=cam), scene=SceneParams(lane_distance=1.0))
    try:
        r = run_trial(cfg, None, on_step=on_step)
    finally:
        repo_sim.sample_dr = orig
    first = contacts[:30]
    return dict(cam=cam, dy=dy, heading=r["heading_deg"], v=r["v_ball_max"], pins=r["pins_down"],
                geoms=sorted({c[0] for c in contacts}),
                first_geom=first[0][0] if first else None,
                dz_first=float(np.median([c[1] for c in first])) if first else None)


# ------------------------------------------------------------- P. proposal bumper
def _prop(args):
    kind, val = args
    pp = Proposal(rails=False)
    kw = dict(pins=False)
    if kind == "zlo":
        pp = replace(pp, bumper_zlo=val, bumper_zhi=max(0.06, val + 0.02))
    elif kind == "dy":
        kw["ball_dy"] = val
    elif kind == "yaw_err":          # start yawed, heading controller still correcting at contact
        kw.update(yaw=0.0, heading_kp=3.0)
        kw["_yaw0"] = math.radians(val)
    elif kind == "shell":
        pp = replace(pp, ball_shell=bool(val), ball_mass=0.03 if val else 0.06)
    y0 = kw.pop("_yaw0", None)
    if y0 is not None:
        # robot starts yawed by y0 but is told to hold yaw 0; ball straight ahead of the start
        m_r = drive_shot_yawed(pp, y0)
        return dict(kind=kind, val=val, **m_r)
    r = drive_shot(pp, **kw)
    r.pop("traj", None)
    return dict(kind=kind, val=val, **{k: r[k] for k in ("v_ball", "v_roll", "heading_deg", "contact_dz",
                                                           "contact_geoms", "robot_yaw_change_deg", "ball_spin")
                                         if k in r})


def drive_shot_yawed(pp, yaw0):
    """Like drive_shot but the robot starts yawed by yaw0 and a P controller turns it back to 0
    (the planner's STRIKE uses w = 3*(yaw_d - yaw), clipped to 0.5 rad/s). Reports the ball
    heading vs the robot's yaw at contact."""
    m, sp, rp = build(pp, robot_yaw=yaw0, ball_xy=(pp.bumper_x + pp.ball_d / 2 + 0.12, 0.0), pins=False)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    dl, dr = m.jnt_dofadr[m.joint("wheel_l_j").id], m.jnt_dofadr[m.joint("wheel_r_j").id]
    base, bg = m.body("base").id, m.geom("ball").id
    jb = m.jnt_dofadr[m.joint("ball_j").id]
    rb = {base, m.body("wheel_l").id, m.body("wheel_r").id}
    t_c, yaw_c, wz_c, heading = None, None, None, None
    while d.time < 4.0:
        R = d.xmat[base].reshape(3, 3); yaw = math.atan2(R[1, 0], R[0, 0])
        v = 0.22 if d.time > 0.3 and (t_c is None or d.time < t_c + 0.15) else 0.0
        w = float(np.clip(3.0 * (0.0 - yaw), -0.5, 0.5)) if v > 0 else 0.0
        d.ctrl[0] = WHEEL.torque((v - w * 0.08) / 0.033, d.qvel[dl]); d.ctrl[1] = WHEEL.torque((v + w * 0.08) / 0.033, d.qvel[dr])
        mujoco.mj_step(m, d)
        if t_c is None:
            for i in range(d.ncon):
                c = d.contact[i]
                if bg in (c.geom1, c.geom2) and m.geom_bodyid[c.geom2 if c.geom1 == bg else c.geom1] in rb:
                    t_c, yaw_c, wz_c = d.time, yaw, d.qvel[m.jnt_dofadr[m.joint("base_j").id] + 5]
                    break
        elif heading is None and d.time > t_c + 0.3:
            heading = math.degrees(math.atan2(d.qvel[jb + 1], d.qvel[jb]))
    return dict(robot_yaw_at_contact_deg=math.degrees(yaw_c) if yaw_c is not None else None,
                robot_yawrate_at_contact=wz_c, heading_deg=heading)


# ------------------------------------------------------------- B. braking
def _brake(args):
    bm, com_x, zlo = args
    pp = Proposal(rails=False, bumper_mass=bm, bumper_zlo=zlo)
    r = drive_shot(pp, pins=False, com_x=com_x, stop_after_contact=0.15)
    return dict(bumper_mass=bm, com_x=com_x, zlo=zlo, max_pitch_deg=r["max_pitch_deg"], min_bumper_z=r["min_bumper_z"])


if __name__ == "__main__":
    res = {}
    with Pool(os.cpu_count()) as p:
        res["repo"] = p.map(_repo, [(c, dy) for c in ("exposed", "cover") for dy in (-0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04)])
        for r in res["repo"]:
            print(r)
        jobs = ([("zlo", z) for z in (0.005, 0.015, 0.022, 0.028, 0.032, 0.038, 0.045)] +
                [("dy", y) for y in (-0.05, -0.03, -0.015, 0.0, 0.015, 0.03, 0.05)] +
                [("yaw_err", a) for a in (0.0, 1.0, 2.0, 4.0, 6.0)] +
                [("shell", s) for s in (0, 1)])
        res["proposal"] = p.map(_prop, jobs)
        for r in res["proposal"]:
            print(r)
        res["brake"] = p.map(_brake, [(bm, cx, 0.010) for bm in (0.0, 0.05, 0.10, 0.20) for cx in (-0.032, 0.0)])
        for r in res["brake"]:
            print(r)
    json.dump(res, open(os.path.join(OUT, "contact_checks.json"), "w"), default=float, indent=1)
