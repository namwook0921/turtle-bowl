"""Shared helpers for the audit experiments.

Re-uses the repo's own MJCF builder (scene.build_xml) and motor model
(sim.Motor / sim.WHEEL) unchanged, and patches the generated XML string to add
things the repo does not model:
  * a flat 3D-printed bumper on the front (the proposal's actuator),
  * foam-board lane rails,
  * a floor slope (by tilting gravity),
  * a ball rolling-resistance value that is not clipped by the floor's own
    (MuJoCo combines friction with element-wise max, so the floor's 1e-4 m
    would otherwise be a floor on rolling resistance),
  * a hollow (shell) ball option.
Nothing in the repo is modified.
"""
from __future__ import annotations
import math, os, sys, re
from dataclasses import dataclass, replace, field
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import mujoco  # noqa: E402
from scene import RobotParams, SceneParams, build_xml, pin_positions  # noqa: E402
from sim import Motor, WHEEL, TB3_MAX_LIN  # noqa: E402

G = 9.81
INCH = 0.0254


@dataclass
class Proposal:
    """The proposal's lane, with every unknown as a parameter (defaults = my best guess)."""
    ball_d: float = 2 * INCH          # 2" hard plastic ball (proposal BOM)
    ball_mass: float = 0.060          # GUESS: solid ABS/PP 2" ball ~ 60-70 g; hollow ~ 20-35 g
    ball_shell: bool = False          # hollow ball -> I = 2/3 m r^2
    crr: float = 0.004                # rolling-resistance coefficient (dimensionless, = mu_roll / r). UNKNOWN
    pin_scale: float = 0.24           # 0.24 x regulation -> 7.3 cm spacing, rack fits a 25 cm lane
    pin_mass: float = 0.012           # GUESS: 3D-printed PLA pin 9 cm tall, ~20% infill
    lane_distance: float = 1.22       # robot centre at start -> head pin; the ball starts 1.0 m before the head pin
    lane_width: float = 0.25          # between the rails
    rails: bool = True
    rail_height: float = 0.05
    slope_lat_deg: float = 0.0        # +: floor falls toward +y (left)
    slope_long_deg: float = 0.0       # +: floor falls toward +x (downhill toward the pins)
    restitution_dampratio: float = 0.20   # repo default (e ~ 0.5-0.6 in MuJoCo); UNKNOWN for real
    bumper: bool = True
    bumper_x: float = 0.075           # bumper face, m ahead of the wheel axle
    bumper_zlo: float = 0.010         # bumper face bottom edge above the floor (m)
    bumper_zhi: float = 0.060         # top edge
    bumper_w: float = 0.12            # width
    bumper_mass: float = 0.040
    bumper_mu: float = 0.4


def _patch(xml: str, pp: Proposal, r_wheel=0.033) -> str:
    rb = pp.ball_d / 2
    # rolling resistance: torque = mu_roll * N with mu_roll [m] = Crr * r
    mu_roll = pp.crr * rb
    xml = re.sub(r'(<geom name="floor"[^>]*friction=")([\d.]+) ([\d.]+) ([\d.e-]+)"',
                 lambda m: f'{m.group(1)}{m.group(2)} {m.group(3)} {min(mu_roll, 1e-6):.2e}"', xml)
    xml = re.sub(r'(<geom name="ball"[^>]*friction=")([\d.]+) ([\d.]+) ([\d.e-]+)"',
                 lambda m: f'{m.group(1)}{m.group(2)} {m.group(3)} {mu_roll:.3e}"', xml)
    if pp.ball_shell:
        xml = xml.replace('<geom name="ball" type="sphere"', '<geom name="ball" type="sphere" shellinertia="true"')
    add = ""
    if pp.bumper:
        t = 0.006
        zc = (pp.bumper_zlo + pp.bumper_zhi) / 2 - r_wheel
        hz = (pp.bumper_zhi - pp.bumper_zlo) / 2
        add = (f'<geom name="bumper" type="box" size="{t/2:.4f} {pp.bumper_w/2:.4f} {hz:.4f}" '
               f'pos="{pp.bumper_x - t/2:.4f} 0 {zc:.4f}" mass="{pp.bumper_mass}" '
               f'friction="{pp.bumper_mu} 0.005 0.0001" rgba="0.9 0.5 0.1 1"/>\n      ')
    xml = xml.replace('<geom name="caster"', add + '<geom name="caster"', 1)
    if pp.rails:
        L = pp.lane_distance + 0.6
        x0 = 0.25
        rails = "".join(
            f'<geom name="rail_{s}" type="box" size="{L/2:.3f} 0.0025 {pp.rail_height/2:.3f}" '
            f'pos="{x0 + L/2:.3f} {sgn*(pp.lane_width/2 + 0.0025):.4f} {pp.rail_height/2:.3f}" rgba="0.95 0.95 0.9 1"/>'
            for s, sgn in (("l", 1), ("r", -1)))
        xml = xml.replace('<camera name="overview"', rails + '\n    <camera name="overview"', 1)
    return xml


def build(pp: Proposal, robot_xy=(0.0, 0.0), robot_yaw=0.0, ball_xy=None, rp: RobotParams | None = None,
          pins=True, com_x=None):
    rb = pp.ball_d / 2
    sp = SceneParams(ball_radius=rb, ball_mass=pp.ball_mass, pin_scale=pp.pin_scale, pin_mass=pp.pin_mass,
                     lane_distance=pp.lane_distance, impact_dampratio=pp.restitution_dampratio)
    rp = rp or RobotParams(camera_mode="exposed")
    if ball_xy is None:
        ball_xy = (pp.bumper_x + rb + 0.12, 0.0)
    xml = build_xml(rp, sp, ball_xy=ball_xy, robot_yaw=robot_yaw, robot_xy=robot_xy)
    if not pins:
        xml = re.sub(r'<body name="pin\d+".*?</body>', '', xml, flags=re.S)
    xml = _patch(xml, pp)
    if com_x is not None:   # move the chassis mass (repo puts it 3.2 cm behind the axle; the URDF puts it on the axle)
        xml = xml.replace('<geom name="base_mass" type="box" size="0.070 0.070 0.040" pos="-0.032 0 0.007"',
                          f'<geom name="base_mass" type="box" size="0.070 0.070 0.040" pos="{com_x} 0 0.007"')
    m = mujoco.MjModel.from_xml_string(xml)
    sl, sg = math.radians(pp.slope_lat_deg), math.radians(pp.slope_long_deg)
    m.opt.gravity[:] = [G * math.sin(sg), G * math.sin(sl), -G * math.cos(sl) * math.cos(sg)]
    return m, sp, rp


def drive_shot(pp: Proposal, v_cmd=TB3_MAX_LIN, w0_scale=1.0, yaw=0.0, ball_dy=0.0, t_max=25.0,
               stop_after_contact=0.15, record=False, heading_kp=0.0, rp=None, settle=0.3, pins=True,
               y0=0.0, com_x=None):
    """Robot starts at the origin and drives straight (optionally heading-held) through the ball.
    Returns a dict of launch and outcome metrics."""
    m, sp, rp = build(pp, robot_xy=(0.0, y0), robot_yaw=yaw,
                      ball_xy=(pp.bumper_x + pp.ball_d / 2 + 0.12, y0 + ball_dy), rp=rp, pins=pins, com_x=com_x)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    wheel = Motor(WHEEL.stall, WHEEL.w_noload * w0_scale, WHEEL.kp)
    jl, jr = m.joint("wheel_l_j").id, m.joint("wheel_r_j").id
    dl, dr_ = m.jnt_dofadr[jl], m.jnt_dofadr[jr]
    ball_b, ball_g = m.body("ball").id, m.geom("ball").id
    base_b = m.body("base").id
    robot_b = {base_b, m.body("wheel_l").id, m.body("wheel_r").id}
    bumper_g = m.geom("bumper").id if pp.bumper else -1
    pin_b = [m.body(f"pin{i}").id for i in range(10)] if pins else []
    r, ht = rp.wheel_radius, rp.wheel_track / 2
    t_contact, contacts, out = None, [], {}
    vmax, heading, w_ball0 = 0.0, None, None
    yaw_c0, yaw_c1 = None, None
    traj = []
    ball_stop_t = None
    # line where the ball would first touch a head pin standing on its spot
    x_head = pp.lane_distance - pp.ball_d / 2 - 0.0605 * pp.pin_scale
    y_at_head = None
    reached = False
    max_pitch = 0.0
    min_bumper_z = 1.0
    while d.time < t_max:
        t = d.time
        R = d.xmat[base_b].reshape(3, 3)
        yaw_now = math.atan2(R[1, 0], R[0, 0])
        if t < settle:
            v = 0.0
        elif t_contact is not None and t > t_contact + stop_after_contact:
            v = 0.0
        else:
            v = v_cmd
        w = heading_kp * (yaw - yaw_now) if v > 0 else 0.0
        wl, wr = (v - w * ht) / r, (v + w * ht) / r
        d.ctrl[0] = wheel.torque(wl, d.qvel[dl])
        d.ctrl[1] = wheel.torque(wr, d.qvel[dr_])
        mujoco.mj_step(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if ball_g in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == ball_g else c.geom1
                if m.geom_bodyid[other] in robot_b:
                    if t_contact is None:
                        t_contact = d.time
                        yaw_c0 = yaw_now
                    bc = d.xpos[ball_b]
                    contacts.append((d.time, m.geom(other).name, c.pos[2] - bc[2],
                                     (c.pos[:2] - bc[:2]).tolist()))
        vel = d.qvel[m.jnt_dofadr[m.joint("ball_j").id]:][:6]
        sp_ = float(np.hypot(vel[0], vel[1]))
        bx, by = d.xpos[ball_b][:2]
        if t_contact is not None:
            if d.time - t_contact < 0.5:
                if sp_ > vmax:
                    vmax = sp_
                    w_ball0 = vel[3:6].copy()
            if heading is None and d.time - t_contact > 0.3 and sp_ > 0.01:
                heading = math.degrees(math.atan2(vel[1], vel[0]))
                yaw_c1 = yaw_now
            if 'v_roll' not in out and d.time - t_contact > 0.6:
                out['v_roll'] = sp_
        zb = R[:, 2]
        max_pitch = max(max_pitch, math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0])))))
        if pp.bumper:
            # lowest point of the bumper box
            gx = d.geom_xpos[bumper_g]; gR = d.geom_xmat[bumper_g].reshape(3, 3)
            hs = m.geom_size[bumper_g]
            zlow = gx[2] - abs(gR[2, 0]) * hs[0] - abs(gR[2, 1]) * hs[1] - abs(gR[2, 2]) * hs[2]
            min_bumper_z = min(min_bumper_z, zlow)
        if record and int(round(d.time / m.opt.timestep)) % 40 == 0:
            traj.append((d.time, float(bx), float(by), sp_))
        if y_at_head is None and bx >= x_head - 0.0:
            y_at_head = float(by)
            reached = True
        if ball_stop_t is None and t_contact is not None and d.time > t_contact + 0.5 and (
                sp_ < 0.003 or bx > x_head + 0.5):
            ball_stop_t = d.time
        if ball_stop_t is not None and d.time > ball_stop_t + (1.2 if pins else 0.0):
            break
    down = 0
    for b in pin_b:
        if d.xmat[b].reshape(3, 3)[2, 2] < math.cos(math.radians(45)):
            down += 1
    bx, by = d.xpos[ball_b][:2]
    out.update(t_contact=t_contact, v_ball=vmax, heading_deg=heading, reached=reached,
               y_at_head=y_at_head, ball_end=(float(bx), float(by)), pins_down=down,
               contact_dz=(np.median([c[2] for c in contacts[:20]]) if contacts else None),
               contact_geoms=sorted({c[1] for c in contacts}),
               robot_yaw_change_deg=(math.degrees(yaw_c1 - yaw_c0) if yaw_c1 is not None else None),
               ball_spin=(w_ball0.tolist() if w_ball0 is not None else None),
               max_pitch_deg=max_pitch, min_bumper_z=min_bumper_z, traj=traj if record else None)
    return out


def roll_ode(v0, crr, k=0.4, slope_lat_deg=0.0, slope_long_deg=0.0, x_target=1.0, dt=0.002, t_max=60.0, heading_deg=0.0):
    """2-D rolling-ball ODE: rolling resistance opposes velocity, slope adds g*sin/(1+k).
    Returns (reached, y at x_target, speed at x_target, time, path)."""
    a_rr = crr * G / (1 + k)
    gx = G * math.sin(math.radians(slope_long_deg)) / (1 + k)
    gy = G * math.sin(math.radians(slope_lat_deg)) / (1 + k)
    h = math.radians(heading_deg)
    p = np.array([0.0, 0.0]); v = v0 * np.array([math.cos(h), math.sin(h)])
    t = 0.0
    path = [p.copy()]
    while t < t_max:
        s = np.linalg.norm(v)
        if s < 1e-4 and abs(gx) + abs(gy) < a_rr:
            return False, None, 0.0, t, np.array(path)
        acc = np.array([gx, gy]) - (a_rr * v / s if s > 1e-9 else 0)
        v = v + acc * dt
        p = p + v * dt
        t += dt
        if len(path) < 20000 and int(t / dt) % 10 == 0:
            path.append(p.copy())
        if p[0] >= x_target:
            return True, float(p[1]), float(np.linalg.norm(v)), t, np.array(path)
    return False, None, 0.0, t, np.array(path)
