"""Run one bowling trial in MuJoCo and return metrics.

Motor models (all in Python, applied as joint torques every step):

* Wheels - Dynamixel XL430-W250-T behind the TurtleBot3 velocity controller.
  Linear torque-speed curve: tau_max(w) = stall * (1 - w/w_noload).
  Datasheet: 1.5 Nm stall / 61 rpm (6.39 rad/s) no-load at 12 V.
  ASSUMPTION: fresh 3S LiPo (~12.3 V) -> w_noload 6.7 rad/s. The TB3 firmware
  caps cmd at 0.22 m/s and 2.84 rad/s; we command those caps.
* Hobby servos - same linear curve, P-position loop that saturates (that's how
  analog/digital hobby servos behave on a big step).
  SG90:   0.18 Nm stall, 0.10 s/60deg -> 10.5 rad/s  (4.8 V)
  MG996R: 1.08 Nm stall, 0.14 s/60deg ->  7.5 rad/s  (6 V)
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field, replace
import numpy as np
import mujoco

from scene import RobotParams, SceneParams, build_xml, pin_positions


@dataclass
class Motor:
    stall: float
    w_noload: float
    kp: float

    def torque(self, w_ref, w):
        u = self.kp * (w_ref - w)
        # available torque in the direction of u
        if u * w >= 0:
            lim = self.stall * max(0.0, 1.0 - abs(w) / self.w_noload)
        else:  # braking / reversing: full stall torque available
            lim = self.stall
        return float(np.clip(u, -lim, lim))


WHEEL = Motor(stall=1.5, w_noload=6.7, kp=5.0)
SERVOS = {
    "SG90": Motor(stall=0.18, w_noload=10.5, kp=3.0),
    "MG996R": Motor(stall=1.08, w_noload=7.5, kp=10.0),
}

TB3_MAX_LIN = 0.22   # m/s  (TB3 Burger spec / firmware cap)
TB3_MAX_ANG = 2.84   # rad/s


@dataclass
class Config:
    name: str
    mode: str                       # spin | drive | servo | spring
    robot: RobotParams = field(default_factory=RobotParams)
    scene: SceneParams = field(default_factory=SceneParams)
    spinup_angle: float = math.pi   # rad of rotation before the bat reaches the ball
    servo: str = "MG996R"
    cock_angle: float = 1.4         # rad, kicker pulled back
    kick_target: float = -0.8       # rad, servo target (past bottom)
    ang_cmd: float = TB3_MAX_ANG
    lin_cmd: float = TB3_MAX_LIN
    # Shift the whole robot+ball setup sideways (m) so the ball path lines up
    # with the head pin. For the bat this is calibrated from one nominal run
    # (see experiments.py): you would do the same on the real lane.
    aim_y: float = 0.0


def sample_dr(rng: np.random.Generator | None):
    """Small domain randomisation. Returns dict of multipliers/offsets."""
    if rng is None:
        return dict(floor_mu=1, wheel_mu=1, ball_mu=1, ball_m=1, pin_m=1, att_m=1,
                    w0=1, stall=1, servo_w0=1, servo_stall=1, ball_dx=0, ball_dy=0,
                    yaw0=0, latency=0.0, restit=1)
    u = lambda a: rng.uniform(1 - a, 1 + a)
    return dict(
        floor_mu=u(0.20), wheel_mu=u(0.15), ball_mu=u(0.20),
        ball_m=u(0.10), pin_m=u(0.10), att_m=u(0.10),
        w0=u(0.07), stall=u(0.10),             # battery voltage / motor spread
        servo_w0=u(0.10), servo_stall=u(0.10),
        ball_dx=rng.uniform(-0.005, 0.005), ball_dy=rng.uniform(-0.005, 0.005),
        yaw0=math.radians(rng.uniform(-2, 2)),
        latency=rng.uniform(0.0, 0.030),       # command/contact timing jitter
        restit=u(0.25),                        # contact damping -> e ~ 0.55-0.68
    )


def _setup(cfg: Config, dr: dict):
    rp = replace(cfg.robot,
                 wheel_friction=cfg.robot.wheel_friction * dr["wheel_mu"],
                 bat_mass=cfg.robot.bat_mass * dr["att_m"],
                 pend_arm_mass=cfg.robot.pend_arm_mass * dr["att_m"],
                 pend_head_mass=cfg.robot.pend_head_mass * dr["att_m"])
    sp = replace(cfg.scene,
                 floor_friction=cfg.scene.floor_friction * dr["floor_mu"],
                 ball_friction=cfg.scene.ball_friction * dr["ball_mu"],
                 ball_mass=cfg.scene.ball_mass * dr["ball_m"],
                 pin_mass=cfg.scene.pin_mass * dr["pin_m"],
                 impact_dampratio=cfg.scene.impact_dampratio * dr["restit"])
    rb = sp.ball_radius
    yaw0 = 0.0
    robot_xy = (0.0, 0.0)
    if cfg.mode == "spin":
        if rp.attachment == "bat":
            rc = rp.bat_length - 0.04             # strike 4 cm in from the tip
            ball = (0.010 + rb + 0.004, -rc)
            robot_xy = (0.0, rc)
        else:                                     # bare chassis, rear corner
            ball = (0.062, -0.142)
        yaw0 = -cfg.spinup_angle
    elif cfg.mode == "drive":
        ball = (0.25, 0.0)
    else:  # servo / spring pendulum kicker
        ball = (0.095 + 0.008 + rb + 0.003, 0.0)
    ball = (ball[0] + robot_xy[0] + dr["ball_dx"], ball[1] + robot_xy[1] + cfg.aim_y + dr["ball_dy"])
    robot_xy = (robot_xy[0], robot_xy[1] + cfg.aim_y)
    xml = build_xml(rp, sp, ball_xy=ball, robot_yaw=yaw0 + dr["yaw0"], robot_xy=robot_xy)
    return mujoco.MjModel.from_xml_string(xml), rp, sp


def run_trial(cfg: Config, rng=None, t_max=20.0, record=False, on_step=None):
    dr = sample_dr(rng)
    m, rp, sp = _setup(cfg, dr)
    d = mujoco.MjData(m)

    wheel = Motor(WHEEL.stall * dr["stall"], WHEEL.w_noload * dr["w0"], WHEEL.kp)
    sv = SERVOS[cfg.servo]
    servo = Motor(sv.stall * dr["servo_stall"], sv.w_noload * dr["servo_w0"], sv.kp)

    jid = lambda n: m.joint(n).id
    qadr_l, qadr_r = m.jnt_dofadr[jid("wheel_l_j")], m.jnt_dofadr[jid("wheel_r_j")]
    has_kick = rp.attachment == "pendulum"
    if has_kick:
        kq = m.jnt_qposadr[jid("kick")]
        kv = m.jnt_dofadr[jid("kick")]
        d.qpos[kq] = cfg.cock_angle
    mujoco.mj_forward(m, d)
    ball_gid0 = m.geom("ball").id
    rb_set = {m.body(n).id for n in ("base", "wheel_l", "wheel_r")}
    for i in range(d.ncon):
        c = d.contact[i]
        if ball_gid0 in (c.geom1, c.geom2) and (m.geom_bodyid[c.geom1] in rb_set or m.geom_bodyid[c.geom2] in rb_set):
            raise ValueError(f"{cfg.name}: ball overlaps robot at t=0 (infeasible geometry)")

    ball_bid = m.body("ball").id
    ball_gid = m.geom("ball").id
    robot_bodies = {m.body(n).id for n in ("base", "wheel_l", "wheel_r")}
    if has_kick:
        robot_bodies.add(m.body("kicker").id)
    cam_gid = m.geom("camera").id
    pin_bids = [m.body(f"pin{i}").id for i in range(10)]
    base_bid = m.body("base").id

    r, ht = rp.wheel_radius, rp.wheel_track / 2
    t_start = dr["latency"]
    t_contact = None
    cam_fmax = 0.0
    max_tilt = 0.0
    traj = []
    vmax = 0.0
    heading = None
    frame = np.zeros(6)
    ball_stop_t = None
    y_deck = None

    while d.time < t_max:
        t = d.time
        go = t >= t_start
        # ---- wheel commands
        if cfg.mode == "spin" and go:
            wl_ref, wr_ref = -cfg.ang_cmd * ht / r, cfg.ang_cmd * ht / r
        elif cfg.mode == "drive" and go:
            wl_ref = wr_ref = cfg.lin_cmd / r
        else:
            wl_ref = wr_ref = 0.0
        # stop the robot shortly after it has hit the ball
        if t_contact is not None and t > t_contact + 0.15:
            wl_ref = wr_ref = 0.0
        d.ctrl[0] = wheel.torque(wl_ref, d.qvel[qadr_l])
        d.ctrl[1] = wheel.torque(wr_ref, d.qvel[qadr_r])
        if has_kick:
            q, qd = d.qpos[kq], d.qvel[kv]
            if cfg.mode == "servo":
                tgt = cfg.kick_target if go else cfg.cock_angle
                d.ctrl[2] = _servo_pos(servo, tgt, q, qd)
            else:  # spring: servo holds the latch until release, then lets go
                d.ctrl[2] = (_servo_pos(Motor(5.0, 50, 50), cfg.cock_angle, q, qd)
                             if not go else 0.0)

        mujoco.mj_step(m, d)
        if on_step is not None:
            on_step(m, d)

        # ---- contacts
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            if t_contact is None and (
                    (g1 == ball_gid and b2 in robot_bodies) or (g2 == ball_gid and b1 in robot_bodies)):
                t_contact = d.time
            if g1 == cam_gid or g2 == cam_gid:
                other = g2 if g1 == cam_gid else g1
                if m.geom_bodyid[other] not in robot_bodies:
                    mujoco.mj_contactForce(m, d, i, frame)
                    cam_fmax = max(cam_fmax, abs(frame[0]))

        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, ball_bid, vel, 0)
        vxy = vel[3:5]
        sp_ = float(np.hypot(*vxy))
        bx, by = d.xpos[ball_bid][:2]
        if t_contact is not None and d.time - t_contact < 0.4:
            if sp_ > vmax:
                vmax = sp_
        if t_contact is not None and heading is None and d.time - t_contact > 0.25 and sp_ > 0.02:
            heading = math.degrees(math.atan2(vxy[1], vxy[0]))
        zb = d.xmat[base_bid].reshape(3, 3)[:, 2]
        max_tilt = max(max_tilt, math.degrees(math.acos(min(1.0, zb[2]))))
        if record and int(round(d.time / m.opt.timestep)) % 20 == 0:
            traj.append((d.time, bx, by, sp_))
        # terminate: ball past the deck or stopped, then let pins settle
        if ball_stop_t is None and t_contact is not None and d.time > t_contact + 0.5 and (
                bx > sp.lane_distance + 0.6 or sp_ < 0.01 or abs(by) > 1.5):
            ball_stop_t = d.time
        if ball_stop_t is not None and d.time > ball_stop_t + 1.5:
            break
        # lateral position when the ball crosses the head-pin line
        if y_deck is None and bx >= sp.lane_distance - 0.3:
            y_deck = float(by)

    # pins down
    down = 0
    for b in pin_bids:
        z = d.xmat[b].reshape(3, 3)[:, 2]
        if z[2] < math.cos(math.radians(45)):
            down += 1
    return dict(
        name=cfg.name,
        contact=t_contact is not None,
        t_contact=t_contact if t_contact is not None else float("nan"),
        v_ball_max=vmax,
        heading_deg=heading if heading is not None else float("nan"),
        y_at_deck=y_deck if y_deck is not None else float('nan'),
        pins_down=down,
        cam_force_max=cam_fmax,
        robot_tilt_max=max_tilt,
        dr=dr,
        traj=traj if record else None,
    )


def _servo_pos(servo: Motor, target, q, qd):
    """Hobby-servo position loop: saturating P on angle -> torque-speed curve."""
    u = 40.0 * (target - q) - 0.05 * qd
    if u * qd >= 0:
        lim = servo.stall * max(0.0, 1.0 - abs(qd) / servo.w_noload)
    else:
        lim = servo.stall
    return float(np.clip(u, -lim, lim))
