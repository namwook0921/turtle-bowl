"""Physics sanity checks on the repo's MuJoCo model.

  A. restitution: what e does the contact model give, vs dampratio and impact speed?
     (the README says e~0.6 was "calibrated with a drop test" of the same contact model)
  B. rolling resistance: measured deceleration vs theory; what Crr does the repo use?
  C. floor slope: lateral miss at the head pin vs slope and rolling resistance
     (ODE, cross-checked against MuJoCo with tilted gravity)
  D. motor model: robot top speed vs the no-load-speed assumption (battery)
  E. odometry: sim wheel odometry vs ground truth while turning (the closed-loop
     JSONs report ~6 deg aim-yaw error and ~5 cm odom drift)
Writes audit/data/physics_checks.json
"""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auditlib import *  # noqa
sys.path.insert(0, os.path.join(ROOT, "ros2_ws", "src", "tb3_bowling"))

OUT = os.path.join(ROOT, "audit", "data")
os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------------ A. restitution
def restitution(dampratio, v, ball_r=0.05, mass=0.25):
    xml = f"""<mujoco><option timestep="0.0005" integrator="implicitfast" cone="elliptic" impratio="10"/>
    <default><geom solref="0.004 {dampratio}" solimp="0.95 0.99 0.001"/></default>
    <worldbody><geom name="wall" type="box" size="0.01 0.5 0.5" pos="0 0 0"/>
    <body name="b" pos="{0.01 + ball_r + 0.002} 0 0"><freejoint/><geom type="sphere" size="{ball_r}" mass="{mass}"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml); m.opt.gravity[:] = 0
    d = mujoco.MjData(m); d.qvel[0] = -v
    for _ in range(4000):
        mujoco.mj_step(m, d)
    return d.qvel[0] / v


def part_a():
    res = {}
    for z in (0.15, 0.20, 0.25):
        res[z] = {v: restitution(z, v) for v in (0.05, 0.2, 0.5, 1.0)}
    # e for a linear spring-damper with damping ratio z (what any "drop test" of this model returns)
    theory = {z: math.exp(-z * math.pi / math.sqrt(1 - z * z)) for z in (0.15, 0.20, 0.25)}
    # contacts that actually use 0.2: MuJoCo mixes the two geoms' solref (solmix 1:1 average)
    mixed = {"ball-floor (floor solref 0.004 1)": 0.6, "ball-wheel (wheel solref 0.004 1)": 0.6,
             "ball-chassis / cover / bumper / pin": 0.2}
    return dict(measured=res, linear_theory=theory, mixed_dampratios=mixed)


# ------------------------------------------------------------------ B. rolling decel
def rolling_decel(crr, ball_d, shell=False, v0=0.25):
    pp = Proposal(ball_d=ball_d, crr=crr, ball_shell=shell, rails=False, bumper=False)
    m, *_ = build(pp, robot_xy=(-2.0, 0.0), ball_xy=(0.0, 0.0), pins=False)
    d = mujoco.MjData(m)
    jb = m.jnt_dofadr[m.joint("ball_j").id]
    r = ball_d / 2
    d.qvel[jb] = v0; d.qvel[jb + 4] = v0 / r           # rolling without slipping along +x
    mujoco.mj_forward(m, d)
    ts, vs = [], []
    for i in range(int(3.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if i % 100 == 0:
            ts.append(d.time); vs.append(float(np.hypot(*d.qvel[jb:jb + 2])))
    ts, vs = np.array(ts), np.array(vs)
    ok = vs > 0.03
    a = -np.polyfit(ts[ok], vs[ok], 1)[0]
    k = 2 / 3 if shell else 0.4
    return a, crr * G / (1 + k)


def part_b():
    repo = dict(repo_mu_roll_m=1e-4, repo_ball_r=0.05, repo_crr=1e-4 / 0.05,
                same_mu_roll_on_2in_ball_crr=1e-4 / INCH)
    rows = []
    for crr in (0.002, 0.005, 0.01):
        for shell in (False, True):
            a, th = rolling_decel(crr, 2 * INCH, shell)
            rows.append(dict(crr=crr, shell=shell, a_sim=a, a_theory=th))
    return dict(repo=repo, rows=rows)


# ------------------------------------------------------------------ C. slope
def part_c():
    crrs = [0.001, 0.002, 0.003, 0.005, 0.0075, 0.01]
    slopes = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    grid = {}
    for k_name, k in (("solid", 0.4), ("hollow", 2 / 3)):
        for v0 in (0.20, 0.25, 0.30):
            for crr in crrs:
                for s in slopes:
                    ok, y, vend, t, _ = roll_ode(v0, crr, k, slope_lat_deg=s, x_target=0.94)
                    grid[f"{k_name}|{v0}|{crr}|{s}"] = dict(reached=ok, y=y, v_end=vend, t=t)
    # longitudinal slope: max distance rolled vs crr and slope (uphill negative)
    dist = {}
    for v0 in (0.20, 0.25, 0.30):
        for crr in crrs:
            for s in (-0.2, -0.1, 0.0, 0.1, 0.2):
                ok, y, vend, t, path = roll_ode(v0, crr, 0.4, slope_long_deg=s, x_target=50.0, t_max=120)
                dist[f"{v0}|{crr}|{s}"] = float(path[-1][0]) if len(path) else 0.0
    return dict(crrs=crrs, slopes=slopes, lat=grid, dist=dist)


def _mj_slope(args):
    slope, crr = args
    pp = Proposal(crr=crr, slope_lat_deg=slope, rails=False)
    r = drive_shot(pp, pins=False, record=True, heading_kp=3.0)
    return slope, crr, r, pp


def part_c_mujoco():
    """MuJoCo (tilted gravity) vs the 2-D ODE started from the ball's state once it rolls."""
    jobs = [(s, c) for s in (0.0, 0.1, 0.2) for c in (0.002, 0.005)]
    with Pool(min(6, os.cpu_count())) as p:
        res = p.map(_mj_slope, jobs)
    out = []
    for slope, crr, r, pp in res:
        x_head = pp.lane_distance - pp.ball_d / 2 - 0.0605 * pp.pin_scale
        tr = np.array(r["traj"])
        i = int(np.argmin(np.abs(tr[:, 0] - (r["t_contact"] + 0.6))))
        t1, x1, y1, v1 = tr[i]
        ok, y_ode, *_ = roll_ode(v1, crr, 0.4, slope_lat_deg=slope, x_target=x_head - x1)
        out.append(dict(slope=slope, crr=crr, y_mujoco=r["y_at_head"], reached_mujoco=r["reached"],
                        v_roll=v1, y_ode=(None if y_ode is None else y_ode + y1),
                        traj=tr[::3, 1:3].tolist()))
    return out


# ------------------------------------------------------------------ D. motor
def top_speed(w0_scale, kp=None):
    pp = Proposal(rails=False, bumper=False)
    m, sp, rp = build(pp, ball_xy=(-1.0, 0.0), pins=False)
    d = mujoco.MjData(m)
    wheel = Motor(WHEEL.stall, WHEEL.w_noload * w0_scale, kp or WHEEL.kp)
    dl, dr = m.jnt_dofadr[m.joint("wheel_l_j").id], m.jnt_dofadr[m.joint("wheel_r_j").id]
    base = m.body("base").id
    xs = []
    for i in range(int(2.0 / m.opt.timestep)):
        ref = 0.22 / 0.033
        d.ctrl[0] = wheel.torque(ref, d.qvel[dl]); d.ctrl[1] = wheel.torque(ref, d.qvel[dr])
        mujoco.mj_step(m, d)
        xs.append(d.xpos[base][0])
    xs = np.array(xs)
    n = int(0.5 / m.opt.timestep)
    v = (xs[-1] - xs[-n]) / 0.5
    # time to 95% of final speed
    vel = np.gradient(xs, m.opt.timestep)
    t95 = float(np.argmax(vel > 0.95 * v) * m.opt.timestep)
    return v, t95


def part_d():
    rows = []
    for s in (0.85, 0.89, 0.93, 0.96, 1.0, 1.04, 1.07):
        v, t95 = top_speed(s)
        rows.append(dict(w0_scale=s, w_noload=WHEEL.w_noload * s, v_top=v, t95=t95))
    # datasheet anchors (XL430-W250-T e-manual): 57 rpm @ 11.1 V, 61 rpm @ 12.0 V (no load)
    anchors = {"11.1V": 57 * 2 * math.pi / 60, "12.0V": 61 * 2 * math.pi / 60,
               "12.6V (full, linear extrap.)": 61 * 2 * math.pi / 60 * 12.6 / 12.0}
    return dict(rows=rows, anchors_rad_s=anchors, anchors_v_noload=({k: v * 0.033 for k, v in anchors.items()}))


# ------------------------------------------------------------------ E. odometry
def part_e():
    from tb3_bowling.sim.robot_sim import SimRobot
    from tb3_bowling.sim.scene import RobotParams as RP, SceneParams as SP
    out = []
    for w in (0.6, 1.2, 2.84):
        sim = SimRobot(RP(camera_mode="cover"), SP(lane_distance=1.0), robot_xy=(-0.6, 0.0), robot_yaw=0.0,
                       ball_xy=(0.0, 0.3), render=False, odom_noise=0.0)
        th0 = sim.true_pose()[2]
        unwrapped_true, last = 0.0, th0
        sim.set_cmd_vel(0.0, w)
        for _ in range(int(2 * math.pi / w / 0.05)):
            sim.step(0.05)
            th = sim.true_pose()[2]
            unwrapped_true += math.atan2(math.sin(th - last), math.cos(th - last)); last = th
        sim.set_cmd_vel(0, 0)
        for _ in range(20):
            sim.step(0.05)
            th = sim.true_pose()[2]
            unwrapped_true += math.atan2(math.sin(th - last), math.cos(th - last)); last = th
        odom_yaw = sim.odom[2]
        true_yaw = math.atan2(math.sin(unwrapped_true), math.cos(unwrapped_true))
        out.append(dict(w_cmd=w, true_turn_deg=math.degrees(unwrapped_true),
                        odom_minus_true_deg=math.degrees(math.atan2(math.sin(odom_yaw - true_yaw), math.cos(odom_yaw - true_yaw))),
                        pos_err_cm=100 * float(np.hypot(*(np.array(sim.true_pose()[:2]) - np.array([-0.6, 0]) - sim.odom[:2])))))
        sim.close()
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["a", "b", "c", "cm", "d", "e"]
    path = os.path.join(OUT, "physics_checks.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    fns = dict(a=part_a, b=part_b, c=part_c, cm=part_c_mujoco, d=part_d, e=part_e)
    for k in which:
        r = fns[k]()
        res[k] = r
        print(k, json.dumps(r, default=float)[:1500])
        json.dump(res, open(path, "w"), default=float)
