"""MJCF builder for the TurtleBot3 bowling scene.

The robot is a hand conversion of the official ROBOTIS turtlebot3_burger.urdf
(collision boxes/cylinders + inertials; the STL meshes are visual-only and are
replaced by primitives). Wheel/motor limits are NOT in the URDF; they live in
`motors.py` and are calibrated against the Dynamixel XL430-W250 datasheet and
the TurtleBot3 Burger spec sheet (0.22 m/s, 2.84 rad/s).

Every number that is a guess rather than a datasheet value is tagged ASSUMPTION.
"""
from dataclasses import dataclass, field, asdict
import math

# --------------------------------------------------------------------------
# Scene parameters
# --------------------------------------------------------------------------
@dataclass
class SceneParams:
    # Rendering: "basic" (flat checker floor, one light: the original study) or
    # "realistic" (wood floor texture, room walls, pin neck bands, several
    # randomisable lights). Physics is identical in both.
    visual: str = "basic"
    visual_seed: int = 0                # varies floor texture, light placement, tints
    # Ball. ASSUMPTION: toy plastic bowling ball, not a 6 kg regulation ball
    # (a TurtleBot3 cannot meaningfully move a regulation ball).
    ball_radius: float = 0.050          # m (10 cm ball)
    ball_mass: float = 0.25             # kg
    ball_friction: float = 0.30         # sliding, vs. lane
    ball_roll_friction: float = 1.0e-4  # m, rolling-resistance length (~Crr*r)

    # Pins: regulation geometry (15 in tall, 12 in spacing) scaled by pin_scale.
    # ASSUMPTION: pin_scale 0.5 -> 19 cm toy pins, hollow plastic ~60 g.
    pin_scale: float = 0.5
    pin_mass: float = 0.060
    pin_friction: float = 0.30
    lane_distance: float = 2.0          # m, robot centre to head pin. ASSUMPTION

    floor_friction: float = 0.30        # lane surface (wheels override via max rule)
    # Contact damping ratio for hard plastic impacts (ball, pins, bat, kicker).
    # 0.2 gives a coefficient of restitution of ~0.6 (calibrated with a drop
    # test, see README). ASSUMPTION: e ~ 0.6 for PLA/ABS on a plastic ball.
    impact_dampratio: float = 0.20


@dataclass
class RobotParams:
    # From turtlebot3_burger.urdf
    base_mass: float = 0.8257
    base_izz: float = 2.006e-3
    wheel_mass: float = 0.0285
    wheel_radius: float = 0.033
    wheel_track: float = 0.160          # 2 * 0.080
    lds_mass: float = 0.114
    wheel_friction: float = 0.9         # rubber tyre on hard floor. ASSUMPTION
    # Reflected rotor inertia of XL430 (258.5:1). ASSUMPTION (~1e-7 kgm^2 rotor)
    wheel_armature: float = 0.005

    # Pi camera on the front face. ASSUMPTION: position on a Burger.
    camera_mode: str = "exposed"        # exposed | cover | raised
    cover_mass: float = 0.015           # thin PETG/acrylic shell
    # Positive = tilted DOWN. Staff-measured real mount (Lab 4): 8.12 deg UP, roll -0.17 deg
    # (roll not modelled). The real mount can tilt further up but not down.
    cam_pitch_deg: float = -8.12

    # Attachment
    attachment: str = "none"            # none | bat | pendulum
    bat_length: float = 0.25            # m from wheel-axis centre to tip
    bat_mass: float = 0.060             # kg (PLA/wood stick)
    # Blade placement. Defaults keep the old 25 cm stick; the printed cad/bat bat is
    # bat_length 0.35, bat_root 0.094, bat_face_x 0.010, bat_z 0.012-0.052, ~0.146 kg.
    bat_root: float = 0.06              # m, inner end of the blade from the axle centre
    bat_face_x: float = 0.010           # m, strike (+x) face ahead of the axle line
    bat_z: tuple | None = None          # (bottom, top) of the blade above the floor; None = ball-centre +-2 cm
    pend_arm_len: float = 0.10          # m, hinge to ball-centre height
    pend_arm_mass: float = 0.010        # kg, the stick
    pend_head_mass: float = 0.020       # kg, the striking head
    pend_spring_k: float = 0.0          # Nm/rad (0 = plain servo)
    pend_spring_ref: float = -0.6       # rad


def _pin_xml(name, x, y, s, mass, fr):
    # Regulation pin: 15" tall, belly 4.766" dia at 4.5", base 2.03", head 2.5".
    h = 0.381 * s
    rb = 0.0258 * s * 1.25  # base radius, slightly widened (toy pins) ASSUMPTION
    rbel = 0.0605 * s
    zbel = 0.114 * s
    rneck = 0.0225 * s
    rhead = 0.032 * s
    zhead = h - rhead
    com = 0.4 * h
    ixx = mass * (3 * (0.6 * rbel) ** 2 + h ** 2) / 12
    izz = mass * (0.6 * rbel) ** 2 / 2
    return f"""
    <body name="{name}" pos="{x:.4f} {y:.4f} 0">
      <freejoint name="{name}_j"/>
      <inertial pos="0 0 {com:.4f}" mass="{mass}" diaginertia="{ixx:.3e} {ixx:.3e} {izz:.3e}"/>
      <geom class="pin" type="cylinder" size="{rb:.4f} {0.02*s:.4f}" pos="0 0 {0.02*s:.4f}" friction="{fr} 0.005 0.0001"/>
      <geom class="pin" type="ellipsoid" size="{rbel:.4f} {rbel:.4f} {zbel*0.95:.4f}" pos="0 0 {zbel+0.01*s:.4f}" friction="{fr} 0.005 0.0001"/>
      <geom class="pin" type="capsule" size="{rneck:.4f}" fromto="0 0 {zbel*1.6:.4f} 0 0 {zhead:.4f}" friction="{fr} 0.005 0.0001"/>
      <geom class="pin" type="sphere" size="{rhead:.4f}" pos="0 0 {zhead:.4f}" friction="{fr} 0.005 0.0001"/>
      <geom type="cylinder" size="{rneck*1.06:.4f} {0.012*s:.4f}" pos="0 0 {zbel*1.95:.4f}" rgba="0.75 0.08 0.08 1" contype="0" conaffinity="0" mass="0"/><!--band-->
    </body>"""


def wood_texture(seed: int, path: str, size=512):
    """Procedural light-wood plank floor (lab/gym floor look), written as PNG."""
    import numpy as np, zlib, struct
    rng = np.random.default_rng(seed)
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    plank_w = size // 6
    plank = (xx // plank_w).astype(int)
    base = np.array([0.80, 0.66, 0.47]) * rng.uniform(0.9, 1.08)
    img = np.zeros((h, w, 3))
    for k in range(plank.max() + 1):
        m = plank == k
        tone = rng.uniform(0.86, 1.08)
        ph, fr = rng.uniform(0, 6.28), rng.uniform(0.03, 0.08)
        grain = 0.05 * np.sin(fr * yy + 3 * np.sin(0.011 * xx + ph) + ph) + 0.03 * np.sin(0.4 * xx + ph)
        img[m] = (base * tone)[None, :] * (1 + grain[m])[:, None]
        # plank end joints
        off = rng.integers(0, h)
        img[m & (((yy + off) % (h // 2)) < 2)] *= 0.75
    img[(xx % plank_w) < 2] *= 0.7
    img += rng.normal(0, 0.015, img.shape)
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    raw = b"".join(b"\x00" + img[i].tobytes() for i in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def _visuals(sp: SceneParams):
    if sp.visual != "realistic":
        return dict(
            assets='<texture name="grid" type="2d" builtin="checker" rgb1="0.75 0.6 0.4" rgb2="0.7 0.55 0.35" width="300" height="300"/>'
                   '<material name="lane" texture="grid" texrepeat="8 8"/>',
            lights='<light pos="0.5 -1.0 2.5" dir="0 0.35 -1" directional="true" diffuse="0.6 0.6 0.6"/>',
            room="", headlight='<headlight ambient="0.35 0.35 0.35" diffuse="0.4 0.4 0.4"/>')
    import os, tempfile
    import numpy as np
    rng = np.random.default_rng(sp.visual_seed)
    tex = os.path.join(tempfile.gettempdir(), f"tb3_bowling_wood_{sp.visual_seed % 8}.png")
    if not os.path.exists(tex):
        wood_texture(sp.visual_seed % 8, tex)
    gain = rng.uniform(0.7, 1.15)              # room brightness
    warm = rng.uniform(-0.06, 0.06)            # colour temperature
    lights = []
    for i in range(3):                         # ceiling panels
        x, y = -1.0 + 1.3 * i + rng.uniform(-0.3, 0.3), rng.uniform(-0.8, 0.8)
        d = 0.32 * gain
        lights.append(f'<light pos="{x:.2f} {y:.2f} 2.6" dir="0 0 -1" diffuse="{d+warm:.3f} {d:.3f} {d-warm:.3f}" '
                      f'specular="0.1 0.1 0.1" attenuation="1 0.05 0.02" cutoff="70" exponent="2" castshadow="{"true" if i == 1 else "false"}"/>')
    wall = rng.uniform(0.6, 0.85, 3)
    wall = wall * 0.5 + wall.mean() * 0.5
    room = (f'<geom name="wall_back" type="box" size="0.02 2.0 0.6" pos="3.0 0 0.6" rgba="{wall[0]:.2f} {wall[1]:.2f} {wall[2]:.2f} 1" contype="0" conaffinity="0"/>'
            f'<geom name="wall_l" type="box" size="4.0 0.02 0.6" pos="0 1.8 0.6" rgba="{wall[0]*0.95:.2f} {wall[1]*0.95:.2f} {wall[2]*0.95:.2f} 1" contype="0" conaffinity="0"/>'
            f'<geom name="wall_r" type="box" size="4.0 0.02 0.6" pos="0 -1.8 0.6" rgba="{wall[0]*0.9:.2f} {wall[1]*0.9:.2f} {wall[2]*0.9:.2f} 1" contype="0" conaffinity="0"/>'
            f'<geom name="baseboard" type="box" size="0.03 2.0 0.04" pos="2.97 0 0.04" rgba="0.25 0.25 0.27 1" contype="0" conaffinity="0"/>')
    amb = 0.25 * gain
    return dict(
        assets=f'<texture name="wood" type="2d" file="{tex}"/>'
               f'<material name="lane" texture="wood" texrepeat="12 5" specular="0.25" shininess="0.35" reflectance="0.04"/>',
        lights="".join(lights), room=room,
        headlight=f'<headlight ambient="{amb:.3f} {amb:.3f} {amb:.3f}" diffuse="0.15 0.15 0.15" specular="0 0 0"/>')


def pin_positions(sp: SceneParams):
    p = 0.3048 * sp.pin_scale
    out = []
    for row in range(4):
        for j in range(row + 1):
            out.append((sp.lane_distance + row * p * math.sqrt(3) / 2,
                        (-row / 2 + j) * p))
    return out


def build_xml(rp: RobotParams, sp: SceneParams, ball_xy=(0.3, 0.0),
              robot_yaw=0.0, robot_xy=(0.0, 0.0)) -> str:
    r = rp.wheel_radius
    half_track = rp.wheel_track / 2
    # base_link origin sits at wheel-axle height in the URDF (base_footprint +
    # 0.010 m, wheels at +0.023) -> axle at z = r
    base_z = r

    # ---- camera / cover geoms (in base frame, base origin at axle centre)
    if rp.camera_mode == "raised":
        cam_pos = (0.040, 0.0, 0.200 - base_z)   # on a mast above ball height
    else:
        cam_pos = (0.045, 0.0, 0.095 - base_z)   # Pi cam on front plate
    cam = (f'<geom name="camera" type="box" size="0.006 0.013 0.013" '
           f'pos="{cam_pos[0]} {cam_pos[1]} {cam_pos[2]:.3f}" mass="0.003" rgba="0.1 0.6 0.1 1"/>')
    # Onboard camera (Raspberry Pi Camera v2: 62.2 x 48.8 deg FOV, 640x480 used).
    # Looks along robot +x, pitched down cam_pitch_deg (negative = up; real robot -8.12).
    th = math.radians(rp.cam_pitch_deg)
    cam += (f'<camera name="robot_cam" pos="{cam_pos[0]+0.0065:.4f} 0 {cam_pos[2]:.4f}" fovy="48.8" '
            f'xyaxes="0 -1 0 {math.sin(th):.5f} 0 {math.cos(th):.5f}"/>')
    # Depth camera (RealSense D435-like: 58 deg vertical depth FOV), same mount.
    # ASSUMPTION: the team adds a depth camera; a stock Burger has none.
    cam += (f'<camera name="depth_cam" pos="{cam_pos[0]+0.0065:.4f} 0 {cam_pos[2]:.4f}" fovy="58" '
            f'xyaxes="0 -1 0 {math.sin(th):.5f} 0 {math.cos(th):.5f}"/>')
    cover = ""
    if rp.camera_mode in ("cover", "raised"):
        cover = (f'<geom name="cam_cover" type="box" size="0.004 0.030 0.030" '
                 f'pos="{cam_pos[0]+0.016} 0 {cam_pos[2]:.3f}" mass="{rp.cover_mass}" '
                 f'rgba="0.8 0.9 1 0.4"/>')
    if rp.camera_mode == "raised":
        cover += (f'<geom name="mast" type="cylinder" size="0.005 {(cam_pos[2]-0.12)/2:.3f}" '
                  f'pos="0.040 0 {0.12+(cam_pos[2]-0.12)/2:.3f}" mass="0.01" contype="0" conaffinity="0"/>')

    # ---- attachments
    attach = ""
    attach_act = ""
    if rp.attachment == "bat":
        # Stick out of the robot's -y side, centred at ball-centre height.
        r0 = rp.bat_root
        L = rp.bat_length
        z0, z1 = rp.bat_z if rp.bat_z else (sp.ball_radius - 0.020, sp.ball_radius + 0.020)
        zc, hz = (z0 + z1) / 2 - base_z, (z1 - z0) / 2
        attach = (f'<geom name="bat" type="box" size="0.010 {(L-r0)/2:.4f} {hz:.4f}" '
                  f'pos="{rp.bat_face_x - 0.010:.4f} {-(r0+(L-r0)/2):.4f} {zc:.4f}" mass="{rp.bat_mass}" '
                  f'friction="0.4 0.005 0.0001" rgba="0.7 0.5 0.2 1"/>')
    elif rp.attachment == "pendulum":
        hz = sp.ball_radius + rp.pend_arm_len - base_z
        la = rp.pend_arm_len
        spring = ""
        if rp.pend_spring_k > 0:
            spring = f'stiffness="{rp.pend_spring_k}" springref="{rp.pend_spring_ref}"'
        attach = f"""
        <geom name="bracket" type="box" size="0.03 0.02 0.005" pos="0.07 0 {hz+0.01:.4f}" mass="0.02" contype="0" conaffinity="0"/>
        <body name="kicker" pos="0.095 0 {hz:.4f}">
          <joint name="kick" type="hinge" axis="0 1 0" range="-2.2 2.2" armature="2e-5" damping="1e-4" {spring}/>
          <geom name="kick_arm" type="box" size="0.004 0.006 {la/2:.4f}" pos="0 0 {-la/2:.4f}" mass="{rp.pend_arm_mass:.4f}" contype="0" conaffinity="0" rgba="0.9 0.2 0.2 1"/>
          <geom name="kick_head" type="box" size="0.008 0.030 0.020" pos="0 0 {-la:.4f}" mass="{rp.pend_head_mass:.4f}" friction="0.4 0.005 0.0001" rgba="0.9 0.2 0.2 1"/>
        </body>"""
        attach_act = '<motor name="kick_m" joint="kick" gear="1"/>'

    lds_dz = 0.172 + 0.010 - 0.0065 - base_z - 0.010  # scan joint offset
    pins = "".join(_pin_xml(f"pin{i}", x, y, sp.pin_scale, sp.pin_mass, sp.pin_friction)
                   for i, (x, y) in enumerate(pin_positions(sp)))

    q = (math.cos(robot_yaw / 2), 0, 0, math.sin(robot_yaw / 2))
    bx, by = ball_xy
    vis = _visuals(sp)
    if sp.visual == "realistic":
        pins = pins.replace("<!--band-->", "")
    else:
        pins = "\n".join(l for l in pins.split("\n") if "<!--band-->" not in l)
    return f"""
<mujoco model="turtlebot3_bowling">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.0005" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default>
    <geom solref="0.004 {sp.impact_dampratio:.3f}" solimp="0.95 0.99 0.001"/>
    <default class="robot"><geom friction="0.3 0.005 0.0001" rgba="0.3 0.3 0.3 1"/></default>
    <default class="pin"><geom rgba="0.95 0.95 0.95 1"/></default>
  </default>
  <visual><global offwidth="1920" offheight="1080"/><quality shadowsize="8192" offsamples="8"/>{vis["headlight"]}</visual>
  <asset>
    {vis["assets"]}
  </asset>
  <worldbody>
    {vis["lights"]}
    {vis["room"]}
    <geom name="floor" solref="0.004 1" type="plane" size="5 2 0.1" material="lane" friction="{sp.floor_friction} 0.005 0.0001"/>
    <camera name="overview" pos="-0.6 -1.2 1.0" xyaxes="0.9 -0.45 0 0.25 0.5 0.83"/>

    <body name="base" childclass="robot" pos="{robot_xy[0]} {robot_xy[1]} {base_z}" quat="{q[0]:.6f} 0 0 {q[3]:.6f}">
      <freejoint name="base_j"/>
      <!-- URDF base_link inertial; COM moved to chassis centre (x=-0.032) so the
           rear caster carries load (URDF puts it on the axle: ASSUMPTION) -->
      <!-- base mass carried by an invisible non-colliding box so that geom masses
           of the bat / camera / cover are added to the body inertia -->
      <geom name="base_mass" type="box" size="0.070 0.070 0.040" pos="-0.032 0 0.007" mass="{rp.base_mass}" contype="0" conaffinity="0" group="3"/>
      <geom name="chassis" type="box" size="0.070 0.070 0.0715" pos="-0.032 0 {0.070+0.010-base_z+0.0015:.4f}" mass="0" />
      <geom name="lds" type="cylinder" size="0.055 0.0158" pos="-0.017 0 {lds_dz+0.010:.4f}" mass="{rp.lds_mass}"/>
      <geom name="caster" solref="0.004 1" type="sphere" size="0.006" pos="-0.081 0 {0.006-base_z:.4f}" mass="0.005" friction="0.01 0.001 0.0001" condim="1"/>
      {cam}
      {cover}
      {attach}
      <body name="wheel_l" pos="0 {half_track} 0" quat="0.7071 -0.7071 0 0">
        <joint name="wheel_l_j" type="hinge" axis="0 0 1" armature="{rp.wheel_armature}" damping="0.002"/>
        <geom name="wheel_l" type="cylinder" size="{r} 0.009" mass="{rp.wheel_mass}" friction="{rp.wheel_friction} 0.005 0.0001" condim="6" solref="0.004 1" rgba="0.1 0.1 0.1 1"/>
      </body>
      <body name="wheel_r" pos="0 {-half_track} 0" quat="0.7071 -0.7071 0 0">
        <joint name="wheel_r_j" type="hinge" axis="0 0 1" armature="{rp.wheel_armature}" damping="0.002"/>
        <geom name="wheel_r" type="cylinder" size="{r} 0.009" mass="{rp.wheel_mass}" friction="{rp.wheel_friction} 0.005 0.0001" condim="6" solref="0.004 1" rgba="0.1 0.1 0.1 1"/>
      </body>
    </body>

    <body name="ball" pos="{bx:.4f} {by:.4f} {sp.ball_radius}">
      <freejoint name="ball_j"/>
      <geom name="ball" type="sphere" size="{sp.ball_radius}" mass="{sp.ball_mass}"
            friction="{sp.ball_friction} 0.005 {sp.ball_roll_friction}" condim="6" rgba="0.1 0.2 0.8 1"/>
    </body>
    {pins}
  </worldbody>
  <contact>
    <exclude body1="base" body2="wheel_l"/>
    <exclude body1="base" body2="wheel_r"/>
    {'<exclude body1="base" body2="kicker"/>' if rp.attachment == "pendulum" else ""}
  </contact>
  <actuator>
    <motor name="wheel_l_m" joint="wheel_l_j" gear="1"/>
    <motor name="wheel_r_m" joint="wheel_r_j" gear="1"/>
    {attach_act}
  </actuator>
</mujoco>
"""
