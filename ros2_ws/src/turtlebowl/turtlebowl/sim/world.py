"""World model for the TurtleBowl sim.

TurtleBot3 Burger (dimensions from turtlebot3_description/urdf/turtlebot3_burger.urdf)
+ a U-shaped ball pusher + a low USB webcam, on dark striped carpet tiles, with a
ball and a 10-pin rack placed somewhere in a 2 x 2 m open patch of a room.

Every number that a real measurement should replace is tagged UNMEASURED, with
where the guess came from.

Frames: world z up. Robot body origin = wheel axle centre (z = wheel radius), x
forward, y left, like the URDF base_link shifted down 1 cm. Positions given "in
footprint" are relative to the floor point under the axle (ROS base_footprint).
"""
from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field, replace

import numpy as np

WHEEL_R = 0.033          # URDF
HALF_TRACK = 0.080       # URDF
SCAN_Z = 0.182           # base_footprint -> base_scan (0.010 + 0.172), URDF
SCAN_X = -0.032


# ----------------------------------------------------------------------------- specs
@dataclass(frozen=True)
class BallSpec:
    name: str
    radius: float
    mass: float
    shell: bool                  # hollow -> I = 2/3 m r^2
    crr_range: tuple             # rolling-resistance coefficient on the carpet (sampled per episode)
    rgba: tuple
    note: str = ""


BALLS = {
    # Regulation pool ball, 2 1/4" (57.2 mm), ~6 oz. A solid colour (e.g. #5 orange)
    # stands out on dark carpet and is not white like the pins.
    # Crr: Brearley & de Mestre (ANZIAM J.) measured a billiard ball on loop-pile carpet:
    # dv/dt = -a - b v + c v^2 with a = 0.344 m/s^2 -> Crr_eff = a (1+2/5)/g = 0.049 at our
    # speeds. Cory 105 carpet UNMEASURED -> range.
    "billiard": BallSpec("billiard", 0.0286, 0.168, False, (0.035, 0.065), (1.0, 0.42, 0.05, 1.0),
                         "2 1/4in pool ball, 168 g, solid orange"),
    # The ball that comes with a mini toy bowling set (STOBOK-type listing: 2.76in = 70 mm
    # balls, whole 12-piece set 4.6 oz -> ~10-12 g per piece). Mass and Crr UNMEASURED.
    "toy70": BallSpec("toy70", 0.035, 0.012, True, (0.015, 0.06), (0.10, 0.30, 0.90, 1.0),
                      "70 mm hollow plastic toy ball, ~12 g (blue: not the pin-band red)"),
    # Street/dek hockey ball: hollow hard plastic, usually orange, 65-67 mm and 50-70 g
    # depending on the make. For the bat it knocks down the most pins in sim: wide, and
    # light enough to leave the bat at ~0.95 m/s. Mass and Crr UNMEASURED.
    "hockey65": BallSpec("hockey65", 0.0325, 0.050, True, (0.03, 0.065), (1.0, 0.42, 0.05, 1.0),
                         "65 mm orange street hockey ball, ~50 g"),
    # The user's real ball: a blue plastic wiffle ball (thin perforated shell), 2.8 in = 71.12 mm across (measured),
    # about half a tennis ball's mass: 28 g (estimate, weigh it). Modelled as a closed hollow shell; the holes do
    # not matter to the camera (tests/test_deploy_tools.py) but may make the roll and the bat's hit less clean.
    "blue71": BallSpec("blue71", 0.03556, 0.028, True, (0.03, 0.07), (0.10, 0.30, 0.90, 1.0),
                       "71 mm (2.8 in) blue plastic wiffle ball, ~28 g (estimated)"),
}


@dataclass(frozen=True)
class PinSpec:
    name: str
    kind: str                    # toy | tube | marker
    height: float
    width: float                 # widest diameter (what the camera sees)
    mass: float
    rgba: tuple
    spacing: float               # centre-to-centre in the rack
    note: str = ""
    base_r: float = 0.0135       # radius of the flat foot (toy kind)
    friction: float = 0.6        # pin foot on carpet. UNMEASURED
    # A coloured band (toy pins' neck stripe, or a strip of tape on DIY pins). The camera
    # finds pins by this band: white pins vanish against white walls from 4.5 cm up.
    band_z: float = 0.100        # band centre height
    band_h: float = 0.008
    band_rgba: tuple = (0.85, 0.10, 0.10, 1.0)
    cap_mass: float = 0.0        # topheavy kind: mass of the solid cap (included in `mass`)
    cap_z: float = 0.0           # ... and the height of the cap's centre of mass
    band_d: float = 0.0          # diameter of the coloured mark, if it is not the pin's own width


PINS = {
    # Mini toy bowling set pins (STOBOK / Toddmomy listings: 5.9-6.3 in tall, ~4 cm wide,
    # ~11 g each from the set weight). Shape is a generic pin. UNMEASURED.
    "toy15": PinSpec("toy15", "toy", 0.15, 0.040, 0.011, (0.96, 0.96, 0.95, 1.0), 0.10,
                     "15 cm hollow plastic toy pin, ~11 g"),
    # DIY: a toilet-paper tube (10 cm x 4.5 cm, ~5 g). Free, and tips over easily.
    "tube10": PinSpec("tube10", "tube", 0.10, 0.045, 0.005, (0.93, 0.92, 0.88, 1.0), 0.08,
                      "paper tube 10 x 4.5 cm, ~5 g, red tape band", band_z=0.08, band_h=0.012),
    # Same toy pin with a narrower foot (some toy pins have ~2 cm feet). UNMEASURED.
    "toy15_slim": PinSpec("toy15_slim", "toy", 0.15, 0.040, 0.011, (0.96, 0.96, 0.95, 1.0), 0.10,
                          "toy pin with a 1.8 cm foot", base_r=0.009),
    # DIY: a sheet of printer paper rolled into a 2.5 cm x 15 cm tube (~3 g).
    "paper15": PinSpec("paper15", "tube", 0.15, 0.025, 0.003, (0.97, 0.97, 0.97, 1.0), 0.08,
                       "rolled-paper tube 15 x 2.5 cm, ~3 g, red tape band", band_z=0.11, band_h=0.012),
    # Dry-erase marker standing on its flat butt end, cap up (Expo-style chisel marker,
    # ~13 cm x 1.7 cm barrel, ~12 g; reseller listings, UNMEASURED). Red markers: the red
    # cap is the band the camera looks for, so no tape needed.
    "marker": PinSpec("marker", "marker", 0.130, 0.017, 0.012, (0.86, 0.87, 0.88, 1.0), 0.08,
                      "dry-erase marker, cap up, 13 x 1.7 cm, ~12 g", friction=0.5,
                      band_z=0.1075, band_h=0.045),
    # The printed pin in cad/pins: a thin white shell that widens from a narrow foot to the
    # top, closed by a solid red plug with a narrow knob on it. The plug is the weight that
    # makes the pin top-heavy; the knob (band_d wide, band_h tall) is the mark the camera
    # looks for. `width` is the diameter at the top, `base_r` the foot radius. Numbers from
    # cad/pins/out/pin_spec.json (PLA); weigh a printed one.
    "print95": PinSpec("print95", "topheavy", 0.095, 0.030, 0.0105, (0.96, 0.96, 0.95, 1.0), 0.076,
                       "printed top-heavy pin, 95 mm, 10.5 g, red knob", base_r=0.010, friction=0.6,
                       band_z=0.089, band_h=0.012, cap_mass=0.0062, cap_z=0.0822, band_d=0.014),
}


def scaled_pin(base: PinSpec, k: float, name: str, rgba=None, note: str = "") -> PinSpec:
    """The printed pin scaled by k in all three directions: lengths x k, masses x k^3."""
    return replace(base, name=name, height=base.height * k, width=base.width * k, mass=base.mass * k ** 3,
                   spacing=base.spacing * k, base_r=base.base_r * k, band_z=base.band_z * k, band_h=base.band_h * k,
                   cap_mass=base.cap_mass * k ** 3, cap_z=base.cap_z * k, band_d=base.band_d * k,
                   rgba=rgba or base.rgba, note=note)


# The user's real pins: the printed pin at 68.5 % (65.1 mm, 3.4 g, red knob 9.6 mm), white body with a red knob,
# (a variant with a red knob on a white body is `print685`), or all red with no knob (`print685_red`, the real ones). Rack spacing 0.685 x 76 mm = 52 mm.
PIN_SCALE = 0.685
PINS["print685"] = scaled_pin(PINS["print95"], PIN_SCALE, "print685",
                              note="printed top-heavy pin scaled to 68.5 % (65 mm, 3.4 g), red knob")
# The user's pins have NO knob: a plain red pin (the cap is the same width as the top of the body).
PINS["print685_red"] = replace(scaled_pin(PINS["print95"], PIN_SCALE, "print685_red", rgba=(0.85, 0.10, 0.10, 1.0),
                                          note="68.5 % printed pin, red all over, no knob"), band_d=0.0)


@dataclass(frozen=True)
class MountSpec:
    """Camera + U pusher arrangement. cam_* in footprint; u_y = U centre line."""
    name: str
    cam_x: float = 0.044
    cam_y: float = 0.0
    cam_z: float = 0.045         # UNMEASURED: user's guess 4-5 cm
    cam_pitch_up_deg: float = 8.12   # Lab 4 staff value for the current mount; may differ when re-mounted
    cam_roll_deg: float = -0.17
    u_y: float = 0.0
    note: str = ""
    tool: str = "u"              # u: the U pusher on the box-model robot; bat: ROBOTIS mesh robot + printed
                                 # bat; sidecar: mesh robot + a U beside the LEFT wheel (the bat is on the right)


MOUNTS = {
    "center_low": MountSpec("center_low", note="camera centred at 4.5 cm, U centred in front of it"),
    "side_u": MountSpec("side_u", u_y=0.045, note="camera centred at 4.5 cm, U shifted 4.5 cm to the left"),
    "side_cam": MountSpec("side_cam", cam_y=-0.060, note="U centred, camera 6 cm to the right at 4.5 cm"),
    "high_cam": MountSpec("high_cam", cam_z=0.100, note="U centred, camera centred at 10 cm looking over the ball"),
    "bat": MountSpec("bat", tool="bat", note="camera centred at 4.5 cm, printed 35 cm bat on the right side (cad/bat)"),
    # A side carriage: the U sits beside the LEFT wheel (cad/u), open to the front, with the ball's
    # centre on the axle line. Nothing is in front of the camera.
    "sidecar_u": MountSpec("sidecar_u", tool="sidecar", note="camera centred at 4.5 cm, U beside the left wheel (cad/u)"),
}


@dataclass(frozen=True)
class CameraSpec:
    """The real webcam. fx/fy from the Lab 6 calibration (664/663 px at 640x480);
    principal point and distortion of that calibration are ill-conditioned (see
    audit/REPORT.md), so the sim's 'true' lens uses a centred principal point and
    mild barrel distortion. UNMEASURED."""
    width: int = 640
    height: int = 480
    fx: float = 663.5
    fy: float = 663.5
    cx: float = 320.0
    cy: float = 240.0
    dist: tuple = (-0.06, 0.08, 0.0, 0.0, 0.0)
    fps: float = 15.0            # usb_cam asks for 30; over Wi-Fi we expect less. UNMEASURED

    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


@dataclass
class Layout:
    robot_xy: tuple = (0.3, 0.0)
    robot_yaw: float = 0.0
    ball_xy: tuple = (0.8, 0.2)
    head_xy: tuple = (1.5, 0.0)       # head (front) pin
    rack_yaw: float = 0.0             # direction from the head pin into the rack


@dataclass
class WorldSpec:
    ball: BallSpec = BALLS["billiard"]
    pins: PinSpec = PINS["toy15"]
    mount: MountSpec = MOUNTS["side_u"]
    camera: CameraSpec = field(default_factory=CameraSpec)
    layout: Layout = field(default_factory=Layout)
    crr: float = 0.049
    carpet_seed: int = 0
    light_gain: float = 1.0
    robot_mass: float = 1.0           # Burger spec ~1 kg
    u_mass: float = 0.030             # 3D-printed U. UNMEASURED
    wheel_friction: float = 1.0       # rubber on carpet
    timestep: float = 0.001
    bat: object = None                # tb3_model.BatSpec for the bat mount (None: its defaults)
    slope: tuple = (0.0, 0.0)         # floor tilt in rad: downhill toward +x, +y. UNMEASURED


# ----------------------------------------------------------------------------- layout
ARENA = ((0.0, 2.0), (-1.0, 1.0))   # x, y range of the open 2 x 2 m patch


def rack_positions(head_xy, rack_yaw, spacing):
    c, s = math.cos(rack_yaw), math.sin(rack_yaw)
    out = []
    for row in range(4):
        for j in range(row + 1):
            dx, dy = row * spacing * math.sqrt(3) / 2, (-row / 2 + j) * spacing
            out.append((head_xy[0] + c * dx - s * dy, head_xy[1] + s * dx + c * dy))
    return out


def sample_layout(rng: np.random.Generator) -> Layout:
    """Rack in the far part of the patch, opening roughly toward -x; robot and ball
    anywhere else. Rejection-sampled so nothing overlaps."""
    for _ in range(1000):
        head = (rng.uniform(1.25, 1.55), rng.uniform(-0.55, 0.55))
        rack_yaw = rng.uniform(-0.6, 0.6)
        rob = (rng.uniform(0.15, 0.85), rng.uniform(-0.8, 0.8))
        ball = (rng.uniform(0.2, 1.05), rng.uniform(-0.85, 0.85))
        if math.dist(rob, ball) < 0.35 or math.dist(ball, head) < 0.45 or math.dist(rob, head) < 0.6:
            continue
        return Layout(rob, rng.uniform(-math.pi, math.pi), ball, head, rack_yaw)
    raise RuntimeError("layout sampling failed")


def sample_ball_xy(rng, head_xy, robot_xy):
    """Where the 'referee' (a person, in real life) puts the ball for ball 2."""
    for _ in range(1000):
        b = (rng.uniform(0.2, 1.05), rng.uniform(-0.85, 0.85))
        if math.dist(b, head_xy) > 0.45 and math.dist(b, robot_xy) > 0.35:
            return b
    return (0.5, 0.0)


# ----------------------------------------------------------------------------- carpet texture
def carpet_texture(seed: int, path: str, px_per_tile=256, tiles=4):
    """Dark commercial carpet tiles with a stripe pattern; alternate tiles turned 90 deg
    ('quarter-turn' install). Colours randomised around charcoal. UNMEASURED: from the
    user's description 'dark with striped patterns in squares'."""
    import cv2
    rng = np.random.default_rng(seed)
    base = np.array([38, 40, 46], float) * rng.uniform(0.75, 1.25) + rng.uniform(-6, 6, 3)
    stripe = base * rng.uniform(1.25, 1.7)
    period = int(rng.integers(10, 22))
    duty = rng.uniform(0.25, 0.5)
    n = px_per_tile * tiles
    img = np.zeros((n, n, 3), float)
    yy, xx = np.mgrid[0:px_per_tile, 0:px_per_tile]
    for ti in range(tiles):
        for tj in range(tiles):
            coord = xx if (ti + tj) % 2 == 0 else yy
            m = ((coord % period) < duty * period).astype(float)
            m = cv2.GaussianBlur(m, (0, 0), 1.0)
            tile = base[None, None, :] * (1 - m[..., None]) + stripe[None, None, :] * m[..., None]
            tile *= rng.uniform(0.95, 1.05)
            img[ti * px_per_tile:(ti + 1) * px_per_tile, tj * px_per_tile:(tj + 1) * px_per_tile] = tile
    img += rng.normal(0, 7, img.shape)                    # fibre noise
    img += cv2.GaussianBlur(rng.normal(0, 10, (n, n)), (0, 0), 6)[..., None]
    img[::px_per_tile, :] *= 0.7                            # tile seams
    img[:, ::px_per_tile] *= 0.7
    cv2.imwrite(path, np.clip(img, 0, 255).astype(np.uint8)[..., ::-1])


# ----------------------------------------------------------------------------- MJCF
def _pin_xml(name, x, y, p: PinSpec):
    if p.kind == "marker":
        r, H = p.width / 2, p.height
        zc = p.band_z - p.band_h / 2              # where the cap starts
        c = p.band_rgba
        return (f'<body name="{name}" pos="{x:.4f} {y:.4f} 0.0005"><freejoint/>'
                f'<geom class="pin" type="cylinder" size="{r:.4f} {zc/2:.4f}" pos="0 0 {zc/2:.4f}" '
                f'mass="{p.mass*0.75:.5f}" friction="{p.friction} 0.005 0.0001"/>'
                f'<geom class="pin" type="cylinder" size="{r+0.0006:.4f} {(H-zc)/2:.4f}" pos="0 0 {(zc+H)/2:.4f}" '
                f'mass="{p.mass*0.25:.5f}" rgba="{c[0]} {c[1]} {c[2]} 1"/></body>')
    if p.kind == "tube":
        r = p.width / 2
        band = (f'<geom type="cylinder" size="{r+0.0003:.4f} {p.band_h/2:.4f}" pos="0 0 {p.band_z - p.height/2:.4f}" '
                f'rgba="{p.band_rgba[0]} {p.band_rgba[1]} {p.band_rgba[2]} 1" contype="0" conaffinity="0" mass="0"/>')
        return (f'<body name="{name}" pos="{x:.4f} {y:.4f} {p.height/2 + 0.0005:.4f}">'
                f'<freejoint/><geom class="pin" type="cylinder" size="{r:.4f} {p.height/2:.4f}" '
                f'mass="{p.mass}" shellinertia="true" friction="{p.friction} 0.005 0.0001"/>{band}</body>')
    if p.kind == "topheavy":
        return _topheavy_pin_xml(name, x, y, p)
    H, m = p.height, p.mass
    s = H / 0.15
    parts = [  # (geom xml without class/mass, mass fraction)
        (f'type="cylinder" size="{p.base_r*s:.4f} {0.01*s:.4f}" pos="0 0 {0.01*s:.4f}" friction="{p.friction} 0.005 0.0001"', 0.18),
        (f'type="ellipsoid" size="{p.width/2:.4f} {p.width/2:.4f} {0.042*s:.4f}" pos="0 0 {0.052*s:.4f}"', 0.55),
        (f'type="cylinder" size="{0.0095*s:.4f} {0.014*s:.4f}" pos="0 0 {0.102*s:.4f}"', 0.09),
        (f'type="sphere" size="{0.013*s:.4f}" pos="0 0 {(0.15-0.013)*s:.4f}"', 0.18),
    ]
    g = "".join(f'<geom class="pin" {a} mass="{m*f:.5f}"/>' for a, f in parts)
    band = (f'<geom type="cylinder" size="{0.0097*s:.4f} {p.band_h/2:.4f}" pos="0 0 {p.band_z:.4f}" '
            f'rgba="{p.band_rgba[0]} {p.band_rgba[1]} {p.band_rgba[2]} 1" contype="0" conaffinity="0" mass="0"/>')
    return f'<body name="{name}" pos="{x:.4f} {y:.4f} 0.0005"><freejoint/>{g}{band}</body>'


def topheavy_inertia(p: PinSpec):
    """(com_z, I_transverse, I_axial) of the printed pin: a thin conical shell (foot radius
    base_r, top radius width/2) plus a solid cap of height band_h."""
    r1, r2 = p.base_r, p.width / 2
    hb, hc = p.height - p.band_h, p.band_h
    mb, mc = p.mass - p.cap_mass, p.cap_mass
    zb = hb / 3 * (r1 + 2 * r2) / (r1 + r2)          # centroid of a frustum's side surface
    zc = p.cap_z or hb + hc / 2
    com = (mb * zb + mc * zc) / (mb + mc)
    rm = (r1 + r2) / 2
    it = (mb * (rm * rm / 2 + hb * hb / 12 + (zb - com) ** 2)
          + mc * ((3 * r2 * r2 + hc * hc) / 12 + (zc - com) ** 2))
    ia = mb * rm * rm + mc * r2 * r2 / 2
    return com, it, ia


def _topheavy_pin_xml(name, x, y, p: PinSpec, steps=4):
    r1, r2 = p.base_r, p.width / 2
    hb = p.height - p.band_h
    com, it, ia = topheavy_inertia(p)
    g = ""
    for k in range(steps):          # the tapered shell as a stack of cylinders
        rk = r1 + (r2 - r1) * (k + 0.5) / steps
        fr = f' friction="{p.friction} 0.005 0.0001"' if k == 0 else ""
        g += (f'<geom class="pin" type="cylinder" size="{rk:.4f} {hb/steps/2:.4f}" '
              f'pos="0 0 {hb*(k+0.5)/steps:.4f}"{fr}/>')
    c = p.band_rgba
    rk = p.band_d / 2 if p.band_d else r2
    g += (f'<geom class="pin" type="cylinder" size="{rk:.4f} {p.band_h/2:.4f}" pos="0 0 {hb + p.band_h/2:.4f}" '
          f'rgba="{c[0]} {c[1]} {c[2]} 1"/>')
    return (f'<body name="{name}" pos="{x:.4f} {y:.4f} 0.0005"><freejoint/>'
            f'<inertial pos="0 0 {com:.5f}" mass="{p.mass:.5f}" diaginertia="{it:.4e} {it:.4e} {ia:.4e}"/>{g}</body>')


def u_geometry(ws: WorldSpec):
    """U pusher in robot-body frame. Returns dict with back-face x, centre y, inner half width."""
    r = ws.ball.radius
    back_x = 0.052                      # front face of the U's back plate, from the axle
    half_in = r + 0.006                 # 6 mm play each side
    top = 2 * r * 0.8                   # covers the ball centre with margin
    if ws.mount.tool == "sidecar":
        # beside the left wheel (outer face at 89.1 mm) with 6 mm of air, the ball's centre on
        # the axle line: turning on the spot then moves the U along its own axis, not sideways
        y = 0.0891 + 0.006 + 0.003 + half_in      # +y: the left
        return dict(back_x=-r, y=y, half_in=half_in, top=top, arm_len=1.8 * r, ball_x=0.0, lip=0.025, lip_deg=30.0)
    if ws.mount.cam_z < 0.08:
        # keep the U below a low camera: a U wall just beside the lens hides a quarter of the image
        top = min(top, ws.mount.cam_z - 0.008)
    arm_len = 1.8 * r                   # shorter arms let the ball roll out when the robot stops or steers (tested)
    return dict(back_x=back_x, y=ws.mount.u_y, half_in=half_in, top=top, arm_len=arm_len,
                ball_x=back_x + r)


def build_xml(ws: WorldSpec, tex_dir: str | None = None) -> str:
    r = WHEEL_R
    L = ws.layout
    m = ws.mount
    tex_dir = tex_dir or tempfile.gettempdir()
    tex = os.path.join(tex_dir, f"turtlebowl_carpet_{ws.carpet_seed}.png")
    if not os.path.exists(tex):
        carpet_texture(ws.carpet_seed, tex)
    rng = np.random.default_rng(ws.carpet_seed + 1000)
    gain = ws.light_gain

    bat_robot = m.tool in ("bat", "sidecar")       # the ROBOTIS mesh robot
    zoff = 0.0 if bat_robot else r      # the mesh robot's base frame is base_footprint itself

    def fp(z):  # footprint z -> body z
        return z - zoff

    # --- U pusher
    u = u_geometry(ws)
    t = 0.003
    zc, hz = fp((0.004 + u["top"]) / 2), (u["top"] - 0.004) / 2
    ux = u["back_x"]
    u_xml = (f'<geom name="u_back" class="pla" type="box" size="{t/2} {u["half_in"]+t:.4f} {hz:.4f}" '
             f'pos="{ux - t/2:.4f} {u["y"]:.4f} {zc:.4f}" mass="{ws.u_mass*0.4:.4f}"/>')
    for side, sgn in (("l", 1), ("r", -1)):
        u_xml += (f'<geom name="u_arm_{side}" class="pla" type="box" size="{u["arm_len"]/2:.4f} {t/2} {hz:.4f}" '
                  f'pos="{ux + u["arm_len"]/2:.4f} {u["y"] + sgn*(u["half_in"] + t/2):.4f} {zc:.4f}" '
                  f'mass="{ws.u_mass*0.3:.4f}"/>')
    # bracket from chassis front to the U back plate (visual + mass)
    u_xml += (f'<geom name="u_bracket" class="pla" type="box" size="{(ux-0.038)/2:.4f} 0.012 0.003" '
              f'pos="{(ux+0.038)/2:.4f} {u["y"]:.4f} {fp(0.012):.4f}" mass="0.002" contype="0" conaffinity="0"/>')

    # --- camera (USB webcam ~ 3 x 3 x 2.5 cm body)
    th = math.radians(m.cam_pitch_up_deg)
    cam_xml = (f'<geom name="cam_body" type="box" size="0.012 0.016 0.014" pos="{m.cam_x-0.012:.4f} {m.cam_y:.4f} {fp(m.cam_z):.4f}" '
               f'mass="0.02" rgba="0.08 0.08 0.08 1"/>')
    if m.cam_z > 0.08:
        cam_xml += (f'<geom name="cam_post" type="box" size="0.006 0.006 {(m.cam_z-0.04)/2:.4f}" '
                    f'pos="{m.cam_x-0.02:.4f} {m.cam_y:.4f} {fp((m.cam_z+0.04)/2):.4f}" mass="0.005" contype="0" conaffinity="0"/>')
    # MuJoCo camera looks along -z of its frame, y = image up. Pitch up by th, roll small.
    f = np.array([math.cos(th), 0, math.sin(th)])
    up = np.array([-math.sin(th), 0, math.cos(th)])
    right = np.cross(f, up)
    rl = math.radians(m.cam_roll_deg)
    right, up = right * math.cos(rl) + up * math.sin(rl), up * math.cos(rl) - right * math.sin(rl)
    cam_xml += (f'<camera name="robot_cam" pos="{m.cam_x:.4f} {m.cam_y:.4f} {fp(m.cam_z):.4f}" '
                f'xyaxes="{right[0]:.6f} {right[1]:.6f} {right[2]:.6f} {up[0]:.6f} {up[1]:.6f} {up[2]:.6f}" fovy="45"/>')

    # --- room: walls, desks and chairs outside the 2x2 m patch (LiDAR returns + visual clutter)
    wall = rng.uniform(0.62, 0.9) * [np.array([1.0, 0.98, 0.93]), np.array([1.0, 1.0, 1.0]),
                                     np.array([0.92, 0.95, 1.0]), np.array([1.0, 0.95, 0.85])][int(rng.integers(4))]
    room = ""
    for name, pos, size in (("wall_e", (4.0, 0.5, 1.25), (0.02, 3.5, 1.25)),
                            ("wall_w", (-2.0, 0.5, 1.25), (0.02, 3.5, 1.25)),
                            ("wall_n", (1.0, 3.5, 1.25), (3.0, 0.02, 1.25)),
                            ("wall_s", (1.0, -2.6, 1.25), (3.0, 0.02, 1.25))):
        room += (f'<geom name="{name}" type="box" size="{size[0]} {size[1]} {size[2]}" pos="{pos[0]} {pos[1]} {pos[2]}" '
                 f'rgba="{wall[0]:.2f} {wall[1]:.2f} {wall[2]:.2f} 1"/>')
    desks = [(3.2, 1.5), (3.2, -1.0), (-1.2, 2.2), (0.9, 2.7), (2.4, -2.1), (-1.3, -1.5)]
    for k, (x, y) in enumerate(desks):
        room += (f'<geom name="desk{k}" type="box" size="0.6 0.35 0.015" pos="{x} {y} 0.74" rgba="0.75 0.72 0.65 1"/>')
        for dx in (-0.57, 0.57):
            for dy in (-0.32, 0.32):
                room += (f'<geom type="cylinder" size="0.015 0.365" pos="{x+dx} {y+dy} 0.365" rgba="0.3 0.3 0.32 1"/>')
    for k in range(5):  # office chairs: a post on a 5-star base
        x, y = rng.uniform(-1.6, 3.6), rng.choice([rng.uniform(1.6, 3.1), rng.uniform(-2.3, -1.6)])
        room += (f'<geom type="cylinder" size="0.025 0.22" pos="{x:.2f} {y:.2f} 0.25" rgba="0.15 0.15 0.15 1"/>'
                 f'<geom type="box" size="0.24 0.24 0.04" pos="{x:.2f} {y:.2f} 0.5" rgba="0.1 0.1 0.12 1"/>')
    # a white bin and a white box: pin-coloured distractors
    room += ('<geom name="bin" type="cylinder" size="0.14 0.2" pos="2.7 1.25 0.2" rgba="0.9 0.9 0.9 1"/>'
             '<geom name="box" type="box" size="0.15 0.1 0.1" pos="-0.6 -1.25 0.1" rgba="0.92 0.92 0.9 1"/>')

    lights = ""
    for k, (x, y) in enumerate([(0.0, -0.5), (1.5, -0.5), (0.0, 1.2), (1.5, 1.2), (3.0, 0.4)]):
        d = 0.30 * gain * rng.uniform(0.8, 1.15)
        lights += (f'<light pos="{x} {y} 2.7" dir="0 0 -1" diffuse="{d:.3f} {d:.3f} {d*0.97:.3f}" specular="0.05 0.05 0.05" '
                   f'attenuation="1 0.03 0.01" cutoff="75" exponent="1" castshadow="{"true" if k == 1 else "false"}"/>')
    amb = 0.28 * gain

    pins = "".join(_pin_xml(f"pin{i}", x, y, ws.pins)
                   for i, (x, y) in enumerate(rack_positions(L.head_xy, L.rack_yaw, ws.pins.spacing)))
    b = ws.ball
    mu_roll = ws.crr * b.radius
    qz = (math.cos(L.robot_yaw / 2), math.sin(L.robot_yaw / 2))
    if bat_robot:
        from . import tb3_model
        if m.tool == "bat":
            robot_assets, robot_xml = tb3_model.build(ws, cam_xml, ws.bat or tb3_model.BatSpec())
        else:
            robot_assets, robot_xml = tb3_model.build(ws, cam_xml + tb3_model.sidecar_xml(u, ws.u_mass), None)
    else:
        robot_assets = ""
        robot_xml = f"""<body name="base" childclass="robot" pos="{L.robot_xy[0]} {L.robot_xy[1]} {r}" quat="{qz[0]:.6f} 0 0 {qz[1]:.6f}">
      <freejoint name="base_j"/>
      <geom name="base_mass" type="box" size="0.07 0.07 0.04" pos="-0.032 0 0.007" mass="{ws.robot_mass - 0.057 - 0.114:.3f}" contype="0" conaffinity="0" group="3"/>
      <geom name="chassis" type="box" size="0.070 0.070 0.0705" pos="-0.032 0 {fp(0.0805):.4f}" mass="0"/>
      <geom name="plate1" type="box" size="0.070 0.075 0.002" pos="-0.032 0 {fp(0.012):.4f}" mass="0" contype="0" conaffinity="0" rgba="0.12 0.12 0.12 1"/>
      <geom name="opencr" type="box" size="0.05 0.05 0.008" pos="-0.032 0 {fp(0.11):.4f}" mass="0" contype="0" conaffinity="0" rgba="0.1 0.35 0.15 1"/>
      <geom name="lds" type="cylinder" size="0.055 0.0158" pos="-0.017 0 {fp(0.1755):.4f}" mass="0.114" rgba="0.15 0.15 0.15 1"/>
      <geom name="caster" type="sphere" size="0.006" pos="-0.081 0 {fp(0.006):.4f}" mass="0.005" contype="0" conaffinity="0"/>
      <site name="imu" pos="-0.032 0 {fp(0.078):.4f}"/>
      {cam_xml}
      {u_xml}
      <body name="wheel_l" pos="0 {HALF_TRACK} 0" quat="0.7071 -0.7071 0 0">
        <joint name="wheel_l_j" type="hinge" axis="0 0 1" armature="0.005" damping="0.002"/>
        <geom name="wheel_l" type="cylinder" size="{r} 0.009" mass="0.0285" friction="{ws.wheel_friction} 0.005 0.0001" condim="6" rgba="0.08 0.08 0.08 1"/>
      </body>
      <body name="wheel_r" pos="0 {-HALF_TRACK} 0" quat="0.7071 -0.7071 0 0">
        <joint name="wheel_r_j" type="hinge" axis="0 0 1" armature="0.005" damping="0.002"/>
        <geom name="wheel_r" type="cylinder" size="{r} 0.009" mass="0.0285" friction="{ws.wheel_friction} 0.005 0.0001" condim="6" rgba="0.08 0.08 0.08 1"/>
      </body>
    </body>"""
    gx, gy = math.sin(ws.slope[0]), math.sin(ws.slope[1])
    grav = "" if not (gx or gy) else f' gravity="{9.81*gx:.5f} {9.81*gy:.5f} {-9.81*math.sqrt(max(0.0, 1-gx*gx-gy*gy)):.5f}"'
    return f"""
<mujoco model="turtlebowl">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{ws.timestep}" integrator="implicitfast" cone="elliptic" impratio="10"{grav}/>
  <default>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001" friction="0.5 0.005 0.0001"/>
    <default class="robot"><geom rgba="0.25 0.25 0.27 1"/></default>
    <default class="pla"><geom friction="0.3 0.005 0.0001" rgba="0.95 0.75 0.1 1" solref="0.004 0.7"/></default>
    <default class="pin"><geom rgba="{ws.pins.rgba[0]} {ws.pins.rgba[1]} {ws.pins.rgba[2]} 1" friction="0.6 0.005 0.0001" solref="0.004 0.6" condim="4"/></default>
  </default>
  <visual><global offwidth="1600" offheight="1200"/><map znear="0.0004" zfar="40"/><quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="{amb:.3f} {amb:.3f} {amb:.3f}" diffuse="0.12 0.12 0.12" specular="0 0 0"/></visual>
  <asset>
    <texture name="carpet" type="2d" file="{tex}"/>
    <material name="carpet" texture="carpet" texrepeat="1.5 1.5" texuniform="true" specular="0.02" shininess="0.05"/>
  {robot_assets}</asset>
  <worldbody>
    {lights}
    <!-- MuJoCo uses the larger friction of a geom pair, so the floor is kept low and each
         object carries its own carpet friction (wheels, pins, ball). -->
    <geom name="floor" type="plane" size="6 6 0.1" material="carpet" friction="0.3 0.002 0"/>
    {room}
    <camera name="overview" pos="1.0 -1.75 1.35" xyaxes="1 0 0 0 0.593 0.805" fovy="50"/>
    <camera name="top" pos="1.0 0 3.2" xyaxes="1 0 0 0 1 0" fovy="45"/>
    {robot_xml}
    <body name="ball" pos="{L.ball_xy[0]:.4f} {L.ball_xy[1]:.4f} {b.radius + 0.0003:.4f}">
      <freejoint name="ball_j"/>
      <geom name="ball" type="sphere" size="{b.radius}" mass="{b.mass}" {'shellinertia="true"' if b.shell else ''}
            friction="0.6 0.002 {mu_roll:.3e}" condim="6" solref="0.004 0.5" rgba="{b.rgba[0]} {b.rgba[1]} {b.rgba[2]} 1"/>
    </body>
    {pins}
  </worldbody>
  <contact>
    <!-- the rear ball caster rolls: frictionless contact with the floor -->
    <pair geom1="caster" geom2="floor" condim="1"/>
    <exclude body1="base" body2="wheel_l"/>
    <exclude body1="base" body2="wheel_r"/>
  </contact>
</mujoco>"""
