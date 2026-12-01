"""Side-by-side visuals of the camera / U mount options: what the robot looks like, and what
its camera sees (with detections) at three moments of a throw.
usage: python tools/mount_views.py OUT.png [ball] [pins]"""
import sys, os, math
import numpy as np, cv2, mujoco
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from turtlebowl.sim.world import WorldSpec, Layout, MOUNTS, BALLS, PINS, u_geometry, rack_positions
from turtlebowl.sim.robot import SimRobot
from turtlebowl.sim import presets
from turtlebowl.vision import Vision, VisionParams

out = sys.argv[1] if len(sys.argv) > 1 else "mount_views.png"
ball = sys.argv[2] if len(sys.argv) > 2 else "billiard"
pins = sys.argv[3] if len(sys.argv) > 3 else "toy15"
HEAD = (1.5, 0.0)
MOMENTS = [("searching: ball 0.6 m, pins 1.3 m", None), ("lined up 25 cm behind the ball", 0.25), ("ball in the U, 35 cm from the pins", 0.0)]


def label(img, text, scale=0.6):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


rows = []
for mname, mount in MOUNTS.items():
    tiles = []
    for k, (title, stage) in enumerate(MOMENTS):
        ws0 = WorldSpec(ball=BALLS[ball], pins=PINS[pins], mount=mount)
        u = u_geometry(ws0)
        if stage is None:
            rx, ball_xy = HEAD[0] - 1.3, (HEAD[0] - 0.7, 0.10)
        elif stage > 0:
            rx = HEAD[0] - 0.75
            ball_xy = (rx + u["ball_x"] + stage, u["y"])
        else:
            rx = HEAD[0] - 0.35 - u["ball_x"] - ws0.ball.radius - ws0.pins.width / 2
            ball_xy = (rx + u["ball_x"] + 0.001, u["y"])
        ws = WorldSpec(ball=BALLS[ball], pins=PINS[pins], mount=mount, carpet_seed=3,
                       layout=Layout(robot_xy=(rx, 0.0), robot_yaw=0.0, ball_xy=ball_xy, head_xy=HEAD))
        s = SimRobot(ws, seed=1)
        for _ in range(20):
            s.step(5)
        img = cv2.cvtColor(s.render_camera(), cv2.COLOR_RGB2BGR)
        perc, _ = presets.node_params(ws)
        hsv = perc.pop("ball_hsv", None)
        vp = VisionParams(**perc)
        if hsv:
            vp.ball_hsv = [hsv[i:i + 6] for i in range(0, len(hsv), 6)]
        v = Vision(vp)
        v.set_camera(ws.camera.K(), ws.camera.dist, ws.camera.width, ws.camera.height)
        res = v.process(img)
        txt = []
        txt.append("ball: " + (f"{res['ball'].range:.2f} m" if res["ball"] else "not seen"))
        txt.append("head pin: " + (f"{res['head'].range:.2f} m" if res["head"] else "not seen"))
        dimg = Vision.draw(res)
        cv2.putText(dimg, "  |  ".join(txt), (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(label(cv2.resize(dimg, (480, 360)), title))
        if k == 1:
            # a close-up of the robot itself
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = (rx + 0.03, 0.0, 0.05)
            cam.distance, cam.azimuth, cam.elevation = 0.40, 205, -20
            r = mujoco.Renderer(s.m, 360, 480)
            r.update_scene(s.d, camera=cam)
            robot_img = r.render()[..., ::-1]
            r.close()
        s.close()
    note = mount.note
    head = label(robot_img, f"{mname}: {note}", 0.45)
    rows.append(np.hstack([head] + tiles))
grid = np.vstack(rows)
cv2.imwrite(out, grid)
print("wrote", out, grid.shape)
