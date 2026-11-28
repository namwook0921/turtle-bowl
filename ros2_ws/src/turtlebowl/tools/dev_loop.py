"""In-process loop (no ROS) for fast iteration: sim -> camera -> vision -> game -> cmd,
with the Wi-Fi delays of the ROS setup imitated. The real end-to-end test is the ROS
launch (tools/run_episodes.py); use this only to debug logic quickly.
usage: python tools/dev_loop.py [seed] [mount] [video.mp4]"""
import sys, os, math, json, heapq
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from turtlebowl.sim.world import WorldSpec, MOUNTS, BALLS, PINS, sample_layout, u_geometry
from turtlebowl.sim.robot import SimRobot
from turtlebowl.sim.referee import Referee
from turtlebowl.vision import Vision, VisionParams
from turtlebowl.game import Game, GameParams


def make(seed, mount="side_u", ball="billiard", pins="toy15"):
    rng = np.random.default_rng(seed)
    b = BALLS[ball]
    ws = WorldSpec(ball=b, pins=PINS[pins], mount=MOUNTS[mount], layout=sample_layout(rng),
                   crr=float(rng.uniform(*b.crr_range)), carpet_seed=seed % 8, light_gain=float(rng.uniform(0.8, 1.25)))
    return ws


def vision_params(ws):
    m, pn = ws.mount, ws.pins
    return VisionParams(cam_x=m.cam_x, cam_y=m.cam_y, cam_z=m.cam_z, cam_pitch_up_deg=m.cam_pitch_up_deg,
                        cam_roll_deg=m.cam_roll_deg, ball_radius=ws.ball.radius, pin_height=pn.height,
                        pin_width=pn.width, band_z=pn.band_z,
                        band_width=2 * (0.0097 * pn.height / 0.15 if pn.kind == "toy" else pn.width / 2 + 0.0003))


def game_params(ws):
    u = u_geometry(ws)
    return GameParams(ball_x_in_u=u["ball_x"] + 0.033 - 0.033, u_y=u["y"], ball_radius=ws.ball.radius,
                      pin_radius=ws.pins.width / 2)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    mount = sys.argv[2] if len(sys.argv) > 2 else "side_u"
    video = sys.argv[3] if len(sys.argv) > 3 else None
    ws = make(seed, mount)
    sim = SimRobot(ws, seed=seed)
    vis = Vision(vision_params(ws))
    cs = ws.camera
    vis.set_camera(cs.K(), cs.dist, cs.width, cs.height)
    game = Game(game_params(ws))
    ref = Referee(sim)
    rng = np.random.default_rng(seed + 7)
    q = []        # (deliver_time, seq, kind, payload)
    seq = 0
    dt_phys = ws.timestep
    t_cam = t_odom = t_ctrl = 0.0
    writer = None
    if video:
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 480))
        rr = None
    t_vid = 0.0
    while True:
        t = sim.d.time
        if t >= t_odom:
            o, _ = sim.read_odom()
            seq += 1; heapq.heappush(q, (t + 0.01 + rng.exponential(0.01), seq, "odom", (t, *o)))
            t_odom += 1 / 30
        if t >= t_cam:
            img = sim.render_camera()
            if rng.random() > 0.03:
                seq += 1; heapq.heappush(q, (t + 0.05 + rng.exponential(0.03), seq, "img", (t, img)))
            t_cam += 1 / cs.fps
        while q and q[0][0] <= t:
            _, _, kind, pl = heapq.heappop(q)
            if kind == "odom":
                game.on_odom(*pl)
            elif kind == "img":
                bgr = cv2.cvtColor(pl[1], cv2.COLOR_RGB2BGR)
                bgr = cv2.imdecode(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)  # as over ROS
                res = vis.process(bgr)
                det = dict(ball=res["ball"].as_dict() if res["ball"] else None, pins=[d.as_dict() for d in res["pins"]])
                game.on_detections(pl[0], det)
                last_dbg = Vision.draw(res)
            elif kind == "cmd":
                sim.set_cmd(*pl, t)
        if t >= t_ctrl:
            v, w = game.tick(t)
            ref.on_state(t, game.state, game.release_info)
            seq += 1; heapq.heappush(q, (t + 0.01 + rng.exponential(0.015), seq, "cmd", (v, w)))
            t_ctrl += 0.05
            r = ref.update(t)
            if r == "next":
                game.request_next()
            elif r == "end":
                break
        if writer is not None and t >= t_vid and "last_dbg" in dir():
            if rr is None:
                import mujoco
                rr = mujoco.Renderer(sim.m, 480, 640)
            ov = sim.render_view("overview", 640, 480, rr)[..., ::-1]
            frame = np.hstack([ov, last_dbg])
            cv2.putText(frame, f"t={t:5.1f}s {game.state} ball {ref.ball_idx + 1}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(frame)
            t_vid += 0.2
        sim.step(5)
    if writer is not None:
        writer.release()
    out = dict(seed=seed, mount=mount, crr=ws.crr, **ref.summary(), events=game.events)
    print(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
