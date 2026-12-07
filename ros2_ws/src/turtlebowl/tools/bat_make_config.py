"""Write config/robot_bat.yaml: the workstation parameters for the bat on the REAL robot,
filled with the sim's values (the bat and pin CAD, the launch table from config/strike_*.json).

  python tools/bat_make_config.py [--ball blue71] [--pins print685_red] [--ball-d MM] [--ball-mass G]
                                  [--spacing MM] [--out config/robot_bat.yaml]
      ball: blue71 (default: the blue light ball) | hockey65 | billiard      pins: print685_red (default: the 68.5 % pins,
      red all over, no knob) | print685 (white body with a red knob) | print95 (the full-size printed pins)
      --ball-d / --ball-mass: your measured ball (the launch table is still the nearest sim ball's)

Every MEASURE / CALIBRATE line in the result needs doing on the robot before it is trusted.
"""
import argparse
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from turtlebowl.sim.bat_setup import bat_node_params, bat_world  # noqa: E402

BALL_HSV = {"blue": [100, 120, 50, 130, 255, 255], "orange": [7, 130, 70, 22, 255, 255]}
RED_HSV = [0, 110, 60, 4, 255, 255, 172, 110, 60, 180, 255, 255]


def fl(v):
    return "[" + ", ".join(f"{x:.4g}" for x in v) + "]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ball", default="blue71")
    ap.add_argument("--pins", default="print685_red")
    ap.add_argument("--ball-d", type=float, default=0.0, help="measured ball diameter, mm")
    ap.add_argument("--ball-mass", type=float, default=0.0, help="measured ball mass, g")
    ap.add_argument("--spacing", type=float, default=0.0, help="rack centre-to-centre, mm (default: the pin preset's)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "config", "robot_bat.yaml"))
    a = ap.parse_args()
    ball = a.ball
    ws = bat_world(ball, a.pins, seed=0, spacing=a.spacing / 1e3 if a.spacing > 0 else -1.0)
    if a.ball_d > 0 or a.ball_mass > 0:
        ws = replace(ws, ball=replace(ws.ball, radius=a.ball_d / 2e3 if a.ball_d > 0 else ws.ball.radius,
                                      mass=a.ball_mass / 1e3 if a.ball_mass > 0 else ws.ball.mass))
    perc, g = bat_node_params(ws)
    g["ball_radius"], g["ball_mass"] = ws.ball.radius, ws.ball.mass
    perc["ball_radius"] = ws.ball.radius
    blue = ws.ball.rgba[2] > ws.ball.rgba[0]
    ball_hsv = BALL_HSV["blue" if blue else "orange"]
    ball_hsv_note = "blue; TUNE on a real frame under the room lights (tools/hsv_tune.py)" if blue else "orange; TUNE on a real frame under the room lights"
    solid = bool(perc.get("pin_solid"))
    scaled = bool(perc.get("pin_scaled"))
    nx = len(g["strike_x"])
    rows = [g["strike_y"][k * nx:(k + 1) * nx] for k in range(len(g["strike_rho"]))]
    y_lines = ",\n               ".join(", ".join(f"{v:.4g}" for v in r) for r in rows)
    out = f"""# Workstation-side parameters for the REAL robot with the BAT (cad/bat), the printed pins
# (cad/pins, {ws.pins.note}) and a {ws.ball.note}.
# Written by tools/bat_make_config.py from the sim's values. Every MEASURE line needs a tape
# measure or a scale; CALIBRATE lines need the procedure in README.md ("On the real robot").
# Positions are in base_footprint (floor point under the wheel axle, x forward, y left).
#   ros2 launch turtlebowl bowl.launch.py params_file:=<this file>
bowl_perception:
  ros__parameters:
    compressed: true
    image_topic: /image_raw/compressed  # /<ROBOT>/image_raw/compressed on namespaced robots (Lab 4)
    camera_info_topic: /camera_info
    cam_x: {perc['cam_x']}                        # MEASURE: lens, forward of the axle
    cam_y: {perc['cam_y']}                          # MEASURE: lens, left of centre
    cam_z: {perc['cam_z']}                        # MEASURE: lens height above the floor
    cam_pitch_up_deg: {perc['cam_pitch_up_deg']}              # MEASURE (Lab 4 staff value); ranging is insensitive to it
    cam_roll_deg: {perc['cam_roll_deg']}
    ball_radius: {perc['ball_radius']:.5g}                 # MEASURE: ball diameter / 2
    ball_offaxis: true                  # range the ball with the off-axis correction (the bat needs the cm)
    ball_r_bias_px: {perc['ball_r_bias_px']}                # CALIBRATE: ball at a taped 0.50 m from the lens; change until it reads 0.50
    ball_hsv: {ball_hsv}          # {ball_hsv_note}
    pin_height: {perc['pin_height']:.5g}                   # MEASURE
    pin_width: {perc['pin_width']:.5g}                     # the detector adds half of this to the range to reach the pin's axis. Fitted in sim: CALIBRATE with a pin at a taped 0.60 m
    band_z: {perc['band_z']:.5g}                       # MEASURE: height of the red knob's centre
    band_width: {perc['band_width']:.5g}                   # MEASURE: knob diameter (pin_solid: the pin's width at the top)
    band_hsv: {RED_HSV}   # red; TUNE
    pin_scaled: {str(scaled).lower()}                   # small white pins with a red knob under 10 mm: size limits follow the knob's expected pixel size
    pin_solid: {str(solid).lower()}                    # true: the whole pin is red (no knob, no white body); the detector finds each pin from its red silhouette
bowler:
  ros__parameters:
    mode: bat                           # batgame.BatGame instead of the U pusher's game.Game
    ball_radius: {g['ball_radius']:.5g}
    ball_mass: {g['ball_mass']:.4g}                    # MEASURE (kitchen scale)
    ball_hollow: {str(g['ball_hollow']).lower()}
    pin_radius: {g['pin_radius']:.5g}
    pin_height: {g['pin_height']:.5g}
    pin_mass: {g['pin_mass']:.5g}                   # MEASURE
    rack_spacing: {g['rack_spacing']:.5g}                 # MEASURE: centre to centre, as you set the pins up
    bat_tip_r: {g['bat_tip_r']}                     # axle centre to bat tip (cad/bat TIP_R)
    bat_face_x: {g['bat_face_x']}                    # strike face ahead of the axle line (FACE_X)
    bat_half_thick: {g['bat_half_thick']}
    # --- how the bat throws: CALIBRATE with practice swings. The ball's path in the tangent
    #     frame (x along the tangent at the ball, y to its left): strike_y at each strike_x,
    #     one row per strike_rho (distance robot centre -> ball). These are the sim's.
    rho_nominal: {g['rho_nominal']}
    strike_rho: {fl(g['strike_rho'])}
    strike_x: {fl(g['strike_x'])}
    strike_y: [{y_lines}]
    strike_v: {fl(g['strike_v'])}             # release speed (m/s) per strike_rho
    strike_d_release: {g['strike_d_release']:.3g}
    strike_trim_deg: 0.0                # CALIBRATE first: throws pass left of the aim point -> raise by atan(miss / distance)
    crr: 0.05                           # CALIBRATE: carpet rolling resistance, from how far a throw rolls
    strategy: expected                  # expected | nearest | centroid
    use_look: true
"""
    path = a.out
    with open(path, "w") as f:
        f.write(out)
    print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    main()
