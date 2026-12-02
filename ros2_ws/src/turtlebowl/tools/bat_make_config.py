"""Write config/robot_bat.yaml: the workstation parameters for the bat on the REAL robot,
filled with the sim's values (the bat and pin CAD, the launch table from config/strike_*.json).

  python tools/bat_make_config.py [ball]        # ball: hockey65 (default) | billiard

Every MEASURE / CALIBRATE line in the result needs doing on the robot before it is trusted.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from turtlebowl.sim.bat_setup import bat_node_params, bat_world  # noqa: E402


def fl(v):
    return "[" + ", ".join(f"{x:.4g}" for x in v) + "]"


def main():
    ball = sys.argv[1] if len(sys.argv) > 1 else "hockey65"
    ws = bat_world(ball, seed=0)
    perc, g = bat_node_params(ws)
    nx = len(g["strike_x"])
    rows = [g["strike_y"][k * nx:(k + 1) * nx] for k in range(len(g["strike_rho"]))]
    y_lines = ",\n               ".join(", ".join(f"{v:.4g}" for v in r) for r in rows)
    out = f"""# Workstation-side parameters for the REAL robot with the BAT (cad/bat), the printed pins
# (cad/pins) and a {ws.ball.note}.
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
    ball_radius: {perc['ball_radius']}                 # MEASURE: ball diameter / 2
    ball_offaxis: true                  # range the ball with the off-axis correction (the bat needs the cm)
    ball_r_bias_px: {perc['ball_r_bias_px']}                # CALIBRATE: ball at a taped 0.50 m from the lens; change until it reads 0.50
    ball_hsv: [7, 130, 70, 22, 255, 255]          # orange; TUNE on a real frame under the room lights
    pin_height: {perc['pin_height']}                   # MEASURE
    pin_width: {perc['pin_width']}                     # twice the distance from the pin's visible face to its axis
    band_z: {perc['band_z']}                       # MEASURE: height of the red knob's centre
    band_width: {perc['band_width']}                   # MEASURE: knob diameter
    band_hsv: [0, 110, 60, 4, 255, 255, 172, 110, 60, 180, 255, 255]   # red; TUNE
bowler:
  ros__parameters:
    mode: bat                           # batgame.BatGame instead of the U pusher's game.Game
    ball_radius: {g['ball_radius']}
    ball_mass: {g['ball_mass']}                    # MEASURE (kitchen scale)
    ball_hollow: {str(g['ball_hollow']).lower()}
    pin_radius: {g['pin_radius']}
    pin_height: {g['pin_height']}
    pin_mass: {g['pin_mass']}                   # MEASURE
    rack_spacing: {g['rack_spacing']}                 # MEASURE: centre to centre, as you set the pins up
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
    path = os.path.join(os.path.dirname(__file__), "..", "config", "robot_bat.yaml")
    with open(path, "w") as f:
        f.write(out)
    print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    main()
