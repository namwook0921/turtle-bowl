"""Turn the numbers you measure on the real robot into the yaml lines to change.

  python tools/calib_calc.py ball-bias --read 0.56 --true 0.50 --fx 520 [--old-bias -0.6]
      A ball at a taped 0.50 m from the lens read 0.56 m on /bowl/detections.  -> ball_r_bias_px

  python tools/calib_calc.py trim --miss 4 --distance 1.1 [--old-trim 0]
      Aimed at a pin 1.1 m away, the ball passed 4 cm to the LEFT of it (use a negative
      number for right), averaged over several throws.                      -> strike_trim_deg

  python tools/calib_calc.py crr --distance 1.25 [--params config/robot_bat.yaml]
      With nothing in the way, a full swing rolled the ball 1.25 m from where it lay to where it
      stopped (average of several swings).                                  -> crr

All of them are small corrections: rerun the measurement after changing the yaml.
"""
import argparse
import math
import os

import yaml

G = 9.81


def ball_bias(read, true, fx, ball_r, old_bias):
    """New ball_r_bias_px. The detector ranges with D = ball_r * fx / (fitted radius - bias) (on axis), so the
    radius it measured is r = ball_r * fx / read + old_bias, and the bias that reads `true` is r - ball_r * fx / true."""
    r_meas = ball_r * fx / read + old_bias
    return r_meas - ball_r * fx / true


def trim_deg(miss_m, distance_m, old_trim=0.0):
    """strike_trim_deg turns the whole launch curve to the right by this much; a ball that passes `miss` to the
    left of the aim point at `distance` needs it raised by atan(miss / distance)."""
    return old_trim + math.degrees(math.atan2(miss_m, distance_m))


def crr_from_roll(distance, v_release, d_release, k=2 / 3):
    """Rolling resistance from how far a full swing rolls the ball: it is pushed for d_release, leaves at v_release
    and slows at crr * g / (1 + k) (batgame/shot.py roll_decel)."""
    return v_release ** 2 * (1 + k) / (2 * G * max(distance - d_release, 0.05))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    b = sub.add_parser("ball-bias")
    b.add_argument("--read", type=float, required=True)
    b.add_argument("--true", type=float, required=True)
    b.add_argument("--fx", type=float, required=True, help="camera_info k[0]")
    b.add_argument("--ball-r", type=float, default=0.03556)
    b.add_argument("--old-bias", type=float, default=0.0)
    t = sub.add_parser("trim")
    t.add_argument("--miss", type=float, required=True, help="cm, + = left of the aim point")
    t.add_argument("--distance", type=float, required=True, help="m, ball to aim point")
    t.add_argument("--old-trim", type=float, default=0.0)
    c = sub.add_parser("crr")
    c.add_argument("--distance", type=float, required=True)
    c.add_argument("--params", default=os.path.join(os.path.dirname(__file__), "..", "config", "robot_bat.yaml"))
    a = ap.parse_args()
    if a.what == "ball-bias":
        print(f"    ball_r_bias_px: {ball_bias(a.read, a.true, a.fx, a.ball_r, a.old_bias):.2f}")
    elif a.what == "trim":
        print(f"    strike_trim_deg: {trim_deg(a.miss / 100, a.distance, a.old_trim):.2f}")
    else:
        g = yaml.safe_load(open(a.params))["bowler"]["ros__parameters"]
        i = g["strike_rho"].index(min(g["strike_rho"], key=lambda r: abs(r - g["rho_nominal"])))
        v, d = g["strike_v"][i], g["strike_d_release"]
        k = 2 / 3 if g.get("ball_hollow", True) else 0.4
        print(f"    crr: {crr_from_roll(a.distance, v, d, k):.3f}      # from release {v:.2f} m/s after {d * 100:.0f} cm")


if __name__ == "__main__":
    main()
