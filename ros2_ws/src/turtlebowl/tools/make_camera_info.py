"""Write the camera_info.yaml that usb_cam publishes, from the Lab 6 calibration.

  python tools/make_camera_info.py --mode centred --out camera_info.yaml      # then copy it to the Pi (~/camera_info.yaml)
  python tools/make_camera_info.py --mode lab --out camera_info.yaml

modes
  centred  (default) fx, fy from the Lab 6 calibration, principal point at the image centre, NO distortion.
           audit/REPORT.md #3: the Lab 6 principal point (271, 203) and distortion (k3 = -0.58) are
           under-constrained (an equally good re-fit gives (337, 248)), so trusting them can put bearings
           off by 4-5 degrees. fx and fy are well determined. The sim uses the same assumption.
  lab      everything as calibrated.

Whichever you use, CHECK IT on the floor (DEPLOY.md, step 3): the ball at 0.3, 0.5 and 0.8 m straight ahead
and at the left and right edges of the image must read within about 1.5 cm in range and 1 degree in bearing.
If not, recalibrate with a checkerboard held in ALL parts of the image, especially the bottom third
(where the ball and the pin feet are), then run this tool with --from-json on the new file.
"""
import argparse
import json
import os

import numpy as np

LAB = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "lab_ref", "calibration", "calibration.json")


def camera_info(K, dist, width, height, name="webcam"):
    K = np.asarray(K, float).reshape(3, 3)
    dist = list(np.asarray(dist, float).ravel())
    dist = (dist + [0.0] * 5)[:5]
    P = np.hstack([K, np.zeros((3, 1))])
    f = lambda a: [float(x) for x in np.asarray(a).ravel()]
    return dict(image_width=int(width), image_height=int(height), camera_name=name,
                camera_matrix=dict(rows=3, cols=3, data=f(K)),
                distortion_model="plumb_bob",
                distortion_coefficients=dict(rows=1, cols=5, data=dist),
                rectification_matrix=dict(rows=3, cols=3, data=f(np.eye(3))),
                projection_matrix=dict(rows=3, cols=4, data=f(P)))


def dump_yaml(d):
    """The small subset of yaml that camera_info files use (no extra dependency)."""
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out.append(f"{k}:")
            out += [f"  rows: {v['rows']}", f"  cols: {v['cols']}", "  data: [" + ", ".join(f"{x:.9g}" for x in v["data"]) + "]"]
        else:
            out.append(f"{k}: {v}")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["centred", "lab"], default="centred")
    ap.add_argument("--from-json", default=LAB, help="calibration.json with K, dist, image_size")
    ap.add_argument("--out", default="camera_info.yaml")
    a = ap.parse_args()
    c = json.load(open(a.from_json))
    w, h = c["image_size"]
    K, dist = np.array(c["K"], float), np.array(c["dist"], float).ravel()
    if a.mode == "centred":
        K = np.array([[K[0, 0], 0, w / 2], [0, K[1, 1], h / 2], [0, 0, 1.0]])
        dist = np.zeros(5)
    open(a.out, "w").write(dump_yaml(camera_info(K, dist, w, h)))
    print(f"wrote {a.out}: fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f} dist={[round(float(x), 4) for x in dist]} ({a.mode})")


if __name__ == "__main__":
    main()
