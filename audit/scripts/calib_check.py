"""Re-check the Lab 6 calibration (lab_ref/calibration) from the saved corner images.

The raw captures are not in the repo, only `corners/` (raw image + coloured
corner overlay) and `undistorted/`. OpenCV still finds the 7x6 board in most
overlay images, so we can (1) re-run calibrateCamera, (2) recompute per-image
RMS correctly, and (3) test how stable K is (leave-one-out / bootstrap).
Writes audit/data/calib_check.json.
usage: python audit/scripts/calib_check.py
"""
import glob, json, os, sys
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAL = os.path.join(ROOT, "lab_ref", "calibration")
c = json.load(open(os.path.join(CAL, "calibration.json")))
K0, D0 = np.array(c["K"]), np.array(c["dist"])
cols, rows, sq = c["board"]["cols"], c["board"]["rows"], c["board"]["square_m"]
objp = np.zeros((cols * rows, 3), np.float32)
objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq

names, img_pts = [], []
# corners/*.png have big coloured overlays that defeat the detector; the left
# 640x480 panel of undistorted/*.png is the original frame with only small dots
# (a ~30 px caption bar covers the top rows, the board is never there).
for f in sorted(glob.glob(os.path.join(CAL, "undistorted", "*.png"))):
    g = cv2.cvtColor(cv2.imread(f)[:, :640], cv2.COLOR_BGR2GRAY)
    ok, cr = cv2.findChessboardCorners(g, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        ok, cr = cv2.findChessboardCornersSB(g, (cols, rows))
    else:
        cr = cv2.cornerSubPix(g, cr, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
    if ok:
        names.append(os.path.basename(f)); img_pts.append(cr.astype(np.float32))
print(f"board found in {len(names)} / {len(glob.glob(os.path.join(CAL, 'undistorted', '*.png')))} images")
in_json = set(c["images"])
print("images in calibration.json but not in corners/:", sorted(in_json - {os.path.basename(f) for f in glob.glob(os.path.join(CAL, 'corners', '*.png'))}))
print("images in corners/ but not in calibration.json:", sorted({os.path.basename(f) for f in glob.glob(os.path.join(CAL, 'corners', '*.png'))} - in_json))

sel = [i for i, n in enumerate(names) if n in in_json]
obj = [objp] * len(sel); ip = [img_pts[i] for i in sel]
rms, K, D, rv, tv = cv2.calibrateCamera(obj, ip, (640, 480), None, None)
per = []
for o, p, r, t in zip(obj, ip, rv, tv):
    proj, _ = cv2.projectPoints(o, r, t, K, D)
    per.append(float(np.sqrt(np.mean(np.sum((proj - p) ** 2, axis=2)))))
print(f"recalibrated on the same {len(sel)} images: rms {rms:.3f} px")
print("K =", np.round(K, 1).tolist(), "\ndist =", np.round(D.ravel(), 4).tolist())
print("per-image RMS (px): median %.2f max %.2f" % (np.median(per), np.max(per)))
# per-image RMS of the *stored* calibration, using poses solved with the stored K/D
per0 = []
for p in ip:
    ok, r, t = cv2.solvePnP(objp, p, K0, D0)
    proj, _ = cv2.projectPoints(objp, r, t, K0, D0)
    per0.append(float(np.sqrt(np.mean(np.sum((proj - p) ** 2, axis=2)))))
print("stored K/D, per-image RMS after solvePnP: median %.2f max %.2f  (json claims median %.0f)" % (
    np.median(per0), np.max(per0), np.median(c["per_image_rms_px"])))

# bootstrap stability of K
rng = np.random.default_rng(0)
boots = []
for b in range(60):
    idx = rng.choice(len(ip), len(ip), replace=True)
    try:
        _, Kb, Db, _, _ = cv2.calibrateCamera([objp] * len(idx), [ip[i] for i in idx], (640, 480), None, None)
        boots.append([Kb[0, 0], Kb[1, 1], Kb[0, 2], Kb[1, 2]] + list(Db.ravel()[:5]))
    except cv2.error:
        pass
boots = np.array(boots)
lab = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]
print("bootstrap (n=%d) 5-95%% ranges:" % len(boots))
for i, l in enumerate(lab):
    print(f"  {l}: {np.percentile(boots[:, i], 5):8.3f} .. {np.percentile(boots[:, i], 95):8.3f}")
# also: a constrained model (no tangential, k3 = 0), often more honest with poor coverage
rms2, K2, D2, _, _ = cv2.calibrateCamera(obj, ip, (640, 480), None, None,
                                          flags=cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
print(f"constrained model (p1=p2=k3=0): rms {rms2:.3f}  K={np.round(K2, 1).tolist()} dist={np.round(D2.ravel(), 4).tolist()}")
# where do the corners lie in the image? (bottom rows matter for floor objects)
allp = np.concatenate(ip).reshape(-1, 2)
print("corner v-range: %.0f..%.0f px (image height 480); fraction of corners with v>400: %.3f" % (
    allp[:, 1].min(), allp[:, 1].max(), np.mean(allp[:, 1] > 400)))

# disagreement between the 5-param and constrained models at the bottom of the image
def undist(K, D, u, v):
    p = cv2.undistortPoints(np.array([[[u, v]]], np.float32), K, D)
    return p.ravel()
pts = [(u, v) for v in (240, 360, 420, 470) for u in (40, 320, 600)]
dis = []
for u, v in pts:
    a, b = undist(K0, D0, u, v), undist(K2, D2, u, v)
    dis.append(dict(u=u, v=v, ray_angle_diff_deg=float(np.degrees(np.linalg.norm(np.arctan(a) - np.arctan(b))))))
for d in dis:
    print("pixel (%3d,%3d): stored vs constrained model ray differ by %.2f deg" % (d["u"], d["v"], d["ray_angle_diff_deg"]))

out = dict(n_found=len(names), n_used=len(sel), rms=rms, K=K.tolist(), dist=D.ravel().tolist(),
           per_image_rms=per, per_image_rms_stored=per0, boot_lo=np.percentile(boots, 5, axis=0).tolist(),
           boot_hi=np.percentile(boots, 95, axis=0).tolist(), boot_labels=lab,
           constrained=dict(rms=rms2, K=K2.tolist(), dist=D2.ravel().tolist()),
           corner_v_max=float(allp[:, 1].max()), model_disagreement=dis)
os.makedirs(os.path.join(ROOT, "audit", "data"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "audit", "data", "calib_check.json"), "w"), indent=1)
