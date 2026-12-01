"""Proposal-scale pin action: pins down vs where the ball arrives, ball speed, pin mass.

Flat floor, Crr 0.002 (so the ball always arrives), rails on, flat bumper,
ball released 1.0 m before the head pin. The robot+ball start is shifted
sideways by y0 so the ball arrives y0 off the head-pin line.
Also: a 1-mm jitter test (same nominal shot, start offset by 0..4 mm) to show how
chaotic the count is.
Writes audit/data/pin_action.json
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auditlib import *  # noqa


def job(a):
    y0, v, pm, crr = a
    pp = Proposal(pin_mass=pm, crr=crr)
    r = drive_shot(pp, v_cmd=v, y0=y0, heading_kp=3.0, w0_scale=1.07 if v > 0.215 else 1.0)
    return dict(y0=y0, v_cmd=v, pin_mass=pm, crr=crr, pins=r["pins_down"], v_roll=r.get("v_roll"),
                y_at_head=r["y_at_head"], reached=r["reached"])


if __name__ == "__main__":
    ys = np.round(np.arange(-0.10, 0.1001, 0.01), 3)
    # Crr 0.0003 so the ball arrives at ~launch speed: isolates arrival speed from rolling loss
    # (run 1 used Crr 0.002, where the 0.12 / 0.16 m/s balls stop before or at the head pin)
    CRR = float(os.environ.get("CRR", "0.0003"))
    jobs = [(float(y), v, pm, CRR) for v in (0.12, 0.16, 0.21) for pm in (0.006, 0.012, 0.030) for y in ys]
    jit = [(float(y), 0.21, 0.012, 0.002) for y in np.round(np.arange(0.0, 0.0041, 0.0005), 4)] + \
          [(float(0.03 + y), 0.21, 0.012, 0.002) for y in np.round(np.arange(0.0, 0.0041, 0.0005), 4)]
    with Pool(os.cpu_count()) as p:
        res = p.map(job, jobs + jit, chunksize=2)
    out = dict(grid=res[:len(jobs)], jitter=res[len(jobs):])
    json.dump(out, open(os.path.join(ROOT, "audit", "data", f"pin_action_crr{CRR:g}.json"), "w"), default=float, indent=1)
    for v in (0.12, 0.16, 0.21):
        for pm in (0.006, 0.012, 0.030):
            row = [r["pins"] for r in out["grid"] if r["v_cmd"] == v and r["pin_mass"] == pm]
            vr = np.mean([r["v_roll"] for r in out["grid"] if r["v_cmd"] == v and r["pin_mass"] == pm and r["v_roll"]])
            print(f"v_cmd {v} (roll {vr:.2f}) pin {pm*1000:.0f} g: " + " ".join(str(x) for x in row))
    print("jitter:", [(r["y0"], r["pins"]) for r in out["jitter"]])
