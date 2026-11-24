"""Make figures from results/ (run experiments.py first)."""
import os, csv, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scene import SceneParams, pin_positions

import sys
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LANE = float(os.environ.get("LANE", "1.0"))
rows = list(csv.DictReader(open(os.path.join(OUT, "trials.csv"))))
names = list(dict.fromkeys(r["name"] for r in rows))
short = {n: n.replace("_", " ") for n in names}
f = lambda n, k: np.array([float(r[k]) for r in rows if r["name"] == n])

fig, axes = plt.subplots(1, 3, figsize=(16, 1.6 + 0.45 * len(names)), constrained_layout=True)
ax = axes[0]
ax.boxplot([f(n, "v_ball_max") for n in names], orientation="horizontal", tick_labels=[short[n] for n in names])
ax.set_xlabel("peak ball speed after hit (m/s)"); ax.set_title(f"Ball speed under DR ({len(f(names[0], 'v_ball_max'))} trials each)")
ax.axvline(0.22, ls=":", c="gray"); ax.text(0.225, 0.6, "TB3 max lin. speed", fontsize=8, color="gray")
ax = axes[1]
ax.boxplot([f(n, "heading_deg")[~np.isnan(f(n, "heading_deg"))] for n in names], orientation="horizontal", tick_labels=[""] * len(names))
ax.set_xlabel("launch heading (deg, 0 = straight down lane)"); ax.set_title("Direction spread")
ax = axes[2]
pins = [f(n, "pins_down") for n in names]
ax.barh(range(1, len(names) + 1), [p.mean() for p in pins], xerr=[p.std() for p in pins], color="#4a7bd0")
ax.set_yticks(range(1, len(names) + 1), [""] * len(names)); ax.invert_yaxis()
ax.set_xlim(0, 10); ax.set_xlabel("pins down (mean ± std)"); ax.set_title(f"Pin outcome, {LANE:g} m lane, aimed at head pin")
axes[1].invert_yaxis(); axes[0].invert_yaxis()
fig.savefig(os.path.join(OUT, "comparison.png"), dpi=130)

trajs = json.load(open(os.path.join(OUT, "trajectories.json")))
sp = SceneParams(lane_distance=LANE)
nc = min(5, len(names)); nr = math.ceil(len(names) / nc)
fig, axes = plt.subplots(nr, nc, figsize=(4 * nc, 3.2 * nr), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
for ax, n in zip(axes.flat, names):
    for i, tr in enumerate(trajs[n]):
        tr = np.array(tr)
        if len(tr) == 0: continue
        ax.plot(tr[:, 1], tr[:, 2], lw=1.6 if i == 0 else 0.6, c="k" if i == 0 else "#4a7bd0", alpha=1 if i == 0 else 0.5)
    for (x, y) in pin_positions(sp):
        ax.add_patch(plt.Circle((x, y), 0.015, color="r"))
    ax.set_title(short[n], fontsize=9); ax.set_aspect("equal"); ax.set_ylim(-0.4, 0.4); ax.set_xlim(-0.1, LANE + 0.6)
fig.suptitle("Ball paths: nominal (black) + 20 randomised trials (blue). Pins in red.")
fig.savefig(os.path.join(OUT, "trajectories.png"), dpi=110)
print("saved")
