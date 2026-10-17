"""Stage-2 bake-off: which representation survives a change of viewpoint, and which generalises."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SPLITS = [("camera", "../data/out/stage2_cam.json",
           "Held-out viewpoint\n(train on 2 cameras, test on a third)"),
          ("sequence", "../data/out/stage2_seq_multicam.json",
           "Held-out demonstration\n(train on 3 sequences, test on a fourth)")]

fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.6), facecolor="white")
names, data = None, {}
for key, path, _ in SPLITS:
    r = json.loads(Path(path).read_text())
    names = list(r.keys())
    data[key] = (np.array([np.mean([f[0]["pos_mm"] for f in r[n]]) for n in names]),
                 np.mean([np.mean([f[1]["pos_mm"] for f in r[n]]) for n in names]))

y = np.arange(len(names))
for i, (key, _, title) in enumerate(SPLITS):
    pol, const = data[key]
    cols = ["#2b6cb0" if p < const else "#c05621" for p in pol]
    ax[i].barh(y, pol, 0.64, color=cols)
    ax[i].axvline(const, color="#111", lw=2.2, ls="--")
    ax[i].text(const + 3, len(names) - 0.3, f"constant\npredictor\n{const:.0f} mm",
               fontsize=8.5, color="#111")
    for j, p in enumerate(pol):
        ax[i].text(p + 3, j, f"{p:.0f}", va="center", fontsize=9)
    ax[i].set_yticks(y)
    ax[i].set_yticklabels(names if i == 0 else [n[:2].strip() for n in names], fontsize=9)
    ax[i].invert_yaxis()
    ax[i].set_xlabel("TCP position error over the horizon (mm)")
    ax[i].set_title(title, fontsize=10.5)
    ax[i].grid(alpha=0.25, axis="x")

pol_c, const_c = data["camera"]
pol_s, const_s = data["sequence"]
gc = (const_c - pol_c) / const_c * 100
gs = (const_s - pol_s) / const_s * 100
ax[2].axhline(0, color="#111", lw=1.1)
ax[2].axvline(0, color="#111", lw=1.1)
for j, n in enumerate(names):
    ax[2].scatter(gc[j], gs[j], s=90, zorder=4,
                  color="#2b6cb0" if gc[j] > 0 else "#c05621")
    ax[2].annotate(n[:2].strip(), (gc[j], gs[j]), textcoords="offset points",
                   xytext=(8, 5), fontsize=10)
ax[2].set_xlabel("improvement on a new viewpoint (%)")
ax[2].set_ylabel("improvement on a new demonstration (%)")
ax[2].set_title("Viewpoint invariance is solved.\nGeneralising to a new demonstration is not.",
                fontsize=10.5)
ax[2].grid(alpha=0.25)

fig.suptitle("Stage 2 bake-off on HO-Cap: same policy, same budget, 1440 frames, "
             "4 sequences x 3 cameras", fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.92])
out = Path("../../experiments/12_stage2_representation_bakeoff/figures/20_stage2_bakeoff.png")
fig.savefig(out, dpi=135)
print(f"wrote {out}")
