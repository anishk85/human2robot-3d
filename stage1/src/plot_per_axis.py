"""Which axes the self-correcting loop should actually act on."""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from per_axis_bias import TOL, components, frac, pairs_of
from shared_bias import cache_path

fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.8), facecolor="white")
cols = {"right": "#2b6cb0", "left": "#c05621"}
GROUPS = [("pos_cam", ("image x", "image y", "depth"), "position, camera frame", "mm"),
          ("pos_body", ("axis 1", "axis 2", "axis 3"), "position, object frame", "mm"),
          ("rot_body", ("rx", "ry", "rz"), "rotation, object frame", "deg")]

data = {}
for side in ("right", "left"):
    p = cache_path(side)
    if not p.exists():
        continue
    pr = pairs_of(pickle.loads(p.read_bytes()), *TOL)
    data[side] = components(pr)

for gi, (key, names, title, unit) in enumerate(GROUPS):
    a = ax[gi]
    x = np.arange(len(names))
    for si, (side, comp) in enumerate(data.items()):
        A, B = comp[key]
        fs = [frac(A[:, i], B[:, i]) for i in range(3)]
        a.bar(x + (si - 0.5) * 0.36, fs, 0.34, color=cols[side], label=f"{side} hand")
        for i, f in enumerate(fs):
            a.text(i + (si - 0.5) * 0.36, f + (0.03 if f >= 0 else -0.09), f"{f:+.2f}",
                   ha="center", fontsize=8)
    a.axhline(0.5, color="#e53e3e", ls=":", lw=1.4)
    a.axhline(0.0, color="#333", lw=1.0)
    a.text(2.45, 0.53, "worth correcting", color="#e53e3e", fontsize=8.5, ha="right")
    a.set_xticks(x)
    a.set_xticklabels(names)
    a.set_ylim(-0.55, 1.15)
    a.set_title(title, fontsize=11)
    a.grid(alpha=0.25, axis="y")
    if gi == 0:
        a.set_ylabel("shared fraction f of that axis's squared error")
        a.legend(fontsize=9, loc="lower left")

fig.suptitle("Weighting the correction by axis: the bias lives in the camera frame, not the "
             "object frame", fontsize=12.5, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.92])
out = Path("../../experiments/10_self_correcting_loop/figures/14_per_axis_bias.png")
fig.savefig(out, dpi=135)
print(f"wrote {out}")
