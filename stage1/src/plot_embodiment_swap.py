"""The decisive loop figure: does the tracker's bias survive the hand becoming a gripper?"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from loop_appearance_split import annotate, stats

rows = annotate(json.loads(Path("../data/out/loop_appearance_occ.json").read_text()))
occ = np.array([r["occ"] for r in rows])
bins = [(0.0, 0.0, "hand not on\nthe object"), (1e-9, 0.2, "1-20%\ncovered"),
        (0.2, 0.4, "20-40%\ncovered"), (0.4, 1.01, "over 40%\ncovered")]

fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.9), facecolor="white")

labels, fs, singles, diffs, ns = [], [], [], [], []
for lo, hi, lab in bins:
    sel = [r for r, o in zip(rows, occ) if (o == 0 if hi == 0 else lo <= o < hi)]
    if len(sel) < 4:
        continue
    n, e, dd, f = stats(sel)
    labels.append(lab)
    ns.append(n)
    fs.append(f)
    singles.append(e)
    diffs.append(dd)

x = np.arange(len(labels))
ax[0].bar(x, fs, 0.55, color="#2b6cb0")
for i, (f, n) in enumerate(zip(fs, ns)):
    ax[0].text(i, f + 0.02, f"{f:+.2f}\nn={n}", ha="center", fontsize=9)
ax[0].axhline(0.5, color="#e53e3e", ls=":", lw=1.5)
ax[0].text(len(labels) - 0.5, 0.53, "break-even", color="#e53e3e", fontsize=9, ha="right")
ax[0].set_xticks(x)
ax[0].set_xticklabels(labels, fontsize=9)
ax[0].set_ylim(0, 1.18)
ax[0].set_ylabel("shared fraction of the error")
ax[0].set_title("The bias survives the swap even where the hand\ncovers the object", fontsize=11)
ax[0].grid(alpha=0.25, axis="y")

ax[1].bar(x - 0.19, singles, 0.36, color="#a0aec0", label="single video")
ax[1].bar(x + 0.19, diffs, 0.36, color="#2b6cb0", label="after differencing")
for i, (s, dd) in enumerate(zip(singles, diffs)):
    ax[1].text(i - 0.19, s + 4, f"{s:.0f}", ha="center", fontsize=8.5, color="#4a5568")
    ax[1].text(i + 0.19, dd + 4, f"{dd:.0f}", ha="center", fontsize=8.5)
ax[1].set_xticks(x)
ax[1].set_xticklabels(labels, fontsize=9)
ax[1].set_ylabel("object position error (mm)")
ax[1].set_title("What the loop removes", fontsize=11)
ax[1].legend(fontsize=9)
ax[1].grid(alpha=0.25, axis="y")

A = np.array([r["human"]["e"] for r in rows]) * 1000
B = np.array([r["robot"]["e"] for r in rows]) * 1000
held = occ > 0
ax[2].scatter(A[~held, 2], B[~held, 2], s=26, color="#a0aec0", label="hand not on object")
ax[2].scatter(A[held, 2], B[held, 2], s=40, color="#c05621", label="hand covering object")
lim = [min(A[:, 2].min(), B[:, 2].min()) - 20, max(A[:, 2].max(), B[:, 2].max()) + 20]
ax[2].plot(lim, lim, color="#444", lw=1.2, ls="--", label="identical error")
ax[2].set_xlim(lim)
ax[2].set_ylim(lim)
ax[2].set_xlabel("depth error, human video (mm)")
ax[2].set_ylabel("depth error, robot video (mm)")
ax[2].set_title("Depth error, frame by frame", fontsize=11)
ax[2].legend(fontsize=8.5, loc="upper left")
ax[2].grid(alpha=0.25)

fig.suptitle("Does the tracker make the same mistake once the hand is replaced by a gripper? "
             "96 paired object fits, Phantom-swapped frames", fontsize=12.5, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.92])
out = Path("../../experiments/10_self_correcting_loop/figures/19_embodiment_swap.png")
fig.savefig(out, dpi=135)
print(f"wrote {out}")
