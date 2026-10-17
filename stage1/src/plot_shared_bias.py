"""Figure for the self-correcting loop: which part of the error actually cancels on differencing."""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shared_bias import analyse, cache_path

TOLS = [(5.0, 0.02), (10.0, 0.03), (15.0, 0.05), (25.0, 0.08), (40.0, 0.15)]

fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.0), facecolor="white")
cols = {"right": "#2b6cb0", "left": "#c05621"}

res = {}
for side in ("right", "left"):
    p = cache_path(side)
    if not p.exists():
        continue
    rows = pickle.loads(p.read_bytes())
    res[side] = [(t[0], analyse(rows, *t)) for t in TOLS]

for side, series in res.items():
    xs = [t for t, r in series if r]
    ax[0].plot(xs, [r["pos_frac"] for _, r in series if r], "o-", color=cols[side],
               label=f"{side} hand, position", lw=2.2, ms=7)
    ax[0].plot(xs, [r["rot_frac"] for _, r in series if r], "s--", color=cols[side],
               label=f"{side} hand, rotation", lw=2.2, ms=7, alpha=0.75)

ax[0].axhline(0.5, color="#e53e3e", lw=1.4, ls=":")
ax[0].text(41, 0.52, "break-even", color="#e53e3e", fontsize=9, ha="right")
ax[0].axhline(0.0, color="#444", lw=1.0)
ax[0].set_xlabel("how closely the two frames must match in pose (degrees)")
ax[0].set_ylabel("fraction of squared error that cancels on differencing")
ax[0].set_title("Position bias is shared. Rotation error is not.", fontsize=11)
ax[0].set_ylim(-0.35, 1.05)
ax[0].legend(fontsize=8.5, loc="lower left")
ax[0].grid(alpha=0.25)

# What differencing does to the error itself. Both hands are shown in the same 15 degree / 5 cm
# match bin, since that is the tightest one in which both have enough pairs, and comparing them
# across different tolerances would not be a comparison at all.
COMMON = 15.0
labels, before, after, colr = [], [], [], []
for side, series in res.items():
    r = dict(series)[COMMON]
    labels += [f"{side}\nposition", f"{side}\nrotation"]
    before += [r["pos_a"], r["rot_a"] * 10]      # degrees scaled by 10 to share an axis
    after += [r["pos_diff"], r["rot_diff"] * 10]
    colr += [cols[side], cols[side]]
x = np.arange(len(labels))
ax[1].bar(x - 0.2, before, 0.38, label="single estimate", color="#a0aec0")
ax[1].bar(x + 0.2, after, 0.38, label="after differencing two videos", color=colr)
for i, (b, a) in enumerate(zip(before, after)):
    ax[1].text(i + 0.2, a + 3, f"{a:.0f}", ha="center", fontsize=8.5)
    ax[1].text(i - 0.2, b + 3, f"{b:.0f}", ha="center", fontsize=8.5, color="#4a5568")
ax[1].set_xticks(x)
ax[1].set_xticklabels(labels, fontsize=9)
ax[1].set_ylabel("millimetres, or degrees x 10")
ax[1].set_title("Differencing removes depth error, not orientation error\n(frames matched to 15 deg and 5 cm)", fontsize=11)
ax[1].legend(fontsize=8.5)
ax[1].grid(alpha=0.25, axis="y")

# where the measured values sit on the loop's payoff curve
f = np.linspace(0.0, 0.99, 200)
for k, ls in ((1.0, "-"), (0.6, "--")):
    ax[2].plot(f, 1.0 / np.sqrt(2 * (1 - f) / (2 - k)), ls, color="#2d3748", lw=2,
               label=f"ideal, gain k={k}")
sim_f = [0.0, 0.25, 0.5, 0.7, 0.85, 0.95, 0.99]
sim_g = [0.71, 0.76, 0.85, 0.98, 1.18, 1.55, 1.99]
ax[2].plot(sim_f, sim_g, "o-", color="#38a169", lw=2, ms=6,
           label="simulated, with actuation and\nfinite bias length scale")
ax[2].axhline(1.0, color="#e53e3e", lw=1.4, ls=":")
ax[2].text(0.02, 1.03, "no better than open loop", color="#e53e3e", fontsize=9)
sim_curve = np.interp(f, sim_f, sim_g)
for side, series in res.items():
    g = dict(series)[COMMON]
    for key, mark, size in (("pos_frac", "*", 260), ("rot_frac", "X", 130)):
        v = float(np.clip(g[key], 0.0, 0.99))
        ax[2].scatter([v], [np.interp(v, f, sim_curve)], marker=mark, s=size,
                      color=cols[side], zorder=5, edgecolor="white", linewidth=0.8,
                      label=f"measured, {side} {'position' if key[0]=='p' else 'rotation'}")
ax[2].set_xlabel("shared fraction of the error")
ax[2].set_ylabel("improvement over executing the demo directly")
ax[2].set_title("The loop pays off only above a shared fraction of about 0.5", fontsize=11)
ax[2].set_ylim(0.4, 4.5)
ax[2].legend(fontsize=7.6, loc="upper left")
ax[2].grid(alpha=0.25)

fig.suptitle("Does the self-correcting loop work? Same tracker, two videos, HO-Cap ground truth",
             fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = Path("../../experiments/10_self_correcting_loop/figures/13_shared_bias.png")
fig.savefig(out, dpi=135)
print(f"wrote {out}")
