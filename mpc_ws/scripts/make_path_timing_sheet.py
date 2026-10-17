"""
One-page PDF: path vs timing — what a planner decides, and what it does not.

    python scripts/make_path_timing_sheet.py

Writes docs/path_and_timing.pdf (and .png)
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

os.environ.setdefault("MUJOCO_GL", "egl")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import plant as plant_mod  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs"
INK, BODY, MUTED, LINE, TINT = "#141416", "#2E3136", "#6B6F76", "#D9DBDF", "#F3F3F5"
RED, BLUE, GREEN = "#C44536", "#5B7C99", "#6B8F71"
plt.rcParams["mathtext.fontset"] = "stix"
DISPLAY = {"family": "Playfair Display", "style": "italic"}
SANS = {"family": "Poppins"}
DT = 1e-3


def box(ax, x, y, w, h, title, sub, fill="white", edge=INK, tc=INK, sc=MUTED):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=fill, edgecolor=edge, lw=1.2))
    ax.text(x + w / 2, y + h * 0.60, title, fontsize=10.5, color=tc,
            ha="center", fontweight="bold", **SANS)
    ax.text(x + w / 2, y + h * 0.24, sub, fontsize=7.8, color=sc,
            ha="center", **SANS)


def arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=11, color=color, lw=1.2))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    arm = rm.load("ur5e")
    plant = plant_mod.load("ur5e")
    site = arm.cfg["ee_frame"]

    q0 = np.array(arm.cfg["postures"]["home"], float)
    path = np.array([q0,
                     q0 + [0.30, -0.20, 0.25, 0.10, -0.20, 0.30],
                     q0 + [0.45, -0.10, 0.10, 0.30, -0.40, 0.60],
                     q0 + [0.60, -0.40, 0.50, 0.30, -0.50, 0.80]])

    one, zero = np.ones(1), np.zeros(1)
    T = 2.0
    laws = {
        "quintic": (tj.quintic(zero, one, T, DT), INK),
        "septic": (tj.septic(zero, one, T, DT), GREEN),
        "trapezoidal": (tj.trapezoidal(zero, one, np.array([0.65]),
                                       np.array([1.6]), DT), BLUE),
        "jerk-limited": (tj.jerk_limited(zero, one, np.array([0.65]),
                                         np.array([1.6]), 8.0, DT), RED),
    }
    res = {}
    for n, (law, c) in laws.items():
        tr = tj.reparameterize(path, law, n)
        res[n] = (tr, tj.check_limits(tr, arm), law, c)

    # same path, different total durations -> the 1/T^2 coupling
    durs = np.array([4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.35, 0.25])
    taus, energies = [], []
    for d in durs:
        tr = tj.reparameterize(path, tj.quintic(zero, one, d, DT))
        c = tj.check_limits(tr, arm)
        taus.append(c["peak_tau"]); energies.append(c["energy"])

    # the path in Cartesian space — identical for every timing law
    ref = res["quintic"][0]
    pts = []
    for k in range(0, len(ref.t), 10):
        plant.set_state(ref.q[k]); p, _ = plant.site_pose(site); pts.append(p)
    pts = np.array(pts)

    # =====================================================================
    fig = plt.figure(figsize=(13.333, 7.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 13.333); ax.set_ylim(0, 7.5)
    ax.add_patch(Circle((12.8, 0.25), 2.3, facecolor=TINT, edgecolor="none", zorder=0))

    ax.text(0.7, 6.92, "UR5e  ·  separation of concerns", fontsize=9,
            color=MUTED, **SANS)
    ax.text(0.7, 6.36, "Path and Timing", fontsize=33, color=INK, **DISPLAY)
    ax.plot([0.7, 1.6], [6.16, 6.16], color=INK, lw=1.6)
    ax.text(5.5, 6.34, r"$q(t) \;=\; P\!\left(s(t)\right)$", fontsize=21, color=INK)
    ax.text(5.5, 5.98, "the planner picks P.   the timing law picks s.",
            fontsize=9.5, color=MUTED, **SANS)

    # ---- pipeline --------------------------------------------------------
    y, h = 5.05, 0.70
    box(ax, 0.7, y, 2.45, h, "Motion planner", "collision-free geometry")
    box(ax, 3.55, y, 1.70, h, "path  P(s)", "s from 0 to 1", fill=TINT, edge=LINE)
    box(ax, 5.65, y, 2.45, h, "Timing law", "s(t) — how fast, how smooth")
    box(ax, 8.50, y, 2.05, h, "q, dq, ddq", "a trajectory", fill=TINT, edge=LINE)
    box(ax, 10.95, y, 1.65, h, "Controller", "torque", fill=INK, edge=INK,
        tc="white", sc=LINE)
    for x1, x2 in ((3.15, 3.55), (5.25, 5.65), (8.10, 8.50), (10.55, 10.95)):
        arrow(ax, x1, y + h / 2, x2, y + h / 2)

    ax.text(0.7, 4.76, "knows: obstacles, joint limits, reach        "
                       "does not know: time, inertia, torque",
            fontsize=8, color=MUTED, **SANS)
    ax.text(5.65, 4.76, "knows: velocity / acceleration / jerk limits, duration",
            fontsize=8, color=MUTED, **SANS)

    # ---- (a) the path, unchanged ----------------------------------------
    a = fig.add_axes([0.7 / 13.333, 1.95 / 7.5, 2.5 / 13.333, 2.15 / 7.5])
    a.plot(pts[:, 0], pts[:, 2], lw=2.4, color=INK)
    a.scatter(pts[0, 0], pts[0, 2], s=26, color=INK, zorder=3)
    a.scatter(pts[-1, 0], pts[-1, 2], s=26, facecolor="white",
              edgecolor=INK, zorder=3, lw=1.4)
    a.set_xlabel("x [m]", fontsize=7.5); a.set_ylabel("z [m]", fontsize=8)
    a.tick_params(labelsize=7); a.grid(alpha=.25, lw=.6)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
    ax.text(0.7, 4.30, "the path — identical for all four",
            fontsize=10.5, color=INK, fontweight="bold", **SANS)
    ax.text(0.7, 1.52, "geometry alone. no timing law changes it.",
            fontsize=7.8, color=MUTED, **SANS)

    # ---- (b) timing laws s(t) -------------------------------------------
    a = fig.add_axes([3.95 / 13.333, 1.95 / 7.5, 2.3 / 13.333, 2.15 / 7.5])
    for n, (tr, c, law, col) in res.items():
        a.plot(law.t, law.q[:, 0], lw=1.8, color=col, label=n)
    a.set_xlabel("t [s]", fontsize=7.5); a.set_ylabel("s", fontsize=8)
    a.tick_params(labelsize=7); a.grid(alpha=.25, lw=.6)
    a.legend(fontsize=6.6, frameon=False, loc="lower right")
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
    ax.text(3.95, 4.30, "the timing laws  s(t)", fontsize=10.5, color=INK,
            fontweight="bold", **SANS)
    ax.text(3.95, 1.52, "same start and end. different journeys.",
            fontsize=7.8, color=MUTED, **SANS)

    # ---- (c) what you trade ---------------------------------------------
    a = fig.add_axes([7.0 / 13.333, 1.95 / 7.5, 2.3 / 13.333, 2.15 / 7.5])
    names = list(res.keys())
    metrics = {
        "duration": [res[n][0].duration for n in names],
        "peak tau": [res[n][1]["peak_tau"] for n in names],
        "jerk": [res[n][1]["jerk"] for n in names],
        "energy": [res[n][1]["energy"] for n in names],
    }
    # Normalise by the BEST value, so every bar reads "x times worse than the
    # best option". Normalising by the max (the obvious choice) squashes
    # duration/torque/energy to ~1 and hides the differences that matter.
    norm = {k: np.array(v) / max(np.array(v).min(), 1e-12) for k, v in metrics.items()}
    xs = np.arange(len(metrics))
    w = 0.2
    for i, n in enumerate(names):
        a.bar(xs + (i - 1.5) * w, [norm[k][i] for k in metrics],
              w, color=res[n][3], label=n)
    a.set_xticks(xs); a.set_xticklabels(list(metrics), fontsize=7)
    a.set_ylabel("× worse than best", fontsize=8); a.tick_params(labelsize=7)
    a.set_yscale("log"); a.grid(alpha=.25, lw=.6, axis="y")
    a.axhline(1.0, color=INK, lw=0.9)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    a.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.legend(fontsize=6.4, frameon=False, ncol=2, loc="upper left")
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
    ax.text(7.0, 4.30, "what the choice costs", fontsize=10.5, color=INK,
            fontweight="bold", **SANS)
    ax.text(7.0, 1.52, "1x = best. log scale; jerk spans three decades.",
            fontsize=7.8, color=MUTED, **SANS)

    # ---- (d) the coupling ------------------------------------------------
    a = fig.add_axes([10.25 / 13.333, 1.95 / 7.5, 2.35 / 13.333, 2.15 / 7.5])
    a.loglog(durs, taus, "o-", color=INK, lw=1.7, ms=3.5)
    a.axhline(150, color=RED, ls="--", lw=1)
    a.text(0.27, 168, "150 N·m limit", fontsize=6.5, color=RED)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    a.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4]))
    a.yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 400]))
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    a.set_xlabel("duration T [s]", fontsize=7.5)
    a.set_ylabel("peak |τ| [N·m]", fontsize=8)
    a.tick_params(labelsize=7); a.grid(alpha=.25, lw=.6)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
    ax.text(10.25, 4.30, "why they are not independent", fontsize=10.5,
            color=INK, fontweight="bold", **SANS)
    ax.text(10.25, 1.52, "same path, faster: torque grows as 1/T^2.",
            fontsize=7.8, color=MUTED, **SANS)

    # ---- table -----------------------------------------------------------
    ax.plot([0.7, 12.6], [1.30, 1.30], color=LINE, lw=0.8)
    cols = [0.7, 2.9, 4.0, 5.1, 6.3, 7.6, 9.0]
    hdr = ("timing law", "T [s]", "peak dq", "peak ddq", "peak jerk",
           "peak tau [N.m]", "energy")
    for c, hx in zip(hdr, cols):
        ax.text(hx, 1.06, c, fontsize=8, color=MUTED, **SANS)
    for k, n in enumerate(names):
        tr, chk, _, col = res[n]
        vals = (n, f"{tr.duration:.2f}", f"{chk['peak_dq']:.2f}",
                f"{chk['peak_ddq']:.2f}", f"{chk['jerk']:.0f}",
                f"{chk['peak_tau']:.1f}", f"{chk['energy']:.0f}")
        y = 0.84 - k * 0.175
        for i, (v, hx) in enumerate(zip(vals, cols)):
            ax.text(hx, y, v, fontsize=8, color=col if i == 0 else BODY,
                    fontweight="bold" if i == 0 else "normal",
                    **(SANS if i == 0 else {"family": "monospace"}))

    ax.text(10.0, 0.92, "A planner cannot answer “how fast?”.",
            fontsize=8.5, color=INK, **SANS)
    ax.text(10.0, 0.74, "A timing law cannot answer “around which side?”.",
            fontsize=8.5, color=INK, **SANS)
    ax.text(10.0, 0.50, "MPC blurs the line: it optimises both at once,",
            fontsize=8, color=MUTED, **SANS)
    ax.text(10.0, 0.34, "over a horizon, under constraints.",
            fontsize=8, color=MUTED, **SANS)

    ax.text(0.7, 0.08, "IIT Mandi  ·  Group 02  ·  Anish Kumar", fontsize=8.5,
            color=INK, **SANS)

    for ext in ("pdf", "png"):
        p = OUT / f"path_and_timing.{ext}"
        fig.savefig(p, facecolor="white")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
