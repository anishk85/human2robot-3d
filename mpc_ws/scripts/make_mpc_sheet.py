"""
One-page PDF: nonlinear MPC — formulation, where it wins, where it does not.

    python scripts/make_mpc_sheet.py

Writes docs/model_predictive_control.pdf (and .png)
"""
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

os.environ.setdefault("MUJOCO_GL", "egl")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import control as ctl  # noqa: E402
from src import mpc as M  # noqa: E402
from src import plant as pm  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs"
INK, BODY, MUTED, LINE, TINT = "#141416", "#2E3136", "#6B6F76", "#D9DBDF", "#F3F3F5"
RED, BLUE, GREEN = "#C44536", "#5B7C99", "#6B8F71"
plt.rcParams["mathtext.fontset"] = "stix"
DISPLAY = {"family": "Playfair Display", "style": "italic"}
SANS = {"family": "Poppins"}

# Measured earlier in this session; regenerating them costs ~20 min of solves.
RATE_SWEEP = [(50, 2.43e-4), (100, 1.69e-4), (250, 1.54e-4), (500, 1.55e-4)]
CT_T1 = 2.11e-5
TASKS = [
    ("A  torque limit", "settling [s]", 0.340, 0.320, "2.4 % clipped", "0 % clipped"),
    ("B  velocity limit", "peak dq [rad/s]", 4.36, 3.14, "OVER 3.14 limit", "at the limit"),
    ("C  obstacle", "min distance [m]", 0.0001, 0.1300, "COLLIDES", "clears (r = 0.13)"),
]
SOLVE_MS = [(1, 109), (2, 184), (4, 288), (60, 285)]
OBS_ITERS = [(4, 0.114), (15, 0.130), (40, 0.130)]


def video_frame() -> Path | None:
    """Pull the closest-approach frame out of the obstacle video."""
    mp4 = ROOT / "data/videos/C_obstacle.mp4"
    if not mp4.exists():
        return None
    out = ROOT / "data/videos/_C50.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4),
                    "-vf", "select=eq(n\\,50)", "-vframes", "1", str(out)],
                   check=False)
    return out if out.exists() else None


def main() -> None:
    OUT.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(13.333, 7.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 13.333); ax.set_ylim(0, 7.5)
    ax.add_patch(Circle((12.8, 0.25), 2.3, facecolor=TINT, edgecolor="none", zorder=0))

    ax.text(0.7, 6.95, "UR5e  ·  nonlinear MPC on the full rigid-body dynamics",
            fontsize=9, color=MUTED, **SANS)
    ax.text(0.7, 6.38, "Model Predictive Control", fontsize=31, color=INK, **DISPLAY)
    ax.plot([0.7, 1.6], [6.18, 6.18], color=INK, lw=1.6)

    # ---- the OCP ---------------------------------------------------------
    ax.text(5.9, 6.55, r"$\min_{X,U}\ \sum_{k=0}^{N-1}\|x_k-x^{ref}_k\|^2_Q"
                       r"+\|\tau_k\|^2_R \;+\; \|x_N-x^{ref}_N\|^2_P$",
            fontsize=13.5, color=INK)
    ax.text(5.9, 6.18, r"$\text{s.t.}\quad x_{k+1}=F(x_k,\tau_k),\quad "
                       r"q_{\min}\!\leq\! q_k\!\leq\! q_{\max},\ "
                       r"|\dot q_k|\!\leq\!\dot q_{\max},\ "
                       r"|\tau_k|\!\leq\!\tau_{\max}$",
            fontsize=12, color=BODY)
    ax.text(5.9, 5.84, r"apply $\tau_0$, discard the rest, re-measure, repeat",
            fontsize=10, color=MUTED)

    # ---- method strip ----------------------------------------------------
    y, h = 5.08, 0.52
    items = [("NONLINEAR", "no linearisation;\nfull M, C, g", 0.7, 1.75),
             ("MULTIPLE SHOOTING", "every x_k a variable,\ndefect constraints", 2.65, 2.35),
             ("RK4", "per interval", 5.20, 1.15),
             ("NON-CONVEX NLP", "372 vars, 252 eq,\n21 obstacle ineq", 6.55, 2.10),
             ("IPOPT", "interior point,\nexact Hessian", 8.85, 1.65),
             ("WARM START", "shift previous\nsolution", 10.70, 1.70)]
    for title, sub, x, w in items:
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.03,rounding_size=0.06",
                                    facecolor="white", edgecolor=INK, lw=1.0))
        ax.text(x + w / 2, y + h * 0.62, title, fontsize=8, ha="center",
                color=INK, fontweight="bold", **SANS)
        ax.text(x + w / 2, y + h * 0.16, sub.replace("\n", "  "), fontsize=6.6,
                ha="center", color=MUTED, **SANS)

    # ---- (a) where it wins ----------------------------------------------
    ax.text(0.7, 4.72, "where MPC wins", fontsize=11, color=INK,
            fontweight="bold", **SANS)
    ax.text(0.7, 4.48, "constraints the other controllers cannot represent at all",
            fontsize=8, color=MUTED, **SANS)
    cols = [0.7, 2.45, 4.05, 5.15, 6.35]
    for c, t in zip(cols, ("task", "metric", "comp. torque", "MPC", "")):
        ax.text(c, 4.22, t, fontsize=8, color=MUTED, **SANS)
    for i, (task, metric, v_ct, v_mpc, n_ct, n_mpc) in enumerate(TASKS):
        yy = 3.95 - i * 0.42
        ax.text(cols[0], yy, task, fontsize=8.5, color=INK, fontweight="bold", **SANS)
        ax.text(cols[1], yy, metric, fontsize=8, color=MUTED, **SANS)
        ax.text(cols[2], yy, f"{v_ct:.4g}", fontsize=8.5, color=RED, family="monospace")
        ax.text(cols[3], yy, f"{v_mpc:.4g}", fontsize=8.5, color=INK, family="monospace")
        ax.text(cols[2], yy - 0.17, n_ct, fontsize=6.8, color=RED, **SANS)
        ax.text(cols[3], yy - 0.17, n_mpc, fontsize=6.8, color=GREEN, **SANS)

    # ---- (b) the obstacle frame -----------------------------------------
    frame = video_frame()
    if frame is not None:
        import matplotlib.image as mpimg
        img = mpimg.imread(frame)
        iax = fig.add_axes([7.35 / 13.333, 2.46 / 7.5, 5.15 / 13.333, 1.90 / 7.5])
        iax.imshow(img); iax.axis("off")
        ax.text(7.35, 4.68, "C - the same reference, two outcomes",
                fontsize=11, color=INK, fontweight="bold", **SANS)
        ax.text(7.35, 4.46, "the reference drives the tool through the sphere",
                fontsize=8, color=MUTED, **SANS)

    ax.plot([0.7, 12.6], [2.28, 2.28], color=LINE, lw=0.8)

    # ---- (c) where it does NOT win --------------------------------------
    a = fig.add_axes([0.7 / 13.333, 1.06 / 7.5, 2.45 / 13.333, 0.92 / 7.5])
    hz = [r[0] for r in RATE_SWEEP]; err = [r[1] for r in RATE_SWEEP]
    a.semilogx(hz, np.array(err) * 1e3, "o-", color=INK, lw=1.7, ms=4,
               label="MPC")
    a.axhline(CT_T1 * 1e3, color=RED, ls="--", lw=1.2, label="computed torque")
    a.set_xlabel("MPC solve rate [Hz]", fontsize=7.5, labelpad=1)
    a.set_ylabel("EE RMSE [mm]", fontsize=7.5)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    a.xaxis.set_major_locator(FixedLocator([50, 100, 250, 500]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.tick_params(labelsize=6.8); a.grid(alpha=.22, lw=.6)
    a.legend(fontsize=6.4, frameon=False)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
    ax.text(0.7, 2.06, "where it does NOT win", fontsize=11, color=INK,
            fontweight="bold", **SANS)
    ax.text(0.7, 0.60, "T1, easy tracking, exact model, no active constraint.",
            fontsize=7.6, color=MUTED, **SANS)
    ax.text(0.7, 0.44, "Matching CT's 500 Hz gains only 1.6x, then plateaus.",
            fontsize=7.6, color=MUTED, **SANS)
    ax.text(0.7, 0.28, "Not a rate handicap — structural.", fontsize=7.6,
            color=MUTED, **SANS)

    # ---- (d) iterations: tracking vs constraints ------------------------
    a = fig.add_axes([3.70 / 13.333, 1.06 / 7.5, 2.30 / 13.333, 0.92 / 7.5])
    it = [r[0] for r in SOLVE_MS]; ms = [r[1] for r in SOLVE_MS]
    a.plot(it, ms, "o-", color=INK, lw=1.7, ms=4)
    a.set_xscale("log")
    a.set_xlabel("IPOPT max_iter", fontsize=7.5, labelpad=1)
    a.set_ylabel("solve time [ms]", fontsize=7.5)
    a.tick_params(labelsize=6.8); a.grid(alpha=.22, lw=.6)
    a2 = a.twinx()
    oi = [r[0] for r in OBS_ITERS]; od = [r[1] for r in OBS_ITERS]
    a2.plot(oi, od, "s--", color=RED, lw=1.5, ms=4)
    a2.axhline(0.130, color=RED, ls=":", lw=0.9)
    a2.set_ylabel("min dist [m]", fontsize=7.5, color=RED)
    a2.tick_params(labelsize=6.8, colors=RED)
    for sp in ("top",): a.spines[sp].set_visible(False); a2.spines[sp].set_visible(False)
    ax.text(3.70, 2.06, "how much solving is enough?", fontsize=11, color=INK,
            fontweight="bold", **SANS)
    ax.text(3.70, 0.60, "Tracking: identical from 1 to 60 iterations.",
            fontsize=7.6, color=MUTED, **SANS)
    ax.text(3.70, 0.44, "Constraints (red): 4 iterations VIOLATES the obstacle,",
            fontsize=7.6, color=MUTED, **SANS)
    ax.text(3.70, 0.28, "15 sits exactly on it. Feedback cannot undo a collision.",
            fontsize=7.6, color=MUTED, **SANS)

    # ---- (e) status panel ------------------------------------------------
    vx = 6.75
    ax.add_patch(FancyBboxPatch((vx, 0.42), 2.95, 1.62,
                                boxstyle="round,pad=0.06,rounding_size=0.06",
                                facecolor="white", edgecolor=LINE, lw=1.0))
    ax.text(vx + 0.22, 1.80, "REAL-TIME STATUS", fontsize=8, color=MUTED, **SANS)
    for k, (lab, val) in enumerate([("best measured", "7.8 Hz"),
                                    ("target", "100 Hz"),
                                    ("bottleneck", "derivatives"),
                                    ("next step", "acados")]):
        yy = 1.52 - k * 0.27
        ax.text(vx + 0.22, yy, lab, fontsize=8, color=BODY, **SANS)
        ax.text(vx + 2.73, yy, val, fontsize=8, color=INK, ha="right",
                family="monospace")
    ax.text(vx + 0.22, 0.52, "~150k-node graph evaluated from Python.",
            fontsize=7, color=MUTED, **SANS)

    # ---- (f) the claim ---------------------------------------------------
    vx = 10.00
    ax.add_patch(FancyBboxPatch((vx, 0.42), 2.6, 1.62,
                                boxstyle="round,pad=0.06,rounding_size=0.06",
                                facecolor=INK, edgecolor=INK, lw=1.0))
    ax.text(vx + 0.22, 1.80, "THE CLAIM", fontsize=8, color=LINE, **SANS)
    for k, ln in enumerate(["MPC is not a better", "tracker.",
                            "", "It is the only one that", "can be told a limit."]):
        ax.text(vx + 0.22, 1.52 - k * 0.25, ln, fontsize=9, color="white", **SANS)

    ax.text(10.0, 0.18, "IIT Mandi  ·  Group 02  ·  Anish Kumar", fontsize=8,
            color=MUTED, **SANS)

    for ext in ("pdf", "png"):
        p = OUT / f"model_predictive_control.{ext}"
        fig.savefig(p, facecolor="white")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
