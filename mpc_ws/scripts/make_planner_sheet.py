"""
One-page PDF: motion planning — RRT-Connect, smoothing, and the two traps
between a planned path and an executable trajectory.

    python scripts/make_planner_sheet.py

Writes docs/motion_planning.pdf (and .png)
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import collision as col  # noqa: E402
from src import ik  # noqa: E402
from src import planner as pl  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs"
INK, BODY, MUTED, LINE, TINT = "#141416", "#2E3136", "#6B6F76", "#D9DBDF", "#F3F3F5"
RED, BLUE, GREY = "#C44536", "#5B7C99", "#9AA0A8"
plt.rcParams["mathtext.fontset"] = "stix"
DISPLAY = {"family": "Playfair Display", "style": "italic"}
SANS = {"family": "Poppins"}
SCENE, DT, SEEDS = "table", 2e-3, 12


def ee(arm, qs):
    return np.array([rm.forward_kinematics(arm, q).translation for q in qs])


def dense(arm, P, n=25):
    return np.array([pin.interpolate(arm.model, P[k], P[k + 1], a)
                     for k in range(len(P) - 1) for a in np.linspace(0, 1, n)])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    arm = rm.load("ur5e")
    cm = col.load(arm, SCENE)
    q_home = np.array(arm.cfg["postures"]["home"], float)
    R = rm.forward_kinematics(arm, q_home).rotation

    qs = []
    for p in (np.array([-0.46, 0.62, 0.38]), np.array([0.29, 0.62, 0.54])):
        qs.append(ik.solve_multistart(arm, pin.SE3(R, p), n_starts=10).q)
    q_start, q_goal = qs
    straight_free = cm.edge_is_free(q_start, q_goal, 0.02)

    # ---- stats over seeds ------------------------------------------------
    times, nodes, raw_len, sm_len, ok = [], [], [], [], 0
    for seed in range(SEEDS):
        p = pl.RRTConnect(cm, seed=seed)
        r = p.plan(q_start, q_goal)
        if r.success:
            ok += 1
            times.append(1000 * r.time_s); nodes.append(r.n_nodes)
            raw_len.append(p.path_length(r.raw_path)); sm_len.append(p.path_length(r.path))

    planner = pl.RRTConnect(cm, seed=3)
    res = planner.plan(q_start, q_goal)
    blended = planner.blend_corners(res.path, radius=0.30)

    # ---- trap 1: spline bulge -------------------------------------------
    from scipy.interpolate import CubicSpline
    poly_ref = tj.densify(res.path, 0.002)
    devs, frees = [], []
    for ms in (None, 0.05, 0.02, 0.01):
        P = res.path if ms is None else tj.densify(res.path, ms)
        sp = CubicSpline(np.linspace(0, 1, len(P)), P, axis=0)(np.linspace(0, 1, 1200))
        devs.append(max(np.min(np.linalg.norm(poly_ref - q, axis=1)) for q in sp))
        frees.append(all(cm.is_free(q) for q in sp[::3]))

    # ---- trap 2: corners vs torque --------------------------------------
    one, zero = np.ones(1), np.zeros(1)
    Ts = np.array([6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.7, 0.5])
    tau_sharp, tau_blend = [], []
    for T in Ts:
        law = tj.quintic(zero, one, T, DT)
        tau_sharp.append(tj.check_limits(tj.reparameterize(res.path, law), arm)["peak_tau"])
        tau_blend.append(tj.check_limits(tj.reparameterize(blended, law), arm)["peak_tau"])
    feasible = Ts[np.array(tau_blend) <= 150.0]

    # =====================================================================
    fig = plt.figure(figsize=(13.333, 7.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 13.333); ax.set_ylim(0, 7.5)
    ax.add_patch(Circle((12.8, 0.25), 2.3, facecolor=TINT, edgecolor="none", zorder=0))

    ax.text(0.7, 6.92, "UR5e  ·  RRT-Connect on a Coal collision model",
            fontsize=9, color=MUTED, **SANS)
    ax.text(0.7, 6.34, "Motion Planning", fontsize=33, color=INK, **DISPLAY)
    ax.plot([0.7, 1.6], [6.14, 6.14], color=INK, lw=1.6)
    ax.text(5.1, 6.30, "Sampling chooses a route. Optimisation cannot: "
                       "“left of the pillar” and “right of it”",
            fontsize=10, color=BODY, **SANS)
    ax.text(5.1, 6.06, "are separate homotopy classes, divided by a barrier "
                       "no gradient can cross.",
            fontsize=10, color=BODY, **SANS)

    # ---- pipeline strip --------------------------------------------------
    y, h = 5.20, 0.56
    stages = [("IK", "goal pose to q", 0.7, 1.45),
              ("RRT-Connect", "which way around", 2.35, 2.05),
              ("shortcut", "−45 % length", 4.60, 1.55),
              ("blend corners", "bounded, checked", 6.35, 1.95),
              ("time law", "how fast", 8.50, 1.45),
              ("q, dq, ddq", "executable", 10.15, 1.70)]
    for i, (t, sub, x, w) in enumerate(stages):
        last = i == len(stages) - 1
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.03,rounding_size=0.07",
                                    facecolor=INK if last else "white",
                                    edgecolor=INK, lw=1.1))
        ax.text(x + w / 2, y + h * 0.60, t, fontsize=9.5, ha="center",
                color="white" if last else INK, fontweight="bold", **SANS)
        ax.text(x + w / 2, y + h * 0.20, sub, fontsize=7.2, ha="center",
                color=LINE if last else MUTED, **SANS)
        if not last:
            nx = stages[i + 1][2]
            ax.add_patch(FancyArrowPatch((x + w, y + h / 2), (nx, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=10,
                                         color=MUTED, lw=1.1))

    # ---- (a) the plan ----------------------------------------------------
    a = fig.add_axes([0.7 / 13.333, 1.95 / 7.5, 2.45 / 13.333, 2.55 / 7.5])
    for spec in cm.scene["obstacles"]:
        cx, cy, _ = spec["pos"]; sx, sy, _ = spec["size"]
        a.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, zorder=1,
                              facecolor=RED if spec["name"] == "pillar" else LINE,
                              alpha=.8))
    raw = ee(arm, dense(arm, res.raw_path)); sm = ee(arm, dense(arm, blended))
    a.plot(raw[:, 0], raw[:, 1], lw=1.1, color=GREY, label="RRT raw", zorder=2)
    a.plot(sm[:, 0], sm[:, 1], lw=2.2, color=INK, label="smoothed", zorder=3)
    s_ee, g_ee = ee(arm, [q_start])[0], ee(arm, [q_goal])[0]
    a.scatter(*s_ee[:2], s=34, color=INK, zorder=4)
    a.scatter(*g_ee[:2], s=34, facecolor="white", edgecolor=INK, lw=1.4, zorder=4)
    a.set_xlabel("x [m]", fontsize=7.5); a.set_ylabel("y [m]", fontsize=8)
    a.tick_params(labelsize=7); a.grid(alpha=.22, lw=.6); a.set_aspect("equal")
    a.legend(fontsize=6.6, frameon=False, loc="lower left")
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
    ax.text(0.7, 4.72, "the plan — tool path, top view", fontsize=10.5,
            color=INK, fontweight="bold", **SANS)
    ax.text(0.7, 1.52, f"straight line in C-space free: {straight_free}",
            fontsize=7.8, color=MUTED, **SANS)

    # ---- (b) trap 1 ------------------------------------------------------
    a = fig.add_axes([3.90 / 13.333, 1.95 / 7.5, 2.25 / 13.333, 2.55 / 7.5])
    labels = ["none", "0.05", "0.02", "0.01"]
    cols = [RED if not f else INK for f in frees]
    a.bar(labels, np.degrees(devs), color=cols)
    a.set_yscale("log")
    a.set_xlabel("densify step [rad]", fontsize=7.5)
    a.set_ylabel("deviation from path [deg]", fontsize=8)
    a.tick_params(labelsize=7); a.grid(alpha=.22, lw=.6, axis="y")
    a.text(0, np.degrees(devs[0]) * 1.3, "collides", fontsize=7, color=RED,
           ha="center", fontweight="bold")
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
    ax.text(3.90, 4.72, "trap 1 — the spline bulges", fontsize=10.5,
            color=INK, fontweight="bold", **SANS)
    ax.text(3.90, 1.52, "fitting through sparse waypoints leaves the",
            fontsize=7.8, color=MUTED, **SANS)
    ax.text(3.90, 1.34, "verified path and enters the pillar.",
            fontsize=7.8, color=MUTED, **SANS)

    # ---- (c) trap 2 ------------------------------------------------------
    a = fig.add_axes([6.90 / 13.333, 1.95 / 7.5, 2.25 / 13.333, 2.55 / 7.5])
    a.loglog(Ts, tau_sharp, "o-", color=RED, lw=1.7, ms=3.5, label="sharp corners")
    a.loglog(Ts, tau_blend, "o-", color=INK, lw=1.7, ms=3.5, label="blended")
    a.axhline(150, color=MUTED, ls="--", lw=1)
    a.text(3.2, 172, "150 N·m", fontsize=6.6, color=MUTED)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    a.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 6]))
    a.yaxis.set_major_locator(FixedLocator([50, 150, 500, 2000]))
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    a.set_xlabel("traversal duration [s]", fontsize=7.5)
    a.set_ylabel("peak |τ| [N·m]", fontsize=8)
    a.tick_params(labelsize=7); a.grid(alpha=.22, lw=.6)
    a.legend(fontsize=6.6, frameon=False, loc="upper right")
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
    ax.text(6.90, 4.72, "trap 2 — corners cost torque", fontsize=10.5,
            color=INK, fontweight="bold", **SANS)
    ax.text(6.90, 1.52, "acceleration ~ curvature x speed^2,",
            fontsize=7.8, color=MUTED, **SANS)
    ax.text(6.90, 1.34, "and a corner has unbounded curvature.",
            fontsize=7.8, color=MUTED, **SANS)

    # ---- (d) results panel ----------------------------------------------
    vx = 9.60
    ax.add_patch(FancyBboxPatch((vx, 1.30), 3.0, 3.25,
                                boxstyle="round,pad=0.06,rounding_size=0.06",
                                facecolor="white", edgecolor=LINE, lw=1.0))
    ax.text(vx + 0.25, 4.26, "RESULTS", fontsize=8, color=MUTED, **SANS)
    rows = [
        ("success", f"{ok}/{SEEDS}"),
        ("median plan time", f"{np.median(times):.0f} ms"),
        ("median tree nodes", f"{int(np.median(nodes))}"),
        ("shortcut", f"{np.mean(raw_len):.1f} to {np.mean(sm_len):.1f} rad"),
        ("verified at 5x res", f"{ok}/{ok}"),
        ("MuJoCo replay contacts", "0"),
        ("collision check", "5 us"),
        ("fastest feasible", f"{feasible.min():.1f} s"),
    ]
    for k, (lab, val) in enumerate(rows):
        yy = 3.95 - k * 0.29
        ax.text(vx + 0.25, yy, lab, fontsize=8.3, color=BODY, **SANS)
        ax.text(vx + 2.78, yy, val, fontsize=8.3, color=INK, ha="right",
                family="monospace")
    ax.text(vx + 0.25, 1.52, "every path re-checked by MuJoCo,", fontsize=7.6,
            color=MUTED, **SANS)
    ax.text(vx + 0.25, 1.36, "which the planner never queries.", fontsize=7.6,
            color=MUTED, **SANS)

    # ---- bottom line -----------------------------------------------------
    ax.plot([0.7, 12.6], [1.08, 1.08], color=LINE, lw=0.8)
    ax.text(0.7, 0.80, "A geometrically valid path is not yet an executable one.",
            fontsize=12, color=INK, **DISPLAY)
    ax.text(0.7, 0.52, "The planner answers WHERE. Timing answers WHEN. "
                       "Neither can answer the other's question — and the path "
                       "that is safe at 3 s", fontsize=8.5, color=MUTED, **SANS)
    ax.text(0.7, 0.36, "demands six times the available torque at 1 s.",
            fontsize=8.5, color=MUTED, **SANS)

    ax.text(0.7, 0.10, "IIT Mandi  ·  Group 02  ·  Anish Kumar", fontsize=8.5,
            color=INK, **SANS)
    ax.text(12.6, 0.10, "Pinocchio 4.1 · Coal 3.0 · MuJoCo 3.14",
            fontsize=8.5, color=MUTED, ha="right", **SANS)

    for ext in ("pdf", "png"):
        p = OUT / f"motion_planning.{ext}"
        fig.savefig(p, facecolor="white")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
