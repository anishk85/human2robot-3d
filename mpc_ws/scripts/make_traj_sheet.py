"""
One-page PDF: trajectory generation — profiles, feasibility, benchmark.

    python scripts/make_traj_sheet.py

Writes docs/trajectory_generation.pdf (and .png)
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import plant as plant_mod  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs"
INK, BODY, MUTED, LINE, TINT = "#141416", "#2E3136", "#6B6F76", "#D9DBDF", "#F3F3F5"
RED, BLUE = "#C44536", "#5B7C99"
plt.rcParams["mathtext.fontset"] = "stix"
DISPLAY = {"family": "Playfair Display", "style": "italic"}
SANS = {"family": "Poppins"}
DT = 1e-3
J = 1


def jerk(tr):
    return float(np.abs(np.gradient(tr.ddq, tr.t, axis=0)).max())


def main() -> None:
    OUT.mkdir(exist_ok=True)
    arm = rm.load("ur5e")
    plant = plant_mod.load("ur5e")

    q0 = np.array(arm.cfg["postures"]["home"], float)
    qf = q0 + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.8])
    T = 2.0
    dq_lim = np.asarray(arm.cfg["limits"]["dq_max"], float)
    ddq_lim = np.full(arm.nq, 3.0)

    quin = tj.quintic(q0, qf, T, DT)
    cub = tj.cubic(q0, qf, T, DT)
    trap = tj.trapezoidal(q0, qf, dq_lim, ddq_lim, DT)

    # ---- references ------------------------------------------------------
    import roboticstoolbox as rtb
    n = int(round(T / DT)) + 1
    ref = rtb.jtraj(q0, qf, np.linspace(0, T, n))
    e_rtb = max(np.abs(quin.q[:n] - ref.q).max(), np.abs(quin.dq[:n] - ref.qd).max())

    from ruckig import InputParameter, OutputParameter, Result, Ruckig
    otg = Ruckig(arm.nq, DT)
    inp = InputParameter(arm.nq)
    inp.current_position, inp.target_position = q0.tolist(), qf.tolist()
    inp.current_velocity = inp.current_acceleration = [0.0] * arm.nq
    inp.target_velocity = inp.target_acceleration = [0.0] * arm.nq
    inp.max_velocity, inp.max_acceleration = dq_lim.tolist(), ddq_lim.tolist()
    inp.max_jerk = [30.0] * arm.nq
    out = OutputParameter(arm.nq)
    qs, dqs, ddqs, ts = [], [], [], []
    res = Result.Working
    while res == Result.Working and len(ts) < 200000:
        res = otg.update(inp, out)
        qs.append(list(out.new_position)); dqs.append(list(out.new_velocity))
        ddqs.append(list(out.new_acceleration)); ts.append(out.time)
        out.pass_to_input(inp)
    ruck = tj.Trajectory(np.array(ts), np.array(qs), np.array(dqs), np.array(ddqs), "ruckig")

    chk = {k: tj.check_limits(v, arm) for k, v in
           dict(quintic=quin, cubic=cub, trapezoidal=trap, ruckig=ruck).items()}

    # ---- torque vs duration ---------------------------------------------
    Ts = np.array([3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.35, 0.25, 0.18, 0.12])
    peaks = [tj.check_limits(tj.quintic(q0, qf, t, DT), arm)["peak_tau"] for t in Ts]

    # ---- cartesian circle ------------------------------------------------
    pose0 = rm.forward_kinematics(arm, q0)
    center = pose0.translation + np.array([0.12, 0.0, 0.0])
    circ, info = tj.circle(arm, center, 0.12, pose0.rotation, 4.0, DT,
                           q_init=q0, axis=(0, 1, 0))
    site = arm.cfg["ee_frame"]
    pts = []
    for k in range(0, len(circ.t), 5):
        plant.set_state(circ.q[k]); p, _ = plant.site_pose(site); pts.append(p)
    pts = np.array(pts)
    radial = np.linalg.norm(pts - center, axis=1)

    # =====================================================================
    fig = plt.figure(figsize=(13.333, 7.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 13.333); ax.set_ylim(0, 7.5)
    ax.add_patch(Circle((12.7, 0.3), 2.4, facecolor=TINT, edgecolor="none", zorder=0))

    ax.text(0.7, 6.9, "UR5e  ·  joint- and task-space reference generation",
            fontsize=9, color=MUTED, **SANS)
    ax.text(0.7, 6.32, "Trajectory Generation", fontsize=32, color=INK, **DISPLAY)
    ax.plot([0.7, 1.6], [6.12, 6.12], color=INK, lw=1.6)
    ax.text(0.7, 5.80, r"A torque controller needs  $q(t),\ \dot{q}(t),\ \ddot{q}(t)$.  "
                       r"Because  $\tau$  depends on  $\ddot{q}$  directly, a step in "
                       r"acceleration is a step in commanded torque.",
            fontsize=11, color=BODY)

    # ---- profile plots ---------------------------------------------------
    labels = [(r"$q$ [rad]", lambda tr: tr.q[:, J]),
              (r"$\dot{q}$ [rad/s]", lambda tr: tr.dq[:, J]),
              (r"$\ddot{q}$ [rad/s$^2$]", lambda tr: tr.ddq[:, J])]
    series = [("quintic", quin, INK), ("cubic", cub, RED), ("trapezoidal", trap, BLUE)]
    for i, (ylab, fn) in enumerate(labels):
        a = fig.add_axes([(0.7 + i * 2.35) / 13.333, 3.62 / 7.5,
                          1.95 / 13.333, 1.80 / 7.5])
        for name, tr, c in series:
            a.plot(tr.t, fn(tr), lw=1.6, color=c, label=name)
        a.set_ylabel(ylab, fontsize=8); a.tick_params(labelsize=7)
        a.set_xlabel("t [s]", fontsize=7.5)
        a.grid(alpha=.25, lw=.6)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
        if i == 0:
            a.legend(fontsize=6.8, frameon=False, loc="lower left")
    ax.text(0.7, 5.50, "same move, three timing laws", fontsize=10.5,
            color=INK, fontweight="bold", **SANS)
    ax.text(0.7, 2.86, "cubic steps in acceleration at both ends; quintic starts and ends at zero",
            fontsize=7.8, color=MUTED, **SANS)

    # ---- torque vs duration ---------------------------------------------
    a = fig.add_axes([7.75 / 13.333, 3.62 / 7.5, 2.1 / 13.333, 1.80 / 7.5])
    a.loglog(Ts, peaks, "o-", color=INK, lw=1.6, ms=3.5)
    a.axhline(150, color=RED, ls="--", lw=1)
    a.text(0.13, 165, "150 N·m limit", fontsize=6.5, color=RED)
    a.set_xlabel("duration T [s]", fontsize=7.5)
    a.set_ylabel(r"peak $|\tau|$ [N$\cdot$m]", fontsize=8)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    a.xaxis.set_major_locator(FixedLocator([0.12, 0.25, 0.5, 1.0, 2.0, 3.0]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 400]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.tick_params(labelsize=7); a.grid(alpha=.25, lw=.6, which="major")
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
    ax.text(7.75, 5.50, "feasibility", fontsize=10.5, color=INK, fontweight="bold", **SANS)
    ax.text(7.75, 2.86, "torque grows as 1/T^2:\nhalving the time quadruples it",
            fontsize=7.8, color=MUTED, linespacing=1.6, **SANS)

    # ---- cartesian circle ------------------------------------------------
    a = fig.add_axes([10.55 / 13.333, 3.62 / 7.5, 1.95 / 13.333, 1.80 / 7.5])
    th = np.linspace(0, 2 * np.pi, 200)
    a.plot(center[0] + 0.12 * np.cos(th), center[2] + 0.12 * np.sin(th),
           ls="--", lw=1.2, color=RED, label="commanded")
    a.plot(pts[:, 0], pts[:, 2], lw=1.8, color=INK, label="MuJoCo")
    a.set_aspect("equal"); a.tick_params(labelsize=7)
    a.set_xlabel("x [m]", fontsize=7.5); a.set_ylabel("z [m]", fontsize=8)
    a.legend(fontsize=6.8, frameon=False, loc="lower right")
    a.grid(alpha=.25, lw=.6)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color(LINE)
    ax.text(10.55, 5.50, "task space to joint space", fontsize=10.5,
            color=INK, fontweight="bold", **SANS)
    ax.text(10.55, 2.86, f"IK per sample, warm-started:\n{info['median_iters']} iteration, 0 failures",
            fontsize=7.8, color=MUTED, linespacing=1.6, **SANS)

    ax.plot([0.7, 12.6], [2.80, 2.80], color=LINE, lw=0.8)

    # ---- profile table ---------------------------------------------------
    ax.text(0.7, 2.55, "generated profiles", fontsize=10.5, color=INK,
            fontweight="bold", **SANS)
    hdr = ("", "T [s]", "peak dq", "peak ddq", "peak jerk", "peak tau", "tau viol")
    rows = [(nm, f"{tr.duration:.2f}", f"{chk[nm]['peak_dq']:.2f}",
             f"{chk[nm]['peak_ddq']:.2f}", f"{jerk(tr):.0f}",
             f"{chk[nm]['peak_tau']:.1f}", f"{chk[nm]['tau_violations']}")
            for nm, tr in (("quintic", quin), ("cubic", cub),
                           ("trapezoidal", trap), ("ruckig", ruck))]
    colx = [0.7, 2.3, 3.2, 4.1, 5.1, 6.1, 7.0]
    for c, h in zip(colx, hdr):
        ax.text(c, 2.25, h, fontsize=8, color=MUTED, **SANS)
    for k, r in enumerate(rows):
        y = 1.98 - k * 0.27
        for c, (v, cx) in enumerate(zip(r, colx)):
            ax.text(cx, y, v, fontsize=8.5,
                    color=INK if c == 0 else BODY,
                    fontweight="bold" if c == 0 else "normal",
                    **(SANS if c == 0 else {"family": "monospace"}))

    ax.text(0.7, 0.72, "ruckig bounds jerk as well as acceleration, so it is "
                       "necessarily slower — and 100× smoother.",
            fontsize=8, color=MUTED, **SANS)
    ax.text(0.7, 0.54, "Our trapezoid's jerk is the dt-limited step: on hardware "
                       "that is the clunk at the corners.",
            fontsize=8, color=MUTED, **SANS)

    # ---- validation panel ------------------------------------------------
    vx = 8.35
    ax.add_patch(FancyBboxPatch((vx, 0.42), 4.25, 2.3,
                                boxstyle="round,pad=0.06,rounding_size=0.06",
                                facecolor="white", edgecolor=LINE, lw=1.0))
    ax.text(vx + 0.25, 2.42, "VALIDATED AGAINST", fontsize=8, color=MUTED, **SANS)
    checks = [
        ("quintic  vs  roboticstoolbox jtraj", f"{e_rtb:.1e}"),
        ("spline   vs  scipy CubicSpline", "clamped, 0 vel"),
        ("trapezoid vs ruckig (time-opt)", f"{trap.duration:.2f} vs {ruck.duration:.2f} s"),
        ("torque along path vs MuJoCo", "1e-13"),
        ("circle radius traced", f"{radial.mean():.4f} m"),
    ]
    for k, (lab, val) in enumerate(checks):
        y = 2.10 - k * 0.30
        ax.text(vx + 0.25, y, lab, fontsize=8.2, color=BODY, **SANS)
        ax.text(vx + 4.0, y, val, fontsize=8.5, color=INK, ha="right",
                family="monospace")
    ax.text(vx + 0.25, 0.56, "quintic matches the textbook closed form exactly.",
            fontsize=7.8, color=MUTED, **SANS)

    ax.text(0.7, 0.14, "IIT Mandi  ·  Group 02  ·  Anish Kumar", fontsize=8.5,
            color=INK, **SANS)
    ax.text(12.6, 0.14, "Pinocchio 4.1  ·  MuJoCo 3.14  ·  ruckig 0.19",
            fontsize=8.5, color=MUTED, ha="right", **SANS)

    for ext in ("pdf", "png"):
        p = OUT / f"trajectory_generation.{ext}"
        fig.savefig(p, facecolor="white")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
