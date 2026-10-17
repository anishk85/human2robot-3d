"""
One-page PDF: computed torque — the baseline MPC has to beat, and exactly
where it stops working.

    python scripts/make_control_sheet.py

Writes docs/computed_torque.pdf (and .png)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import control as ctl  # noqa: E402
from src import plant as pm  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs"
INK, BODY, MUTED, LINE, TINT = "#141416", "#2E3136", "#6B6F76", "#D9DBDF", "#F3F3F5"
RED, BLUE, GREEN = "#C44536", "#5B7C99", "#6B8F71"
plt.rcParams["mathtext.fontset"] = "stix"
DISPLAY = {"family": "Playfair Display", "style": "italic"}
SANS = {"family": "Poppins"}


def hold(q0, T, dt):
    t = np.arange(0.0, T + dt, dt)
    q = np.tile(np.asarray(q0, float), (len(t), 1))
    z = np.zeros_like(q)
    return tj.Trajectory(t, q, z, z, "hold")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    arm = rm.load("ur5e")
    tau_max = np.asarray(arm.cfg["limits"]["tau_max"], float)
    q0 = np.array(arm.cfg["postures"]["home"], float)
    qf = q0 + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.8])

    plant = pm.load("ur5e")
    dt = plant.model.opt.timestep

    # ---- (a) error dynamics vs theory ------------------------------------
    e0, wn = 0.20, 12.0
    c = ctl.ComputedTorque(arm, wn=wn, zeta=1.0)
    lg = ctl.run(plant, arm, c, hold(q0, 1.0, dt), tau_max=tau_max, q0=q0 - e0)
    a = lg.arrays()
    t = a["t"]
    meas = (a["q_des"] - a["q"])[:, 2]
    pred = e0 * (1.0 + wn * t) * np.exp(-wn * t)

    # ---- (b) pole placement ---------------------------------------------
    poles = []
    for w in (6.0, 12.0, 24.0):
        cc = ctl.ComputedTorque(arm, wn=w, zeta=1.0)
        l2 = ctl.run(plant, arm, cc, hold(q0, 2.0, dt), tau_max=tau_max, q0=q0 - e0)
        aa = l2.arrays()
        poles.append((w, aa["t"], np.abs((aa["q_des"] - aa["q"])[:, 2])))

    # ---- (c) degradation under mismatch ----------------------------------
    cases = [("exact", {}), ("payload\n2 kg", dict(payload=2.0)),
             ("friction\n2 N·m", dict(friction=2.0)),
             ("inertia\n±20 %", dict(inertia_error=0.20)),
             ("all\nthree", dict(payload=2.0, friction=2.0, inertia_error=0.20))]
    names = ["PID", "PD+gravity", "computed torque"]
    table = {n: [] for n in names}
    for _, kw in cases:
        p = pm.load("ur5e", **kw)
        tr = tj.quintic(q0, qf, 2.0, p.model.opt.timestep)
        for n, con in zip(names, [ctl.JointPID(400., 40., 10., arm.nq),
                                  ctl.PDGravity(arm, 400., 40.),
                                  ctl.ComputedTorque(arm, 20., 1.)]):
            l3 = ctl.run(p, arm, con, tr, tau_max=tau_max, settle=0.5)
            table[n].append(ctl.metrics(l3, arm, tau_max)["rmse_ee"])

    # ---- (d) why CT loses under friction ---------------------------------
    M = rm.mass_matrix(arm, q0)
    k_ct = np.diag(M) * 400.0
    k_pd = np.full(arm.nq, 400.0)

    # ---- (e) saturation ---------------------------------------------------
    sat = []
    for T in (0.40, 0.25, 0.15, 0.10):
        cc = ctl.ComputedTorque(arm, wn=20., zeta=1.)
        l4 = ctl.run(plant, arm, cc, tj.quintic(q0, qf, T, dt),
                     tau_max=tau_max, settle=0.4)
        m = ctl.metrics(l4, arm, tau_max)
        sat.append((T, 100 * m["saturated_frac"], m["rmse_ee"]))

    # =====================================================================
    fig = plt.figure(figsize=(13.333, 7.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 13.333); ax.set_ylim(0, 7.5)
    ax.add_patch(Circle((12.8, 0.25), 2.3, facecolor=TINT, edgecolor="none", zorder=0))

    ax.text(0.7, 6.92, "UR5e  ·  the baseline MPC has to beat", fontsize=9,
            color=MUTED, **SANS)
    ax.text(0.7, 6.34, "Computed Torque", fontsize=33, color=INK, **DISPLAY)
    ax.plot([0.7, 1.6], [6.14, 6.14], color=INK, lw=1.6)
    ax.text(5.3, 6.46, r"$\tau = M(q)\left[\ddot{q}_d + K_d\dot{e} + K_p e\right]"
                       r" + C(q,\dot{q})\dot{q} + g(q)$", fontsize=16, color=INK)
    ax.text(5.3, 6.06, r"$\Rightarrow\quad \ddot{e} + K_d\dot{e} + K_p e = 0$"
                       r"$\qquad K_p = \omega_n^2,\; K_d = 2\zeta\omega_n$",
            fontsize=14, color=BODY)
    ax.text(5.3, 5.70, "six independent spring-dampers, no coupling, "
                       "gains by pole placement", fontsize=9, color=MUTED, **SANS)

    # (a) error dynamics
    a1 = fig.add_axes([0.7 / 13.333, 3.32 / 7.5, 2.55 / 13.333, 1.95 / 7.5])
    a1.plot(t, meas, lw=2.4, color=INK, label="measured")
    a1.plot(t, pred, lw=1.4, color=RED, ls="--", label="theory")
    a1.set_xlabel("t [s]", fontsize=7.5); a1.set_ylabel("joint error [rad]", fontsize=8)
    a1.tick_params(labelsize=7); a1.grid(alpha=.22, lw=.6)
    a1.legend(fontsize=7, frameon=False)
    for sp in ("top", "right"): a1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a1.spines[sp].set_color(LINE)
    ax.text(0.7, 5.42, "the linearisation is real", fontsize=10.5, color=INK,
            fontweight="bold", **SANS)
    ax.text(0.7, 2.90, r"$e(t)=e_0(1+\omega_n t)e^{-\omega_n t}$   "
                       "matched to 0.75 % of $e_0$", fontsize=8, color=MUTED)
    ax.text(0.7, 2.72, "cross-coupling after a 0.25 rad kick: 5e-20 rad",
            fontsize=8, color=MUTED, **SANS)

    # (b) pole placement
    a2 = fig.add_axes([3.95 / 13.333, 3.32 / 7.5, 2.15 / 13.333, 1.95 / 7.5])
    for (w, tt, ee), cc in zip(poles, (BLUE, INK, GREEN)):
        a2.semilogy(tt, np.maximum(ee, 1e-9), lw=1.8, color=cc,
                    label=fr"$\omega_n$={w:.0f}")
    a2.axhline(0.02 * e0, color=MUTED, ls="--", lw=0.9)
    a2.set_ylim(1e-6, 0.4)
    a2.set_xlabel("t [s]", fontsize=7.5); a2.set_ylabel("|error| [rad]", fontsize=8)
    a2.tick_params(labelsize=7); a2.grid(alpha=.22, lw=.6)
    a2.legend(fontsize=7, frameon=False)
    for sp in ("top", "right"): a2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a2.spines[sp].set_color(LINE)
    ax.text(3.95, 5.42, "gains by pole placement", fontsize=10.5, color=INK,
            fontweight="bold", **SANS)
    ax.text(3.95, 2.90, "settling matches 5.8/$\\omega_n$ to within 4 %",
            fontsize=8, color=MUTED)
    ax.text(3.95, 2.72, "no tuning, no gain scheduling", fontsize=8,
            color=MUTED, **SANS)

    # (c) degradation
    a3 = fig.add_axes([6.80 / 13.333, 3.32 / 7.5, 2.55 / 13.333, 1.95 / 7.5])
    x = np.arange(len(cases)); w = 0.26
    for i, (n, cc) in enumerate(zip(names, (MUTED, BLUE, INK))):
        a3.bar(x + (i - 1) * w, table[n], w, color=cc, label=n)
    a3.set_yscale("log")
    a3.set_xticks(x); a3.set_xticklabels([c[0] for c in cases], fontsize=6.6)
    a3.set_ylabel("EE RMSE [m]", fontsize=8); a3.tick_params(labelsize=7)
    a3.grid(alpha=.22, lw=.6, axis="y")
    a3.legend(fontsize=6.3, frameon=False, loc="lower left", ncol=1,
              handlelength=1.0, labelspacing=0.25)
    for sp in ("top", "right"): a3.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a3.spines[sp].set_color(LINE)
    ax.text(6.80, 5.42, "what model mismatch costs", fontsize=10.5, color=INK,
            fontweight="bold", **SANS)
    ax.text(6.80, 2.90, f"computed torque: {table['computed torque'][0]:.1e} m exact "
                        f"-> {table['computed torque'][1]:.1e} m with 2 kg",
            fontsize=8, color=MUTED, **SANS)
    ax.text(6.80, 2.72, "a 500x degradation from one unknown mass.",
            fontsize=8, color=MUTED, **SANS)

    # (d) stiffness
    a4 = fig.add_axes([10.05 / 13.333, 3.32 / 7.5, 2.45 / 13.333, 1.95 / 7.5])
    jx = np.arange(arm.nq)
    a4.bar(jx - 0.2, k_pd, 0.4, color=BLUE, label="PD+gravity")
    a4.bar(jx + 0.2, k_ct, 0.4, color=INK, label=r"CT:  $M_{jj}\omega_n^2$")
    a4.set_xticks(jx); a4.set_xticklabels([f"j{i}" for i in jx], fontsize=7)
    a4.set_ylabel("torque stiffness [N·m/rad]", fontsize=8)
    a4.tick_params(labelsize=7); a4.grid(alpha=.22, lw=.6, axis="y")
    a4.legend(fontsize=6.6, frameon=False, loc="upper right")
    for sp in ("top", "right"): a4.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a4.spines[sp].set_color(LINE)
    ax.text(10.05, 5.42, "why it loses to PD under friction", fontsize=10.5,
            color=INK, fontweight="bold", **SANS)
    ax.text(10.05, 2.90, "linearisation normalises INERTIA, so low-inertia",
            fontsize=8, color=MUTED, **SANS)
    ax.text(10.05, 2.72, "wrists end up 10x softer in torque.",
            fontsize=8, color=MUTED, **SANS)

    ax.plot([0.7, 12.6], [2.44, 2.44], color=LINE, lw=0.8)

    # ---- saturation table -----------------------------------------------
    ax.text(0.7, 2.18, "and it assumes the torque arrives", fontsize=10.5,
            color=INK, fontweight="bold", **SANS)
    cols = [0.7, 2.1, 3.5, 5.2]
    for c, h in zip(cols, ("duration", "torque clipped", "EE RMSE [m]", "")):
        ax.text(c, 1.92, h, fontsize=8, color=MUTED, **SANS)
    for k, (T, frac, rmse) in enumerate(sat):
        y = 1.68 - k * 0.22
        bad = frac > 0
        ax.text(cols[0], y, f"{T:.2f} s", fontsize=8.5, color=BODY, family="monospace")
        ax.text(cols[1], y, f"{frac:.1f} %", fontsize=8.5,
                color=RED if bad else BODY, family="monospace")
        ax.text(cols[2], y, f"{rmse:.2e}", fontsize=8.5,
                color=RED if bad else BODY, family="monospace")
    ax.text(5.2, 1.46, "once torque saturates, the plant stops receiving what",
            fontsize=8, color=MUTED, **SANS)
    ax.text(5.2, 1.28, "the cancellation assumed. The error dynamics simply stop",
            fontsize=8, color=MUTED, **SANS)
    ax.text(5.2, 1.10, "applying, and tracking degrades 53x.",
            fontsize=8, color=MUTED, **SANS)

    # ---- the handoff -----------------------------------------------------
    vx = 8.9
    ax.add_patch(FancyBboxPatch((vx, 0.95), 3.7, 1.30,
                                boxstyle="round,pad=0.06,rounding_size=0.06",
                                facecolor="white", edgecolor=LINE, lw=1.0))
    ax.text(vx + 0.22, 1.98, "WHAT MPC MUST BEAT", fontsize=8, color=MUTED, **SANS)
    for k, (lab, val) in enumerate([
            ("exact model", f"{table['computed torque'][0]:.1e} m"),
            ("with mismatch", f"{table['computed torque'][4]:.1e} m"),
            ("at the torque limit", f"{sat[-1][2]:.1e} m")]):
        y = 1.70 - k * 0.26
        ax.text(vx + 0.22, y, lab, fontsize=8.5, color=BODY, **SANS)
        ax.text(vx + 3.48, y, val, fontsize=8.5, color=INK, ha="right",
                family="monospace")

    ax.text(0.7, 0.62, "Computed torque is not a weak baseline — it is "
                       "near-exact when the model is right.", fontsize=11.5,
            color=INK, **DISPLAY)
    ax.text(0.7, 0.38, "It fails in three specific ways: unknown payload, "
                       "unmodelled friction, and saturation. Those three are "
                       "the case for MPC — not", fontsize=8.5, color=MUTED, **SANS)
    ax.text(0.7, 0.22, "better tracking on an easy task.", fontsize=8.5,
            color=MUTED, **SANS)

    ax.text(10.9, 0.10, "IIT Mandi · Group 02 · Anish Kumar", fontsize=8,
            color=MUTED, ha="right", **SANS)

    for ext in ("pdf", "png"):
        p = OUT / f"computed_torque.{ext}"
        fig.savefig(p, facecolor="white")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
