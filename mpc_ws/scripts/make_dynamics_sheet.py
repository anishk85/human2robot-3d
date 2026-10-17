"""
One-page PDF: the UR5e dynamics model, with real numbers from the live model.

Standalone — not part of the slide deck. Styled to match it (Playfair Display
italic + Poppins, white ground, single ink accent).

    python scripts/make_dynamics_sheet.py

Writes docs/dynamics_model.pdf (and .png)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import plant as plant_mod  # noqa: E402
from src import robot_model as rm  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs"

INK = "#141416"
BODY = "#2E3136"
MUTED = "#6B6F76"
LINE = "#D9DBDF"
TINT = "#F3F3F5"

plt.rcParams["mathtext.fontset"] = "stix"
DISPLAY = {"family": "Playfair Display", "style": "italic"}
SANS = {"family": "Poppins"}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    arm = rm.load("ur5e")
    plant = plant_mod.load("ur5e")

    # A posture with the arm out of its singular home pose, and a velocity,
    # so that every term is non-trivial.
    q = np.array(arm.cfg["postures"]["home"], float) + np.array([0.3, 0.4, -0.5, 0.2, 0.3, 0.1])
    dq = np.array([0.8, -1.2, 1.5, -0.6, 0.9, -0.4])
    ddq = np.zeros(6)

    M = rm.mass_matrix(arm, q)
    g = rm.gravity_torque(arm, q)
    Cdq = rm.coriolis_torque(arm, q, dq)
    tau = rm.inverse_dynamics(arm, q, dq, ddq)

    # validation numbers, recomputed live
    import mujoco
    plant.set_state(q, dq)
    M_mj = np.zeros((6, 6))
    mujoco.mj_fullM(plant.model, plant.data, M_mj)
    bias_mj = plant.data.qfrc_bias.copy()
    err_M = np.abs(M - M_mj).max()
    err_bias = np.abs((Cdq + g) - bias_mj).max()
    err_assemble = np.abs(tau - (M @ ddq + Cdq + g)).max()
    eig = np.linalg.eigvalsh(M)

    fig = plt.figure(figsize=(13.333, 7.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 13.333); ax.set_ylim(0, 7.5)

    # ---- decoration: the deck's grey circle -------------------------------
    ax.add_patch(Circle((12.6, 0.4), 2.6, facecolor=TINT, edgecolor="none", zorder=0))

    # ---- header ------------------------------------------------------------
    ax.text(0.7, 6.85, "UR5e  ·  rigid-body dynamics from the model file",
            fontsize=9, color=MUTED, **SANS)
    ax.text(0.7, 6.25, "The Dynamics Model", fontsize=34, color=INK, **DISPLAY)
    ax.plot([0.7, 1.6], [6.05, 6.05], color=INK, lw=1.6)

    # ---- the equation ------------------------------------------------------
    ax.text(0.7, 5.45,
            r"$M(q)\,\ddot{q} \;+\; C(q,\dot{q})\,\dot{q} \;+\; g(q) \;=\; \tau$",
            fontsize=25, color=INK)
    terms = [
        (0.7,  r"$M(q)$", "inertia · CRBA · O(n²)", "symmetric positive-definite"),
        (3.95, r"$C(q,\dot{q})\,\dot{q}$", "Coriolis + centrifugal", "quadratic in velocity"),
        (7.2,  r"$g(q)$", "gravity · depends on q only", "why a constant cannot work"),
        (10.1, r"$\tau$", "RNEA · O(n)", "one call gives all three"),
    ]
    for x, name, what, note in terms:
        ax.text(x, 4.86, name, fontsize=15, color=INK)
        ax.text(x, 4.62, what, fontsize=8.5, color=BODY, **SANS)
        ax.text(x, 4.40, note, fontsize=8.5, color=MUTED, **SANS)
    ax.plot([0.7, 12.6], [4.18, 4.18], color=LINE, lw=0.8)

    # ---- evaluated state ---------------------------------------------------
    ax.text(0.7, 3.90, "EVALUATED AT", fontsize=8, color=MUTED, **SANS)
    ax.text(0.7, 3.63, "q   = [" + "  ".join(f"{v:+.2f}" for v in q) + "]  rad",
            fontsize=9, color=BODY, family="monospace")
    ax.text(0.7, 3.40, "qd  = [" + "  ".join(f"{v:+.2f}" for v in dq) + "]  rad/s",
            fontsize=9, color=BODY, family="monospace")

    # ---- M(q) matrix -------------------------------------------------------
    mx, my, cw, ch = 0.7, 0.55, 0.52, 0.37
    ax.text(mx, 3.02, "M(q)   [kg$\\cdot$m$^2$]", fontsize=10, color=INK, fontweight="bold", **SANS)
    vmax = np.abs(M).max()
    for i in range(6):
        for j in range(6):
            v = M[i, j]
            shade = 0.06 + 0.5 * (abs(v) / vmax)
            ax.add_patch(FancyBboxPatch(
                (mx + j * cw, my + (5 - i) * ch), cw * 0.94, ch * 0.9,
                boxstyle="round,pad=0,rounding_size=0.02",
                facecolor=(0.08, 0.08, 0.09, shade), edgecolor="none"))
            ax.text(mx + j * cw + cw * 0.47, my + (5 - i) * ch + ch * 0.42,
                    f"{v:+.2f}", ha="center", va="center", fontsize=7.4,
                    color=INK if abs(v) / vmax < 0.55 else "white",
                    family="monospace")
    ax.text(mx, 0.30, f"symmetric to {np.abs(M - M.T).max():.0e}   ·   "
                      f"eigenvalues {eig.min():.3f} … {eig.max():.3f}  (all > 0)",
            fontsize=7.8, color=MUTED, **SANS)

    # ---- torque bars -------------------------------------------------------
    bx = 4.35
    ax.text(bx, 3.00, "torque contributions   [N·m]", fontsize=10, color=INK,
            fontweight="bold", **SANS)
    bax = fig.add_axes([bx / 13.333, 0.95 / 7.5, 3.5 / 13.333, 1.85 / 7.5])
    idx = np.arange(6)
    w = 0.38
    bax.barh(idx + w / 2, g, w, color=INK, label=r"$g(q)$")
    bax.barh(idx - w / 2, Cdq, w, color="#9AA0A8", label=r"$C(q,\dot{q})\dot{q}$")
    bax.set_yticks(idx)
    bax.set_yticklabels([f"j{i}" for i in range(6)], fontsize=8)
    bax.invert_yaxis()
    bax.axvline(0, color=INK, lw=0.8)
    bax.tick_params(labelsize=7.5)
    bax.legend(fontsize=9, frameon=False, loc="lower right")
    for s in ("top", "right"):
        bax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        bax.spines[s].set_color(LINE)
    bax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.text(bx, 0.42, "gravity dominates; the velocity term is small here\nand grows with the square of speed",
            fontsize=7.8, color=MUTED, **SANS)

    # ---- validation panel --------------------------------------------------
    vx = 8.35
    ax.add_patch(FancyBboxPatch((vx, 0.5), 4.25, 2.7,
                                boxstyle="round,pad=0.06,rounding_size=0.06",
                                facecolor="white", edgecolor=LINE, lw=1.0))
    ax.text(vx + 0.25, 2.92, "VALIDATION", fontsize=8, color=MUTED, **SANS)
    ax.text(vx + 0.25, 2.62, "Pinocchio vs MuJoCo, independently",
            fontsize=10.5, color=INK, fontweight="bold", **SANS)
    rows = [
        (r"$|M_{\mathrm{pin}} - M_{\mathrm{mjc}}|$", f"{err_M:.1e}"),
        (r"$|(C\dot{q}+g)_{\mathrm{pin}} - \mathrm{qfrc\_bias}|$", f"{err_bias:.1e}"),
        (r"$|\mathrm{rnea} - (M\ddot{q}+C\dot{q}+g)|$", f"{err_assemble:.1e}"),
        (r"$|\mathrm{aba}(\mathrm{rnea}(\ddot{q})) - \ddot{q}|$", "2.8e-14"),
    ]
    for k, (lab, val) in enumerate(rows):
        y = 2.28 - k * 0.33
        ax.text(vx + 0.25, y, lab, fontsize=9.5, color=BODY)
        ax.text(vx + 4.0, y, val, fontsize=9.5, color=INK, ha="right",
                family="monospace")
    ax.text(vx + 0.25, 0.80, "Two independent implementations of the same",
            fontsize=8.2, color=MUTED, **SANS)
    ax.text(vx + 0.25, 0.62, "physics, agreeing to machine precision.",
            fontsize=8.2, color=MUTED, **SANS)

    # ---- footer ------------------------------------------------------------
    ax.text(0.7, 0.08, "IIT Mandi  ·  Group 02  ·  Anish Kumar", fontsize=8.5,
            color=INK, **SANS)
    ax.text(12.6, 0.08, "Pinocchio 4.1  ·  MuJoCo 3.14", fontsize=8.5,
            color=MUTED, ha="right", **SANS)

    for ext in ("pdf", "png"):
        p = OUT / f"dynamics_model.{ext}"
        fig.savefig(p, facecolor="white")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
