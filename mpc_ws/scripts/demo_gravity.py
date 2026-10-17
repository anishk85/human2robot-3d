"""
The architecture, demonstrated: Pinocchio drives, MuJoCo simulates.

Two runs from the same posture, 3 seconds each:

    tau = 0         the plant is genuinely torque-controlled, so the arm falls
    tau = g(q)      Pinocchio's gravity term, recomputed every control tick,
                    and the arm holds station

No feedback in either run. No PID, no gains, nothing reading the error. If run
two holds still, it is because the model is correct — open loop.

    python scripts/demo_gravity.py

Writes data/renders/gravity_*.png, gravity_compare.png, gravity_drift.png
"""
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import plant as plant_mod  # noqa: E402
from src import robot_model  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "renders"
DURATION = 3.0
SNAPSHOTS = 4


def camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 135, -20, 2.0
    cam.lookat[:] = [0.0, 0.0, 0.5]
    return cam


def run(compensate: bool):
    """Simulate. Returns (times, q_log, tau_log, snapshot frames)."""
    arm = robot_model.load("ur5e")          # the MODEL   — Pinocchio
    plant = plant_mod.load("ur5e", scene=True)  # the PLANT  — MuJoCo

    q0 = np.array(arm.cfg["postures"]["home"], float)
    plant.set_state(q0)

    dt = plant.model.opt.timestep
    n_steps = int(DURATION / dt)
    snap_every = n_steps // (SNAPSHOTS - 1)

    t_log, q_log, tau_log, frames = [], [], [], []
    cam = camera()
    renderer = mujoco.Renderer(plant.model, 480, 640)

    for k in range(n_steps + 1):
        q = plant.q

        # ---- PINOCCHIO decides -------------------------------------------
        tau = robot_model.gravity_torque(arm, q) if compensate else np.zeros(plant.nu)

        if k % snap_every == 0 or k == n_steps:
            renderer.update_scene(plant.data, camera=cam)
            frames.append((k * dt, renderer.render()))

        t_log.append(k * dt)
        q_log.append(q)
        tau_log.append(tau)

        # ---- MUJOCO executes ---------------------------------------------
        plant.step(tau)

    renderer.close()
    return np.array(t_log), np.array(q_log), np.array(tau_log), frames


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = {}
    for label, comp in [("zero torque", False), ("gravity comp", True)]:
        t, q, tau, frames = run(comp)
        drift = np.linalg.norm(q - q[0], axis=1)
        results[label] = (t, q, tau, drift)
        print(f"{label:<14} max joint drift = {np.degrees(drift).max():8.2f} deg")

        strip = [im for _, im in frames]
        w, h = strip[0].shape[1], strip[0].shape[0]
        sheet = Image.new("RGB", (w * len(strip), h), "white")
        for i, im in enumerate(strip):
            sheet.paste(Image.fromarray(im), (i * w, 0))
        name = label.replace(" ", "_")
        sheet.save(OUT / f"gravity_{name}.png")

    # stacked comparison
    a = Image.open(OUT / "gravity_zero_torque.png")
    b = Image.open(OUT / "gravity_gravity_comp.png")
    combo = Image.new("RGB", (a.width, a.height + b.height), "white")
    combo.paste(a, (0, 0))
    combo.paste(b, (0, a.height))
    combo.save(OUT / "gravity_compare.png")

    # drift plot
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), dpi=130)
    for label, (t, q, tau, drift) in results.items():
        ax[0].plot(t, np.degrees(drift), label=label, lw=2)
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("‖q − q₀‖ [deg]")
    ax[0].set_title("drift from the initial posture"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[0].set_yscale("symlog", linthresh=1e-3)

    t, q, tau, _ = results["gravity comp"]
    for j in range(tau.shape[1]):
        ax[1].plot(t, tau[:, j], lw=1.4, label=f"j{j}")
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("τ [N·m]")
    ax[1].set_title("gravity torque from Pinocchio"); ax[1].legend(ncol=3, fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "gravity_drift.png")
    print(f"\nwrote {OUT}/gravity_compare.png and gravity_drift.png")


if __name__ == "__main__":
    main()
