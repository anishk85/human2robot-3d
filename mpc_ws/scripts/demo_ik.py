"""
IK demo: reach a set of Cartesian targets, render each solution.

Also plots convergence and manipulability, which is the number that tells you
whether a solution is one the arm can actually work from.

    python scripts/demo_ik.py

Writes data/renders/ik_strip.png, ik_convergence.png
"""
import os
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import ik  # noqa: E402
from src import plant as plant_mod  # noqa: E402
from src import robot_model as rm  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "renders"


def camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 140, -18, 1.9
    cam.lookat[:] = [0.0, 0.0, 0.45]
    return cam


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arm = rm.load("ur5e")
    plant = plant_mod.load("ur5e", scene=True)

    q_home = np.array(arm.cfg["postures"]["home"], float)
    p_home = rm.forward_kinematics(arm, q_home).translation
    R_home = rm.forward_kinematics(arm, q_home).rotation

    # Five targets on an arc around the home pose, orientation held fixed.
    targets = []
    # The last one is 0.886 m from the shoulder — beyond the UR5e's 0.85 m
    # reach — kept on purpose, to show what graceful failure looks like.
    for dx, dy, dz in [(0.0, 0.0, 0.0), (0.20, 0.10, 0.05), (0.30, -0.10, -0.10),
                       (0.05, 0.25, -0.20), (-0.15, 0.20, 0.15)]:
        targets.append(pin.SE3(R_home, p_home + np.array([dx, dy, dz])))

    renderer = mujoco.Renderer(plant.model, 480, 640)
    cam = camera()
    frames, rows = [], []

    q_seed = q_home.copy()
    for i, T in enumerate(targets):
        # Warm-start from the previous solution — this is what you do when
        # following a sequence of waypoints, and it keeps you on one branch.
        r = ik.solve(arm, T, q_init=q_seed)
        if not r.success:
            r = ik.solve_multistart(arm, T, n_starts=10)
        q_seed = r.q

        w = ik.manipulability(arm, r.q)
        achieved = rm.forward_kinematics(arm, r.q).translation
        rows.append((i, r.success, r.iterations, r.pos_error, r.rot_error, w))
        print(f"target {i}  success={r.success}  iters={r.iterations:3d}  "
              f"pos_err={r.pos_error:.2e} m  rot_err={r.rot_error:.2e} rad  "
              f"manip={w:.4f}")
        print(f"          want {np.round(T.translation, 4)}  got {np.round(achieved, 4)}")

        plant.set_state(r.q)
        renderer.update_scene(plant.data, camera=cam)
        frames.append(renderer.render())

    renderer.close()

    from PIL import Image
    h, w_px = frames[0].shape[0], frames[0].shape[1]
    strip = Image.new("RGB", (w_px * len(frames), h), "white")
    for i, im in enumerate(frames):
        strip.paste(Image.fromarray(im), (i * w_px, 0))
    strip.save(OUT / "ik_strip.png")

    # Convergence of the REAL solver (instrumented), from a neutral seed, on a
    # reachable target. targets[-1] is deliberately outside the 0.85 m
    # workspace and appears in the table as the failure case.
    hist: list = []
    ik.solve(arm, targets[3], max_iter=120, history=hist)   # default seed
    errs = np.array(hist)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), dpi=130)
    ax[0].semilogy(errs[:, 0], lw=2, label="position [m]")
    ax[0].semilogy(errs[:, 1], lw=2, label="orientation [rad]")
    ax[0].axhline(1e-5, color="k", ls="--", lw=0.8)
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("error")
    ax[0].set_title("DLS convergence (reachable target, default seed)")
    ax[0].legend(); ax[0].grid(alpha=.3)

    idx = [r[0] for r in rows]
    ax[1].bar(idx, [r[5] for r in rows], color="#141416")
    ax[1].set_xlabel("target"); ax[1].set_ylabel(r"$\sqrt{\det(JJ^T)}$")
    ax[1].set_title("manipulability  (target 4 = out of reach)")
    ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(OUT / "ik_convergence.png")
    print(f"\nwrote {OUT}/ik_strip.png and ik_convergence.png")


if __name__ == "__main__":
    main()
