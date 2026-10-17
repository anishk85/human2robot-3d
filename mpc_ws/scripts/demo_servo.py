"""
Cartesian impedance control — the Jacobian earning its keep.

Control law, computed entirely in Pinocchio, executed entirely in MuJoCo:

    f   = Kp (p_target - p_ee) - Kd v_ee        a virtual spring-damper,
                                                 attached to the tool, in world
    tau = J(q)^T f  +  g(q)                      map force -> joint torque,
                                                 then hold up the arm

Note what is NOT here: no inverse kinematics, no trajectory, no joint-space
reference. The arm is simply pulled toward a point in space by a spring.

J^T is doing the work. The same matrix that maps joint velocity to tool
velocity maps, transposed, tool force to joint torque. That duality is why
the Jacobian is the central object in manipulator control.

    python scripts/demo_servo.py

Writes data/renders/servo_strip.png, servo_error.png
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
DURATION = 4.0
SNAPSHOTS = 5

KP = 400.0     # N/m   — translational stiffness
KD = 40.0      # N·s/m — translational damping
KD_JOINT = 2.0 # N·m·s — small joint damping, to settle the null space


def camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 140, -18, 1.9
    cam.lookat[:] = [0.0, 0.0, 0.45]
    return cam


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arm = robot_model.load("ur5e")
    plant = plant_mod.load("ur5e", scene=True)

    q0 = np.array(arm.cfg["postures"]["home"], float)
    plant.set_state(q0)

    p_start = robot_model.forward_kinematics(arm, q0).translation
    # A target 25 cm away, offset in all three axes so every joint has to move.
    p_target = p_start + np.array([0.20, 0.15, -0.10])

    tau_max = np.array(arm.cfg["limits"]["tau_max"], float)

    dt = plant.model.opt.timestep
    n = int(DURATION / dt)
    snap_every = n // (SNAPSHOTS - 1)

    t_log, err_log, tau_log, sat_log = [], [], [], []
    frames = []
    renderer = mujoco.Renderer(plant.model, 480, 640)
    cam = camera()

    for k in range(n + 1):
        q, dq = plant.q, plant.dq

        # ---- PINOCCHIO: model -> torque ----------------------------------
        p_ee = robot_model.forward_kinematics(arm, q).translation
        J = robot_model.jacobian(arm, q)          # LOCAL_WORLD_ALIGNED
        Jv = J[:3]                                # translational rows only
        v_ee = Jv @ dq

        f = KP * (p_target - p_ee) - KD * v_ee    # virtual spring-damper, world
        tau = Jv.T @ f + robot_model.gravity_torque(arm, q) - KD_JOINT * dq

        tau_clipped = np.clip(tau, -tau_max, tau_max)
        sat_log.append(np.abs(tau - tau_clipped).max())

        if k % snap_every == 0 or k == n:
            renderer.update_scene(plant.data, camera=cam)
            frames.append(renderer.render())

        t_log.append(k * dt)
        err_log.append(np.linalg.norm(p_target - p_ee))
        tau_log.append(tau_clipped)

        # ---- MUJOCO: torque -> motion ------------------------------------
        plant.step(tau_clipped)

    renderer.close()

    t = np.array(t_log)
    err = np.array(err_log)
    tau_log = np.array(tau_log)

    print(f"start          : {np.round(p_start, 4)}")
    print(f"target         : {np.round(p_target, 4)}")
    print(f"final ee       : {np.round(robot_model.forward_kinematics(arm, plant.q).translation, 4)}")
    print(f"initial error  : {err[0] * 1000:7.2f} mm")
    print(f"final error    : {err[-1] * 1000:7.2f} mm")
    print(f"peak |tau|     : {np.abs(tau_log).max():7.2f} N.m   (limit {tau_max.min():g}-{tau_max.max():g})")
    print(f"torque clipped : {'YES' if max(sat_log) > 1e-9 else 'no'}")

    from PIL import Image
    w, h = frames[0].shape[1], frames[0].shape[0]
    strip = Image.new("RGB", (w * len(frames), h), "white")
    for i, im in enumerate(frames):
        strip.paste(Image.fromarray(im), (i * w, 0))
    strip.save(OUT / "servo_strip.png")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), dpi=130)
    ax[0].plot(t, err * 1000, lw=2)
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("‖p_target − p_ee‖ [mm]")
    ax[0].set_title("Cartesian error"); ax[0].grid(alpha=.3); ax[0].set_yscale("log")
    for j in range(tau_log.shape[1]):
        ax[1].plot(t, tau_log[:, j], lw=1.2, label=f"j{j}")
    for lim, style in [(tau_max.max(), "--"), (-tau_max.max(), "--")]:
        ax[1].axhline(lim, color="k", ls=style, lw=.8)
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("τ [N·m]")
    ax[1].set_title("joint torques  (τ = Jᵀf + g)"); ax[1].legend(ncol=3, fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "servo_error.png")
    print(f"\nwrote {OUT}/servo_strip.png and servo_error.png")


if __name__ == "__main__":
    main()
