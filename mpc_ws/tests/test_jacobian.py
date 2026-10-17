"""
Validate the Jacobian three independent ways.

  1. finite differences of FK     — is J the derivative of the map we think?
  2. MuJoCo mj_jacSite            — do two libraries agree?
  3. frame-convention sanity      — do LOCAL / WORLD / LWA actually differ,
                                    and is LWA the one that matches MuJoCo?

A Jacobian that passes (1) but fails (2) means a convention mismatch.
A Jacobian that passes both is correct.

    python tests/test_jacobian.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import plant as plant_mod
from src import robot_model

N_SAMPLES = 50
EPS = 1e-6


def random_configs(model, n, seed=1):
    rng = np.random.default_rng(seed)
    lo = np.maximum(model.lowerPositionLimit, -np.pi)
    hi = np.minimum(model.upperPositionLimit, np.pi)
    return rng.uniform(lo, hi, size=(n, model.nq))


def fd_jacobian(arm, q):
    """Numerical J in LOCAL_WORLD_ALIGNED, by differencing FK."""
    nv = arm.nv
    J = np.zeros((6, nv))
    M0 = robot_model.forward_kinematics(arm, q)
    for i in range(nv):
        dq = np.zeros(nv)
        dq[i] = EPS
        Mp = robot_model.forward_kinematics(arm, pin.integrate(arm.model, q, dq))
        # linear: plain difference of origins, in world axes
        J[:3, i] = (Mp.translation - M0.translation) / EPS
        # angular: rotation increment, in world axes
        J[3:, i] = pin.log3(Mp.rotation @ M0.rotation.T) / EPS
    return J


def mj_jacobian(plant, site_name, q):
    plant.set_state(q)
    sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jacp = np.zeros((3, plant.model.nv))
    jacr = np.zeros((3, plant.model.nv))
    mujoco.mj_jacSite(plant.model, plant.data, jacp, jacr, sid)
    return np.vstack([jacp, jacr])


def main() -> int:
    arm = robot_model.load("ur5e")
    plant = plant_mod.load("ur5e")
    site = arm.cfg["ee_frame"]

    max_fd, max_mj = 0.0, 0.0
    for q in random_configs(arm.model, N_SAMPLES):
        J = robot_model.jacobian(arm, q)
        max_fd = max(max_fd, np.abs(J - fd_jacobian(arm, q)).max())
        max_mj = max(max_mj, np.abs(J - mj_jacobian(plant, site, q)).max())

    print(f"samples                       : {N_SAMPLES}")
    print(f"max |J_pin - J_finite_diff|   : {max_fd:.3e}   (fd step {EPS:g})")
    print(f"max |J_pin - J_mujoco|        : {max_mj:.3e}")

    # Show the conventions are genuinely different, and which matches MuJoCo.
    q = random_configs(arm.model, 1, seed=7)[0]
    Jmj = mj_jacobian(plant, site, q)
    print("\nframe convention vs MuJoCo (max abs diff):")
    for name, ref in [
        ("LOCAL", pin.ReferenceFrame.LOCAL),
        ("WORLD", pin.ReferenceFrame.WORLD),
        ("LOCAL_WORLD_ALIGNED", pin.ReferenceFrame.LOCAL_WORLD_ALIGNED),
    ]:
        d = np.abs(robot_model.jacobian(arm, q, reference=ref) - Jmj).max()
        print(f"  {name:<22} {d:.3e}" + ("   <-- match" if d < 1e-10 else ""))

    ok = max_fd < 1e-5 and max_mj < 1e-10
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
