"""
Cross-validate Pinocchio FK against MuJoCo FK.

This is step 1.6 in miniature, and it is the most valuable test in the project.
Two independent implementations of the same kinematics must agree. If they
don't, one of them encodes a convention we got wrong — and finding that now
costs minutes, whereas finding it inside an MPC solve costs days.

    python tests/test_kinematics.py
"""
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import plant as plant_mod
from src import robot_model

TOL = 1e-9
N_SAMPLES = 200


def random_configs(model: pin.Model, n: int, seed: int = 0) -> np.ndarray:
    """Random configurations inside the joint limits."""
    rng = np.random.default_rng(seed)
    lo = np.maximum(model.lowerPositionLimit, -np.pi)
    hi = np.minimum(model.upperPositionLimit, np.pi)
    return rng.uniform(lo, hi, size=(n, model.nq))


def main() -> int:
    arm = robot_model.load("ur5e")
    plant = plant_mod.load("ur5e")
    site = arm.cfg["ee_frame"]

    assert arm.nq == plant.nq, f"nq mismatch: pin {arm.nq} vs mjc {plant.nq}"

    max_pos_err = 0.0
    max_rot_err = 0.0

    for q in random_configs(arm.model, N_SAMPLES):
        # model's answer
        oMf = robot_model.forward_kinematics(arm, q)

        # plant's answer
        plant.set_state(q)
        p_mj, R_mj = plant.site_pose(site)

        pos_err = np.linalg.norm(oMf.translation - p_mj)
        # rotation error as the angle of R_pin^T R_mj
        R_err = oMf.rotation.T @ R_mj
        rot_err = np.linalg.norm(pin.log3(R_err))

        max_pos_err = max(max_pos_err, pos_err)
        max_rot_err = max(max_rot_err, rot_err)

    print(f"samples          : {N_SAMPLES}")
    print(f"frame            : {site}")
    print(f"max position err : {max_pos_err:.3e} m")
    print(f"max rotation err : {max_rot_err:.3e} rad")

    ok = max_pos_err < TOL and max_rot_err < TOL
    print("PASS" if ok else f"FAIL (tol {TOL:.0e})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
