"""
Validate M(q)ddq + C(q,dq)dq + g(q) = tau, six independent ways.

  1. internal    tau from rnea  ==  M@ddq + C@dq + g assembled by hand
  2. internal    forward/inverse dynamics round-trip
  3. structure   M symmetric positive-definite
  4. structure   dM/dt - 2C skew-symmetric (the Lyapunov property)
  5. MuJoCo      M(q)        vs mj_fullM
  6. MuJoCo      C@dq + g    vs data.qfrc_bias

Checks 1-4 say "our equation is self-consistent".
Checks 5-6 say "and it is the same equation the plant integrates".
Both are needed; neither alone is enough.

    python tests/test_dynamics.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import plant as plant_mod
from src import robot_model as rm

N = 50


def random_states(model, n, seed=2):
    rng = np.random.default_rng(seed)
    lo = np.maximum(model.lowerPositionLimit, -np.pi)
    hi = np.minimum(model.upperPositionLimit, np.pi)
    q = rng.uniform(lo, hi, size=(n, model.nq))
    dq = rng.uniform(-2.0, 2.0, size=(n, model.nv))
    ddq = rng.uniform(-5.0, 5.0, size=(n, model.nv))
    return q, dq, ddq


def mj_mass_matrix(plant, q):
    plant.set_state(q)
    M = np.zeros((plant.model.nv, plant.model.nv))
    mujoco.mj_fullM(plant.model, plant.data, M)
    return M


def mj_bias(plant, q, dq):
    """MuJoCo's qfrc_bias = C(q,dq)dq + g(q)."""
    plant.set_state(q, dq)
    return plant.data.qfrc_bias.copy()


def main() -> int:
    arm = rm.load("ur5e")
    plant = plant_mod.load("ur5e")
    qs, dqs, ddqs = random_states(arm.model, N)

    e_assemble = e_roundtrip = e_sym = e_skew = e_M = e_bias = 0.0
    min_eig = np.inf

    for q, dq, ddq in zip(qs, dqs, ddqs):
        M = rm.mass_matrix(arm, q)
        Cdq = rm.coriolis_torque(arm, q, dq)
        g = rm.gravity_torque(arm, q)
        tau = rm.inverse_dynamics(arm, q, dq, ddq)

        # 1. the equation, assembled by hand, must equal rnea
        e_assemble = max(e_assemble, np.abs(tau - (M @ ddq + Cdq + g)).max())

        # 2. aba must undo rnea
        ddq_back = rm.forward_dynamics(arm, q, dq, tau)
        e_roundtrip = max(e_roundtrip, np.abs(ddq_back - ddq).max())

        # 3. M symmetric, positive definite
        e_sym = max(e_sym, np.abs(M - M.T).max())
        min_eig = min(min_eig, np.linalg.eigvalsh(M).min())

        # 4. dM/dt - 2C skew-symmetric
        C = rm.coriolis_matrix(arm, q, dq)
        h = 1e-6
        Mp = rm.mass_matrix(arm, pin.integrate(arm.model, q, dq * h))
        dMdt = (Mp - M) / h
        S = dMdt - 2.0 * C
        e_skew = max(e_skew, np.abs(S + S.T).max())

        # 5 & 6. against the plant
        e_M = max(e_M, np.abs(M - mj_mass_matrix(plant, q)).max())
        e_bias = max(e_bias, np.abs((Cdq + g) - mj_bias(plant, q, dq)).max())

    print(f"samples {N}\n")
    print("internal consistency")
    print(f"  |rnea - (M ddq + C dq + g)|   {e_assemble:.3e}")
    print(f"  |aba(rnea(ddq)) - ddq|        {e_roundtrip:.3e}")
    print("structure")
    print(f"  |M - M^T|                     {e_sym:.3e}")
    print(f"  min eigenvalue of M           {min_eig:.4f}   (must be > 0)")
    print(f"  |S + S^T| for S = dM/dt - 2C  {e_skew:.3e}   (finite-diff limited)")
    print("against the plant (MuJoCo)")
    print(f"  |M_pin - M_mjc|               {e_M:.3e}")
    print(f"  |(C dq + g)_pin - qfrc_bias|  {e_bias:.3e}")

    ok = (e_assemble < 1e-10 and e_roundtrip < 1e-9 and e_sym < 1e-12
          and min_eig > 0 and e_skew < 1e-3 and e_M < 1e-10 and e_bias < 1e-9)
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
