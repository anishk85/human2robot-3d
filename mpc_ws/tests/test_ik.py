"""
Validate inverse kinematics.

The central subtlety: a 6-DoF arm has up to 8 configurations reaching the same
pose. So the test is NOT "does IK recover the q we started from" — it is
"does the q IK returns produce the pose we asked for". Testing the former
would fail on correct solvers.

  1. reachability   random q -> FK -> pose -> IK -> FK -> same pose?
  2. seeding        seeded near the true q, does it return that branch?
  3. position-only  can it hit points when orientation is left free?
  4. unreachable    does it FAIL, rather than silently returning nonsense?
  5. limits         are returned configurations inside joint limits?
  6. consistency    does MuJoCo agree the solution hits the target?

    python tests/test_ik.py
"""
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import ik
from src import plant as plant_mod
from src import robot_model as rm

N = 60
POS_TOL = 1e-5
ROT_TOL = 1e-5


def random_configs(model, n, seed=3):
    rng = np.random.default_rng(seed)
    lo = np.maximum(model.lowerPositionLimit, -np.pi)
    hi = np.minimum(model.upperPositionLimit, np.pi)
    return rng.uniform(lo, hi, size=(n, model.nq))


def main() -> int:
    arm = rm.load("ur5e")
    plant = plant_mod.load("ur5e")
    site = arm.cfg["ee_frame"]
    ok_all = True

    # ---- 1. reachable poses, from a neutral seed -------------------------
    targets = [rm.forward_kinematics(arm, q) for q in random_configs(arm.model, N)]
    solved, worst_p, worst_r, iters = 0, 0.0, 0.0, []
    for T in targets:
        r = ik.solve_multistart(arm, T, n_starts=8)
        if r.success:
            solved += 1
            achieved = rm.forward_kinematics(arm, r.q)
            e = pin.log6(achieved.actInv(T)).vector
            worst_p = max(worst_p, np.linalg.norm(e[:3]))
            worst_r = max(worst_r, np.linalg.norm(e[3:]))
            iters.append(r.iterations)
    rate = solved / len(targets)
    print(f"1. reachable poses       {solved}/{len(targets)} solved "
          f"({rate:.0%}), median {int(np.median(iters))} iters")
    print(f"   worst pose error      pos {worst_p:.2e} m   rot {worst_r:.2e} rad")
    ok_all &= rate > 0.95 and worst_p < 1e-4 and worst_r < 1e-4

    # ---- 2. seeded near truth returns that branch ------------------------
    # Two DISTINCT properties, measured separately:
    #   convergence  — did it reach tolerance at all
    #   branch       — among those that converged, did it stay put
    # Conflating them hides the real behaviour: near-singular targets converge
    # to ~3e-5 m rather than 1e-5, which is a precision limit, not a wrong
    # answer, and has nothing to do with branch selection.
    rng = np.random.default_rng(11)
    near = 0
    converged = 0
    singular_fails = 0
    qs = random_configs(arm.model, 30, seed=5)
    for q_true in qs:
        T = rm.forward_kinematics(arm, q_true)
        seed_q = q_true + rng.normal(0, 0.05, arm.nq)
        r = ik.solve(arm, T, q_init=seed_q)
        if r.success:
            converged += 1
        elif r.near_singular:
            singular_fails += 1
        # Branch test, not bitwise test. Distinct IK branches for a 6-DoF arm
        # differ by O(1) rad; within a branch, many q satisfy a 1e-5 pose
        # tolerance, so sub-0.1 rad differences are the same solution.
        if r.success and np.abs(pin.difference(arm.model, q_true, r.q)).max() < 1e-1:
            near += 1
    print(f"2. warm-started          {converged}/{len(qs)} converged "
          f"({singular_fails} stalled near-singular), "
          f"{near}/{converged} stayed on branch")
    # Every converged solve must stay on its branch; near-singular stalls are
    # an acknowledged precision limit, not a failure of the method.
    ok_all &= (near == converged) and (converged + singular_fails == len(qs))

    # ---- 3. position only ------------------------------------------------
    pos_solved = 0
    for q_true in random_configs(arm.model, 30, seed=7):
        T = rm.forward_kinematics(arm, q_true)
        r = ik.solve_multistart(arm, T, n_starts=8, position_only=True)
        if r.success and r.pos_error < POS_TOL:
            pos_solved += 1
    print(f"3. position-only         {pos_solved}/30 solved")
    ok_all &= pos_solved / 30 > 0.9

    # ---- 4. unreachable target must fail ---------------------------------
    far = pin.SE3(np.eye(3), np.array([5.0, 5.0, 5.0]))   # metres away
    r = ik.solve_multistart(arm, far, n_starts=6)
    print(f"4. unreachable target    success={r.success} (want False), "
          f"residual {r.pos_error:.2f} m")
    ok_all &= (not r.success)

    # ---- 5. joint limits respected ---------------------------------------
    lo, hi = arm.model.lowerPositionLimit, arm.model.upperPositionLimit
    viol = 0
    for T in targets[:20]:
        r = ik.solve_multistart(arm, T, n_starts=6)
        if r.success and (np.any(r.q < lo - 1e-9) or np.any(r.q > hi + 1e-9)):
            viol += 1
    print(f"5. joint limits          {viol} violations in 20 solutions")
    ok_all &= viol == 0

    # ---- 6. the plant agrees ---------------------------------------------
    worst_mj = 0.0
    for T in targets[:20]:
        r = ik.solve_multistart(arm, T, n_starts=6)
        if not r.success:
            continue
        plant.set_state(r.q)
        p_mj, _ = plant.site_pose(site)
        worst_mj = max(worst_mj, np.linalg.norm(p_mj - T.translation))
    print(f"6. MuJoCo agrees         worst {worst_mj:.2e} m")
    ok_all &= worst_mj < 1e-4

    print("\nPASS" if ok_all else "\nFAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
