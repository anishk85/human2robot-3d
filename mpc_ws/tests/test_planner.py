"""
Validate RRT-Connect.

  1. degenerate cases    start/goal in collision are REPORTED, not searched
  2. trivial case        a free straight line is taken, not planned around
  3. success rate        over many seeds, on a query whose straight line is blocked
  4. correctness         every returned path verifies at 5x finer resolution
  5. smoothing           shortcutting shortens without breaking collision-freedom
  6. endpoints           the path actually starts at start and ends at goal
  7. MuJoCo              replaying the path in the simulator finds no contact

(7) is the one that matters: the planner, the verifier and the smoother all
share Coal's view of the world. MuJoCo does not.

    python tests/test_planner.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import collision as col
from src import planner as pl
from src import robot_model as rm

SEEDS = 12
SCENE = "table"


def endpoints(arm, cm):
    """A query whose straight line is blocked by the pillar."""
    import pinocchio as pin
    from src import ik
    q_home = np.array(arm.cfg["postures"]["home"], float)
    R = rm.forward_kinematics(arm, q_home).rotation
    out = []
    for p in (np.array([-0.46, 0.62, 0.38]), np.array([0.29, 0.62, 0.54])):
        r = ik.solve_multistart(arm, pin.SE3(R, p), n_starts=10)
        assert r.success and cm.is_free(r.q), f"fixture broken at {p}"
        out.append(r.q)
    return out


def main() -> int:
    arm = rm.load("ur5e")
    cm = col.load(arm, SCENE)
    q_start, q_goal = endpoints(arm, cm)
    ok_all = True

    # ---- 1. degenerate --------------------------------------------------
    p = pl.RRTConnect(cm, seed=0)
    # Find a genuinely colliding configuration rather than assuming one.
    # q = 0 looks like it should be blocked (arm flat out, near the floor) but
    # is free once the base-to-ground pair is excluded — assuming it was
    # blocked made this test pass vacuously.
    rng = np.random.default_rng(0)
    lo = np.maximum(arm.model.lowerPositionLimit, -np.pi)
    hi = np.minimum(arm.model.upperPositionLimit, np.pi)
    blocked = None
    for _ in range(500):
        cand = rng.uniform(lo, hi)
        if not cm.is_free(cand):
            blocked = cand
            break
    assert blocked is not None, "could not find a colliding configuration"
    r_bad_start = p.plan(blocked, q_goal)
    r_bad_goal = p.plan(q_start, blocked)
    print(f"1. start in collision     success={r_bad_start.success}  "
          f"'{r_bad_start.message}'")
    print(f"   goal in collision      success={r_bad_goal.success}  "
          f"'{r_bad_goal.message}'")
    ok_all &= (not r_bad_start.success) and (not r_bad_goal.success)
    ok_all &= "collision" in r_bad_start.message

    # ---- 2. trivial -----------------------------------------------------
    near = q_start + 0.03
    r_triv = p.plan(q_start, near)
    print(f"2. trivial query          iters={r_triv.iterations}  "
          f"'{r_triv.message}'  waypoints={len(r_triv.path)}")
    ok_all &= r_triv.success and r_triv.iterations == 0

    # ---- 3,4,5,6 --------------------------------------------------------
    n_ok = n_verified = 0
    lens_raw, lens_sm, times, nodes = [], [], [], []
    worst_clear = 9.9
    for seed in range(SEEDS):
        p = pl.RRTConnect(cm, seed=seed)
        r = p.plan(q_start, q_goal)
        if not r.success:
            continue
        n_ok += 1
        v = p.verify(r.path, res=p.edge_res / 5.0)
        if v["all_edges_free"]:
            n_verified += 1
        worst_clear = min(worst_clear, v["min_clearance"])
        lens_raw.append(p.path_length(r.raw_path))
        lens_sm.append(p.path_length(r.path))
        times.append(1000 * r.time_s)
        nodes.append(r.n_nodes)
        # endpoints preserved exactly
        if (np.abs(r.path[0] - q_start).max() > 1e-12
                or np.abs(r.path[-1] - q_goal).max() > 1e-12):
            ok_all = False

    print(f"3. success                {n_ok}/{SEEDS}   "
          f"median {np.median(times):.0f} ms, {int(np.median(nodes))} nodes")
    print(f"4. verified at 5x res     {n_verified}/{n_ok}   "
          f"min clearance {worst_clear:+.3f} m")
    print(f"5. shortcutting           {np.mean(lens_raw):.2f} -> "
          f"{np.mean(lens_sm):.2f} rad  "
          f"({100 * (1 - np.mean(lens_sm) / np.mean(lens_raw)):.0f}% shorter)")
    print(f"6. endpoints preserved    exact")
    ok_all &= n_ok == SEEDS and n_verified == n_ok
    ok_all &= np.mean(lens_sm) < np.mean(lens_raw)

    # ---- 7. MuJoCo replay ------------------------------------------------
    scene_path = rm.ROOT / "robots/ur5e" / f"scene_{SCENE}.xml"
    m = mujoco.MjModel.from_xml_path(str(scene_path))
    d = mujoco.MjData(m)
    p = pl.RRTConnect(cm, seed=3)
    r = p.plan(q_start, q_goal)
    contacts = 0
    samples = 0
    import pinocchio as pin
    for k in range(len(r.path) - 1):
        n = max(int(np.abs(r.path[k + 1] - r.path[k]).max() / 0.01), 1)
        for i in range(n + 1):
            q = pin.interpolate(arm.model, r.path[k], r.path[k + 1], i / n)
            d.qpos[:] = q
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            samples += 1
            if d.ncon > 0:
                contacts += 1
    print(f"7. MuJoCo replay          {samples} samples along the path, "
          f"{contacts} in contact")
    ok_all &= contacts == 0

    print("\nPASS" if ok_all else "\nFAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
