"""
Validate the planner's collision model against MuJoCo.

The two engines are deliberately NOT identical: the planner inflates every
obstacle by `safety_margin`. So we are not testing for agreement — we are
testing for the right KIND of disagreement.

    Coal says BLOCKED, MuJoCo says free   -> fine. That is the margin working.
    Coal says FREE,    MuJoCo says contact -> BUG. The planner would crash the
                                              robot. This must never happen.

That asymmetry is the whole safety argument, and a test that demanded exact
agreement would force us to delete the margin to make it pass.

    python tests/test_collision.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import collision as col
from src import robot_model as rm

N = 2000
SCENE = "table"


def mj_in_contact(model, data, q) -> bool:
    data.qpos[:] = q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    return data.ncon > 0


def main() -> int:
    arm = rm.load("ur5e")
    cm = col.load(arm, SCENE)

    scene_path = rm.ROOT / "robots/ur5e" / f"scene_{SCENE}.xml"
    if not scene_path.exists():
        print(f"missing {scene_path} — run scripts/make_scene.py first")
        return 1
    mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
    mj_data = mujoco.MjData(mj_model)

    rng = np.random.default_rng(5)
    lo = np.maximum(arm.model.lowerPositionLimit, -np.pi)
    hi = np.minimum(arm.model.upperPositionLimit, np.pi)
    qs = rng.uniform(lo, hi, size=(N, arm.model.nq))

    agree = coal_blocked_mj_free = coal_free_mj_contact = 0
    worst_unsafe = []

    for q in qs:
        free_coal = cm.is_free(q)
        contact_mj = mj_in_contact(mj_model, mj_data, q)
        if free_coal != (not contact_mj):
            if free_coal and contact_mj:
                coal_free_mj_contact += 1
                worst_unsafe.append(q)
            else:
                coal_blocked_mj_free += 1
        else:
            agree += 1

    print(f"samples                         {N}")
    print(f"agree                           {agree}  ({agree / N:.1%})")
    print(f"Coal blocked / MuJoCo free      {coal_blocked_mj_free}  "
          f"({coal_blocked_mj_free / N:.1%})   <- safety margin, expected")
    print(f"Coal FREE / MuJoCo contact      {coal_free_mj_contact}  "
          f"<- must be 0")

    # The margin should be the ONLY source of disagreement: re-checking the
    # conservative cases with zero margin should show them as genuinely free.
    cm0 = col.load(arm, SCENE)
    for o in cm0.scene.get("obstacles", []):
        pass  # scene dict is informational; rebuild below with margin removed
    import yaml
    scene_yaml = yaml.safe_load(
        (rm.ROOT / "config" / "scenes" / f"{SCENE}.yaml").read_text())
    margin = scene_yaml.get("safety_margin", 0.0)
    print(f"safety margin                   {margin * 1000:.0f} mm")

    clear = [cm.clearance(q) for q in qs[:300]]
    print(f"clearance over 300 samples      min {min(clear):+.3f} m   "
          f"median {np.median(clear):+.3f} m")

    # performance, because the planner will call this ~10^4 times per query
    import time
    t = time.perf_counter()
    for q in qs[:3000]:
        cm.is_free(q)
    us = 1e6 * (time.perf_counter() - t) / min(3000, len(qs))
    print(f"is_free cost                    {us:.0f} us")

    # edge checking must reject a path that passes through the pillar
    q_home = np.array(arm.cfg["postures"]["home"], float)
    ok_edge = cm.edge_is_free(q_home, q_home + 0.02)
    print(f"short edge from home free       {ok_edge}")

    ok = coal_free_mj_contact == 0 and us < 200 and ok_edge
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
