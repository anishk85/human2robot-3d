"""Sim-verified synthetic demonstrations from ONE human-video skill (MimicGen/DemoGen-style).

For each sampled placement in TRAIN_REGION, the human-derived Skill is retargeted to the scene
(object-relative replay, B1) and executed in MuJoCo while recording what a policy would see
(rendered depth cloud) and what was commanded. Only physically successful episodes are kept; the
yield is reported. Storage is compact (float16 clouds) because disk is tight.

Output: stage2/data/oc/demos/<obj>__<skill>.npz with flat per-step arrays + `ep_ends`.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "stage2" / "data" / "oc" / "demos"


def _worker(args):
    obj, skill_dict, plist, seed = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    from .env import PickPlaceEnv
    from .replay import Skill, execute
    env = PickPlaceEnv(obj, seed=seed)
    sk = Skill(**skill_dict)
    eps, stats = [], []
    for o, yaw, g in plist:
        res, tr = execute(env, sk, o, yaw, g, record=True)
        stats.append(res)
        if res["success"]:
            tr["obj_xy"] = np.repeat(np.asarray(o, np.float32)[None], len(tr["tcp"]), 0)
            tr["goal_xy"] = np.repeat(np.asarray(g, np.float32)[None], len(tr["tcp"]), 0)
            eps.append(tr)
    return eps, stats


def generate(obj: str, skill_path: Path, n_try: int, seed: int, workers: int):
    from .env import placements
    skill = json.loads(Path(skill_path).read_text())
    rng = np.random.default_rng(seed)
    pl = placements(rng, n_try, split="train")
    chunks = [pl[i::workers] for i in range(workers)]
    t = time.time()
    with get_context("spawn").Pool(workers) as pool:
        results = pool.map(_worker, [(obj, skill, c, seed * 100 + i) for i, c in enumerate(chunks)])
    eps = [e for r in results for e in r[0]]
    stats = [s for r in results for s in r[1]]
    if not eps:
        raise RuntimeError("no successful episodes")
    keys = eps[0].keys()
    flat = {k: np.concatenate([e[k] for e in eps], 0) for k in keys}
    flat["cloud"] = flat["cloud"].astype(np.float16)
    flat["ep_ends"] = np.cumsum([len(e["tcp"]) for e in eps])
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{obj}__{skill.get('name', 'skill')}"
    np.savez_compressed(OUT / f"{name}.npz", **flat)
    rep = dict(obj=obj, skill=skill.get("name"), tried=n_try, kept=len(eps),
               yield_=len(eps) / n_try, steps=int(flat["ep_ends"][-1]),
               mean_len=float(np.mean([len(e["tcp"]) for e in eps])),
               fail_not_lifted=int(sum(not s["lifted"] for s in stats)),
               minutes=round((time.time() - t) / 60, 2),
               mb=round((OUT / f"{name}.npz").stat().st_size / 1e6, 1))
    (OUT / f"{name}.json").write_text(json.dumps(rep, indent=1))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objs", nargs="+", default=["cardbox", "flask", "can", "whitebox"])
    ap.add_argument("--skill-dir", default=str(REPO / "stage2" / "data" / "oc" / "skills"))
    ap.add_argument("--n", type=int, default=120, help="placements to try per object")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for o in a.objs:
        print(json.dumps(generate(o, Path(a.skill_dir) / f"{o}.json", a.n, a.seed, a.workers)), flush=True)


if __name__ == "__main__":
    main()
