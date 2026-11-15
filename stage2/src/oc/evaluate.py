"""Closed-loop evaluation in MuJoCo with physical success, Wilson 95% CIs.

Placement sets (sampled with fixed seeds, never used for training):
  interp  object & goal inside TRAIN_REGION, but unseen placements
  extrap  object in the held-out outer ring of the table
Rows: B0 (placement-blind replay), B1 (object-relative replay, privileged object pose),
      DP3 (ours, closed-loop from rendered clouds), and sanity ablations (cloud zeroed).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")
from .env import PickPlaceEnv, placements, wrap_jaw_yaw  # noqa: E402
from .policy import DP3, yaw_feat  # noqa: E402
from .replay import Skill, execute, wilson  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


def load_policy(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    pol = DP3(**ck["cfg"]).to(device)
    pol.load_state_dict(ck["ema"])
    pol.eval()
    return pol, ck


def save_video(path, frames, fps=10):
    """Write frames as mp4; fall back to GIF when imageio has no ffmpeg/pyav backend."""
    import imageio.v2 as iio
    try:
        iio.mimsave(path, frames, fps=fps)
        return str(path)
    except ValueError:
        gif = str(Path(path).with_suffix(".gif"))
        iio.mimsave(gif, frames, duration=1000 / fps, loop=0)
        print(f"no mp4 backend (pip install 'imageio[ffmpeg]'); wrote {gif}", flush=True)
        return gif


def rollout(policy, obj, plist, device, n_exec=8, max_steps=140, seed=0, cloud_mode="real",
            batch=10, video_path=None):
    """Run the policy closed-loop on each placement; returns list of success dicts."""
    out = []
    envs = [PickPlaceEnv(obj, seed=seed + i) for i in range(min(batch, len(plist)))]
    for b0 in range(0, len(plist), batch):
        chunk = plist[b0:b0 + batch]
        E = envs[:len(chunk)]
        hist, obs = [], []
        for env, (o, yaw, g) in zip(E, chunk):
            ob = env.reset(obj_xy=o, obj_yaw=yaw, goal_xy=g)
            hist.append(deque([ob] * policy.n_obs, maxlen=policy.n_obs))
        done = [None] * len(E)
        frames = [] if (video_path and b0 == 0) else None
        steps = 0
        while steps < max_steps and any(d is None for d in done):
            clouds = np.stack([[h.cloud for h in hs] for hs in hist]).astype(np.float32)
            if cloud_mode == "zero":
                clouds[:] = 0
            st = np.stack([[np.r_[h.tcp, yaw_feat(np.array(h.jaw_yaw)), h.jaw] for h in hs] for hs in hist])
            with torch.no_grad():
                acts = policy.act(torch.from_numpy(clouds).to(device),
                                  torch.from_numpy(st).float().to(device) if policy.use_state else None
                                  ).cpu().numpy()
            base = [hs[-1].tcp.copy() for hs in hist]
            for k in range(n_exec):
                for i, env in enumerate(E):
                    if done[i] is not None:
                        continue
                    a = acts[i, k]
                    yaw = wrap_jaw_yaw(0.5 * np.arctan2(a[3], a[4]))
                    ob = env.step(base[i] + a[:3], yaw, float(a[5] > 0.5))
                    hist[i].append(ob)
                    r = env.success()
                    if r["success"]:
                        done[i] = r
                if frames is not None:
                    frames.append(E[0].render_rgb())
                steps += 1
        for i, env in enumerate(E):
            out.append(done[i] if done[i] is not None else env.success())
        if frames:
            save_video(video_path, frames)
    return out


def replay_rows(obj, skill_path, plist, seed=0):
    env = PickPlaceEnv(obj, seed=seed)
    sk = Skill(**json.loads(Path(skill_path).read_text()))
    rows = {}
    for name, blind in (("B0 placement-blind replay", True), ("B1 object-relative replay", False)):
        rows[name] = [execute(env, sk, o, y, g, blind=blind)[0] for o, y, g in plist]
    return rows


def summarise(results):
    k = sum(r["success"] for r in results)
    p, lo, hi = wilson(k, len(results))
    return dict(k=int(k), n=len(results), success=round(p, 3), ci95=[round(lo, 3), round(hi, 3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj", default="cardbox")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--skill", default=None)
    ap.add_argument("--sets", nargs="+", default=["interp", "extrap"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pol, ck = load_policy(a.ckpt, dev)
    skill = a.skill or str(REPO / "stage2" / "data" / "oc" / "skills" / f"{a.obj}.json")
    table = {}
    for split in a.sets:
        plist = placements(np.random.default_rng(a.seed + hash(split) % 1000), a.n, split=split)
        t = time.time()
        rows = {k: summarise(v) for k, v in replay_rows(a.obj, skill, plist, seed=a.seed).items()}
        vid = str(Path(a.ckpt).parent / f"rollout_{a.obj}_{split}.mp4") if a.video else None
        rows["DP3 (ours, closed-loop)"] = summarise(rollout(pol, a.obj, plist, dev, seed=a.seed, video_path=vid))
        if a.ablations:
            rows["DP3, cloud zeroed (sanity)"] = summarise(rollout(pol, a.obj, plist, dev, seed=a.seed, cloud_mode="zero"))
        table[split] = rows
        print(json.dumps({split: rows, "minutes": round((time.time() - t) / 60, 1)}), flush=True)
    out = Path(a.out or Path(a.ckpt).parent / f"eval_{a.obj}.json")
    out.write_text(json.dumps(dict(obj=a.obj, ckpt=a.ckpt, cfg=ck["cfg"], n=a.n, table=table), indent=1))


if __name__ == "__main__":
    main()
