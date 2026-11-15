"""Train the DP3-style policy on sim-verified synthetic demos.

Whole dataset lives on the GPU (float16 clouds) -- no DataLoader, fast on an RTX 2050.
Normaliser stats come from the train fold only. Checkpoint selection is by CLOSED-LOOP success on
a small validation placement set (seeded separately from the test sets), not by diffusion loss.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")
from .env import placements  # noqa: E402
from .evaluate import rollout, summarise  # noqa: E402
from .policy import DP3, EMA, load_demos, shift_aug  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
DEMOS = REPO / "stage2" / "data" / "oc" / "demos"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj", default="cardbox")
    ap.add_argument("--demos", nargs="+", default=None, help="demo npz files (default: <obj>__human_<obj>.npz)")
    ap.add_argument("--max-eps", type=int, default=None, help="use only the first K synthetic episodes")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--n-obs", type=int, default=2)
    ap.add_argument("--use-state", action="store_true")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-n", type=int, default=20)
    ap.add_argument("--shift-aug", type=float, nargs=2, default=None, metavar=("MAX_DX", "MAX_DY"),
                    help="random in-plane translation of the whole cloud, e.g. 0.15 0.10 (off by default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    paths = a.demos or [str(DEMOS / f"{a.obj}__human_{a.obj}.npz")]
    D = load_demos(paths, a.n_obs, a.horizon)
    if a.max_eps is not None:
        keep = D["ep"] < a.max_eps
        D = {k: (v[keep] if k != "cloud" else v) for k, v in D.items()}
    n_eps = int(D["ep"].max()) + 1
    out = Path(a.out or REPO / "stage2" / "checkpoints_oc" /
               f"{a.obj}_dp3{'_state' if a.use_state else ''}{'_shift' if a.shift_aug else ''}_e{n_eps}_s{a.seed}")
    out.mkdir(parents=True, exist_ok=True)

    act_lo, act_hi = D["act"].reshape(-1, 6).min(0), D["act"].reshape(-1, 6).max(0)
    st_lo, st_hi = D["state"].reshape(-1, 6).min(0), D["state"].reshape(-1, 6).max(0)
    cfg = dict(n_obs=a.n_obs, horizon=a.horizon, use_state=a.use_state, act_lo=act_lo.tolist(),
               act_hi=act_hi.tolist(), state_lo=st_lo.tolist(), state_hi=st_hi.tolist())
    pol = DP3(**cfg).to(dev)
    ema = EMA(pol)
    opt = torch.optim.AdamW(pol.parameters(), lr=a.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)

    cloud = torch.from_numpy(D["cloud"]).to(dev)                  # float16
    idx = torch.from_numpy(D["idx"]).to(dev)
    act = torch.from_numpy(D["act"]).to(dev)
    state = torch.from_numpy(D["state"]).to(dev)
    N = len(idx)
    print(f"{a.obj}: {n_eps} episodes, {N} samples, {sum(p.numel() for p in pol.parameters())/1e6:.2f}M params -> {out}")

    val_pl = placements(np.random.default_rng(777), a.val_n, split="interp")
    log, best = [], (-1, None)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        b = torch.randint(0, N, (a.batch,), device=dev)
        clouds = cloud[idx[b]].float()                              # (B, n_obs, P, 3)
        clouds = clouds + 0.002 * torch.randn_like(clouds)          # light point jitter
        if a.shift_aug:
            clouds = shift_aug(clouds, a.shift_aug)
        loss = pol.loss(clouds, act[b], state[b] if a.use_state else None)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(pol)
        if step % 200 == 0:
            log.append(dict(step=step, loss=float(loss), t=round(time.time() - t0)))
        if step % a.val_every == 0 or step == a.steps:
            ck = dict(cfg=cfg, ema=ema.m.state_dict(), step=step, args=vars(a))
            torch.save(ck, out / "last.pt")
            res = summarise(rollout(ema.m, a.obj, val_pl, dev, seed=777))
            print(f"step {step}  loss {float(loss):.4f}  val closed-loop {res['k']}/{res['n']}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
            log.append(dict(step=step, val=res))
            if res["success"] >= best[0]:
                best = (res["success"], step)
                torch.save(ck, out / "best.pt")
    (out / "train_log.json").write_text(json.dumps(dict(best_val=best, log=log, n_eps=n_eps, samples=N), indent=1))
    print(f"best val {best[0]:.2f} at step {best[1]}")


if __name__ == "__main__":
    main()
