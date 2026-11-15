"""DP3-style policy for the object-centric pipeline.

* Encoder: DP3's simple point encoder (per-point MLP 3->64->128->256 with LayerNorm, max-pool,
  projection to 64 + LayerNorm). DP3 (arXiv 2403.03954) found this beats PointNet/PointNet++ by a
  wide margin in the few-demo regime, which is exactly where the old PointNet++ policy failed.
* Observation: the last `n_obs` rendered clouds. Robot state (TCP, jaw) is OFF by default --
  with it, few-demo policies learn to continue their own motion (copycat; arXiv 2509.18644,
  robomimic 2108.03298). `use_state=True` is kept as an ablation.
* Action chunk (H steps), relative to the current TCP: [dx, dy, dz, sin2yaw, cos2yaw, close].
  The jaw is 180-deg symmetric, hence the doubled-angle encoding.
* Denoiser: the existing 1D conditional U-Net (stage2/src/models/diffusion.py); DDIM sampling
  starts at t = T-1 (the old sampler started at t = 90 of 100).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.diffusion import DiffusionUNet1D  # noqa: E402

ACT_DIM = 6
STATE_DIM = 6   # tcp xyz, sin2yaw, cos2yaw, jaw


class DP3Encoder(nn.Module):
    def __init__(self, out_dim: int = 64):
        super().__init__()
        dims = [3, 64, 128, 256]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.ReLU()]
        self.mlp = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Linear(256, out_dim), nn.LayerNorm(out_dim))

    def forward(self, pts):                     # (B, N, 3)
        return self.proj(self.mlp(pts).max(dim=1).values)


class Normalizer(nn.Module):
    """Per-dimension min-max to [-1, 1], fitted on the TRAIN fold only."""

    def __init__(self, lo: torch.Tensor, hi: torch.Tensor):
        super().__init__()
        span = torch.clamp(hi - lo, min=1e-4)
        self.register_buffer("lo", lo.float())
        self.register_buffer("span", span.float())

    def norm(self, x):
        return 2 * (x - self.lo) / self.span - 1

    def denorm(self, x):
        return (x + 1) / 2 * self.span + self.lo


class DP3(nn.Module):
    def __init__(self, n_obs: int = 2, horizon: int = 16, use_state: bool = False,
                 act_lo=None, act_hi=None, state_lo=None, state_hi=None, T: int = 100):
        super().__init__()
        self.n_obs, self.horizon, self.use_state, self.T = n_obs, horizon, use_state, T
        self.enc = DP3Encoder(64)
        cond = 64 * n_obs
        if use_state:
            self.state_mlp = nn.Sequential(nn.Linear(STATE_DIM * n_obs, 64), nn.ReLU(), nn.Linear(64, 64))
            cond += 64
        self.unet = DiffusionUNet1D(action_dim=ACT_DIM, cond_dim=cond, time_dim=128, channels=[64, 128, 256])
        self.act_norm = Normalizer(torch.as_tensor(act_lo), torch.as_tensor(act_hi))
        if use_state:
            self.state_norm = Normalizer(torch.as_tensor(state_lo), torch.as_tensor(state_hi))
        # squared-cosine schedule (DP default) -- documented, unlike the old "cosine" docstring
        s = 0.008
        t = torch.linspace(0, T, T + 1) / T
        ac = torch.cos((t + s) / (1 + s) * np.pi / 2) ** 2
        ac = ac / ac[0]
        betas = torch.clamp(1 - ac[1:] / ac[:-1], 0, 0.999)
        self.register_buffer("alphas_cumprod", torch.cumprod(1 - betas, 0))

    def cond(self, clouds, state=None):          # clouds (B, n_obs, N, 3)
        B = clouds.shape[0]
        z = self.enc(clouds.flatten(0, 1).float()).view(B, -1)
        if self.use_state:
            z = torch.cat([z, self.state_mlp(self.state_norm.norm(state).flatten(1))], -1)
        return z

    def loss(self, clouds, actions, state=None):
        x0 = self.act_norm.norm(actions)
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        eps = torch.randn_like(x0)
        a = self.alphas_cumprod[t].view(B, 1, 1)
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        return F.mse_loss(self.unet(xt, t, self.cond(clouds, state)), eps)

    @torch.no_grad()
    def act(self, clouds, state=None, steps: int = 10):
        c = self.cond(clouds, state)
        B = c.shape[0]
        x = torch.randn(B, self.horizon, ACT_DIM, device=c.device)
        ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        for i, t in enumerate(ts):
            a_t = self.alphas_cumprod[t]
            a_p = self.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=c.device)
            eps = self.unet(x, torch.full((B,), t, device=c.device, dtype=torch.long), c)
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1.5, 1.5)
            x = a_p.sqrt() * x0 + (1 - a_p).sqrt() * eps
        return self.act_norm.denorm(x)


class EMA:
    def __init__(self, model, decay=0.995):
        self.m = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for pe, p in zip(self.m.parameters(), model.parameters()):
            pe.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for be, b in zip(self.m.buffers(), model.buffers()):
            be.copy_(b)


# ---------------------------------------------------------------- data
def shift_aug(clouds, max_xy):
    """Translate each sample's whole cloud by one random in-plane offset (same for all n_obs frames).

    clouds: (B, n_obs, N, 3). Actions are relative to the current TCP, and the gripper, object and
    goal all move together, so the relative geometry -- and therefore the target action -- is
    unchanged. This stops the point encoder (absolute xyz, no translation invariance) from tying the
    skill to where it saw objects in TRAIN_REGION. z is never shifted (table height is fixed).
    """
    B = clouds.shape[0]
    lim = torch.tensor([max_xy[0], max_xy[1], 0.0], device=clouds.device, dtype=clouds.dtype)
    off = (2 * torch.rand(B, 1, 1, 3, device=clouds.device, dtype=clouds.dtype) - 1) * lim
    return clouds + off


def yaw_feat(yaw):
    return np.stack([np.sin(2 * yaw), np.cos(2 * yaw)], -1)


def load_demos(paths, n_obs=2, horizon=16):
    """Build (obs index, action chunk, state) arrays from generated demo files.

    Returns dict of numpy arrays; obs is stored once (clouds) and gathered by index at batch time.
    """
    clouds, idx_obs, acts, states, ep_id = [], [], [], [], []
    off, ep_base = 0, 0
    for p in paths:
        d = np.load(p)
        ends = d["ep_ends"]
        starts = np.r_[0, ends[:-1]]
        tcp, yaw, jaw = d["tcp"], d["jaw_yaw"], d["jaw"]
        a_tcp, a_yaw, a_cl = d["act_tcp"], d["act_yaw"], d["act_close"]
        clouds.append(d["cloud"])
        for e, (s, t_end) in enumerate(zip(starts, ends)):
            for t in range(s, t_end):
                hist = [max(s, t - k) for k in range(n_obs - 1, -1, -1)]
                fut = [min(t + k, t_end - 1) for k in range(horizon)]
                rel = a_tcp[fut] - tcp[t]
                acts.append(np.concatenate([rel, yaw_feat(a_yaw[fut]), a_cl[fut, None]], -1))
                idx_obs.append(np.array(hist) + off)
                states.append(np.concatenate([tcp[hist], yaw_feat(yaw[hist]), jaw[hist, None]], -1))
                ep_id.append(ep_base + e)
        off += len(d["tcp"])
        ep_base += len(ends)
    return dict(cloud=np.concatenate(clouds), idx=np.stack(idx_obs), act=np.stack(acts).astype(np.float32),
                state=np.stack(states).astype(np.float32), ep=np.array(ep_id))
