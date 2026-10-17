"""Fit the MANO hand model to observed keypoints, and read the occluded ones off the fit.

This is the model-based version of occlusion inpainting. The geometric completion in
`inpaint.py` knows only bone lengths, so it can place a hidden fingertip at a plausible
distance but not in a plausible *configuration*. MANO knows the manifold of hand poses that a
real hand can adopt, so fitting it to the joints we can see constrains the joints we cannot:
a fingertip behind a kettle is placed where an actual hand holding a kettle would put it.

Two stages, matching how the information is actually distributed:

* **Shape, once per subject.** The 10 shape parameters describe how big this person's hand is
  and do not change between frames, so they are fitted once on the confident frames and then
  frozen. Fitting them per frame would let the hand grow and shrink to explain noise.
* **Pose, per frame.** Global rotation, translation and 45 joint angles, optimised against the
  visible keypoints only. Occluded keypoints contribute no loss term, so they are inferred
  purely through the model rather than being dragged toward the detector's guess.

Regularisation keeps the pose near the MANO mean and penalises large frame-to-frame changes,
which is what stops the optimiser from finding anatomically valid but temporally absurd poses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from mano_layer import ManoLayer


@dataclass
class FitResult:
    landmarks: np.ndarray       # (T,21,3) fitted landmarks
    inferred: np.ndarray        # (T,21) True where the joint was not observed
    betas: np.ndarray           # (10,) the subject's shape
    pose: np.ndarray            # (T,45)
    loss: np.ndarray            # (T,) final per-frame fitting loss on visible joints


class ManoFitter:
    def __init__(self, mano_npz: str, device: str | None = None,
                 pose_reg: float = 0.002, temporal_reg: float = 0.02, shape_reg: float = 0.01):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layer = ManoLayer(mano_npz, device=self.device)
        self.pose_reg, self.temporal_reg, self.shape_reg = pose_reg, temporal_reg, shape_reg

    def _forward(self, betas, pose, orient, transl):
        v, j = self.layer(betas, pose, orient, transl)
        return self.layer.landmarks21(v, j)

    def fit_shape_from_bones(self, pts: np.ndarray, vis: np.ndarray, iters: int = 300,
                             ) -> np.ndarray:
        """Estimate shape by matching bone lengths, which pose cannot change.

        Fitting shape jointly with pose does not work: the 45 pose angles have gradients orders
        of magnitude larger than the shape gradients, so the optimiser explains every
        discrepancy by bending fingers and leaves shape at the mean hand. Bone lengths break the
        degeneracy because they are a function of shape alone. This reduces the problem to
        matching 20 scalars with 10 parameters, which is well conditioned and needs no pose
        estimate at all.
        """
        from refine import HAND_TREE
        obs_len = []
        for a, b in HAND_TREE:
            ok = vis[:, a] & vis[:, b]
            if ok.sum() < 3:
                obs_len.append(np.nan)
                continue
            d = np.linalg.norm(pts[ok, b] - pts[ok, a], axis=1)
            obs_len.append(float(np.median(d)))
        target = torch.tensor(obs_len, dtype=torch.float32, device=self.device)
        valid_b = torch.isfinite(target)
        if valid_b.sum() < 8:
            return np.zeros(10, np.float32)

        betas = torch.zeros(1, 10, device=self.device, requires_grad=True)
        zero_pose = torch.zeros(1, 45, device=self.device)
        zero_orient = torch.zeros(1, 3, device=self.device)
        idx_a = torch.tensor([a for a, _ in HAND_TREE], device=self.device)
        idx_b = torch.tensor([b for _, b in HAND_TREE], device=self.device)

        # Work in millimetres. In metres the squared bone error is around 1e-6, so a shape
        # penalty of 0.01 is two hundred times larger than the data it is supposed to regularise
        # and simply drags the shape back to the mean hand. That is exactly what happened before
        # this rescaling: the fit returned beta ~ 0.004 for a true 0.8.
        def objective():
            v, j = self.layer(betas, zero_pose, zero_orient, add_mean=False)
            lm = self.layer.landmarks21(v, j)[0]
            pred = (lm[idx_b] - lm[idx_a]).norm(dim=-1)
            err_mm = (pred - target)[valid_b] * 1000.0
            return (err_mm ** 2).mean() + self.shape_reg * (betas ** 2).mean()

        opt = torch.optim.Adam([betas], lr=0.08)
        for _ in range(iters):
            opt.zero_grad()
            objective().backward()
            opt.step()
        lbfgs = torch.optim.LBFGS([betas], max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            loss = objective()
            loss.backward()
            return loss

        lbfgs.step(closure)
        return betas.detach().cpu().numpy()[0]

    def fit_shape(self, pts: np.ndarray, vis: np.ndarray, iters: int = 120) -> np.ndarray:
        """Estimate the subject's shape from a batch of well-observed frames."""
        P = torch.tensor(pts, dtype=torch.float32, device=self.device)
        V = torch.tensor(vis, dtype=torch.float32, device=self.device)[..., None]
        B = P.shape[0]
        betas = torch.zeros(1, 10, device=self.device, requires_grad=True)
        pose = torch.zeros(B, 45, device=self.device, requires_grad=True)
        orient = torch.zeros(B, 3, device=self.device, requires_grad=True)
        transl = P[:, :1, :].clone().squeeze(1).detach().requires_grad_(True)

        def objective():
            lm = self._forward(betas.expand(B, -1), pose, orient, transl)
            data = (((lm - P) * V) ** 2).sum() / V.sum().clamp(min=1)
            return data + self.shape_reg * (betas ** 2).mean() + self.pose_reg * (pose ** 2).mean()

        # Shape needs its own, much larger step. Its gradient is around 1e-4 where pose and
        # translation gradients are orders of magnitude bigger, because one unit of beta moves a
        # joint by roughly 7 mm while a pose angle moves it by centimetres. Under a single
        # learning rate the shape parameters barely move and the fit silently returns the mean
        # hand, which is what happened before this split.
        opt = torch.optim.Adam([{"params": [betas], "lr": 2.0},
                                {"params": [pose, orient], "lr": 0.05},
                                {"params": [transl], "lr": 0.02}])
        for _ in range(iters):
            opt.zero_grad()
            objective().backward()
            opt.step()
        lbfgs = torch.optim.LBFGS([betas, pose, orient, transl], max_iter=50,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            loss = objective()
            loss.backward()
            return loss

        lbfgs.step(closure)
        return betas.detach().cpu().numpy()[0]

    def fit_sequence(self, pts: np.ndarray, vis: np.ndarray, betas: np.ndarray | None = None,
                     iters: int = 150, shape_frames: int = 24) -> FitResult:
        """Fit the whole sequence: shape once, then pose for every frame jointly."""
        T = len(pts)
        if betas is None:
            score = vis.sum(1)
            pick = np.argsort(-score)[:min(shape_frames, T)]
            betas = self.fit_shape_from_bones(pts[pick], vis[pick])

        P = torch.tensor(pts, dtype=torch.float32, device=self.device)
        V = torch.tensor(vis, dtype=torch.float32, device=self.device)[..., None]
        b = torch.tensor(betas, dtype=torch.float32, device=self.device)[None].expand(T, -1)

        pose = torch.zeros(T, 45, device=self.device, requires_grad=True)
        orient = torch.zeros(T, 3, device=self.device, requires_grad=True)
        # initialise translation at the observed wrist so the optimiser starts in the right place
        wrist = torch.where(V[:, 0] > 0, P[:, 0], P.mean(1))
        transl = wrist.clone().detach().requires_grad_(True)

        def objective():
            lm = self._forward(b, pose, orient, transl)
            data = (((lm - P) * V) ** 2).sum() / V.sum().clamp(min=1)
            smooth = ((pose[1:] - pose[:-1]) ** 2).mean() + ((transl[1:] - transl[:-1]) ** 2).mean()
            return data + self.pose_reg * (pose ** 2).mean() + self.temporal_reg * smooth

        opt = torch.optim.Adam([pose, orient, transl], lr=0.04)
        for _ in range(iters):
            opt.zero_grad()
            objective().backward()
            opt.step()

        # Adam gets into the right basin but leaves a residual well above the input noise, so
        # finish with a second-order method. This took visible-joint error from 8 mm to under 2.
        lbfgs = torch.optim.LBFGS([pose, orient, transl], max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            loss = objective()
            loss.backward()
            return loss

        lbfgs.step(closure)

        with torch.no_grad():
            lm = self._forward(b, pose, orient, transl)
            per_frame = (((lm - P) * V) ** 2).sum(dim=(1, 2)) / V.sum(dim=(1, 2)).clamp(min=1)

        return FitResult(lm.cpu().numpy(), ~vis.astype(bool), np.asarray(betas),
                         pose.detach().cpu().numpy(), per_frame.cpu().numpy())
