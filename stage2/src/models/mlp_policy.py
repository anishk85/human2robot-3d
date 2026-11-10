"""Direct Residual MLP Policy for 3D Robot Action Chunk Prediction.

Features:
1. Hierarchical PointNet++ visual backbone (z_cloud in R^256).
2. Proprioception MLP for aperture and kinematic velocity (z_prop in R^64).
3. Pre-LayerNorm Residual Highway MLP predicting normalized residual actions Delta A in R^{H x 10}.
4. Automatic Damped Kinematic Prior reconstruction (gamma=0.88) on the fly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .normalizer import LinearNormalizer
from .pointnet import PointNet2Encoder


class ResidualMLPBlock(nn.Module):
    """Pre-LayerNorm Residual MLP block with Mish activation and Dropout."""

    def __init__(self, dim: int, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.Mish(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DirectResidualMLPPolicy(nn.Module):
    """Direct Residual MLP Policy for Action Trajectory Prediction."""

    def __init__(
        self,
        action_dim: int = 10,
        pred_horizon: int = 8,
        cloud_dim: int = 256,
        prop_dim: int = 64,
        prop_in_dim: int = 8,
        hidden_dim: int = 512,
        num_blocks: int = 3,
        dropout: float = 0.05,
        normalizer: LinearNormalizer | None = None,
        loss_weights: tuple[float, float, float] | None = (2.0, 0.5, 3.0),
        use_residual: bool = True,
        use_point_cloud: bool = True,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.pred_horizon = pred_horizon
        self.normalizer = normalizer
        self.loss_weights = loss_weights
        self.use_residual = use_residual
        self.use_point_cloud = use_point_cloud

        # 1. 3D Point Cloud Encoder
        if self.use_point_cloud:
            self.cloud_encoder = PointNet2Encoder(in_channel=0, out_dim=cloud_dim)
            in_dim = cloud_dim + prop_dim
        else:
            self.cloud_encoder = None
            in_dim = prop_dim

        # 2. Proprioception & Kinematic Velocity Encoder
        self.proprio_encoder = nn.Sequential(
            nn.Linear(prop_in_dim, prop_dim),
            nn.Mish(),
            nn.Linear(prop_dim, prop_dim),
        )

        # 3. Residual MLP Backbone
        self.proj_in = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
        )
        self.blocks = nn.ModuleList([
            ResidualMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)
        ])

        # 4. Output Action Head
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Mish(),
            nn.Linear(hidden_dim // 2, pred_horizon * action_dim),
        )

    def extract_features(self, cloud: torch.Tensor | None, proprio: torch.Tensor) -> torch.Tensor:
        z_prop = self.proprio_encoder(proprio)
        if self.use_point_cloud and cloud is not None:
            z_cloud = self.cloud_encoder(cloud)
            return torch.cat([z_cloud, z_prop], dim=-1)
        return z_prop

    def forward_net(self, cloud: torch.Tensor | None, proprio: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(cloud, proprio)
        x = self.proj_in(feat)
        for block in self.blocks:
            x = block(x)
        out = self.head(x)
        return out.view(-1, self.pred_horizon, self.action_dim)

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        return_dict: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Compute weighted Smooth L1 regression loss on normalized residual action targets."""
        actions = batch["action"]  # (B, H, 10)
        if self.normalizer is not None:
            actions = self.normalizer.normalize(actions)
        device = actions.device

        cloud = batch.get("cloud") if self.use_point_cloud else None
        pred_norm = self.forward_net(cloud, batch["proprio"])

        if self.loss_weights is not None:
            w_pos, w_rot, w_ap = self.loss_weights
            weights = torch.tensor(
                [w_pos, w_pos, w_pos, w_rot, w_rot, w_rot, w_rot, w_rot, w_rot, w_ap],
                device=device,
                dtype=actions.dtype,
            ).view(1, 1, 10)
            per_elem_loss = F.smooth_l1_loss(pred_norm, actions, reduction="none")
            loss = (per_elem_loss * weights).mean()
        else:
            loss = F.smooth_l1_loss(pred_norm, actions)

        if return_dict:
            return loss, {"loss": loss.item()}
        return loss

    @torch.no_grad()
    def predict_action(
        self,
        cloud: torch.Tensor | None,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        """Generate action trajectory chunk in physical metric units."""
        if cloud is not None and cloud.ndim == 2:
            cloud = cloud.unsqueeze(0)
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)

        device = proprio.device
        pred_norm = self.forward_net(cloud, proprio)

        if self.normalizer is not None:
            pred = self.normalizer.denormalize(pred_norm)
        else:
            pred = pred_norm

        # Reconstruct kinematic prior on the fly if operating in residual mode
        if self.use_residual and proprio.shape[-1] >= 5:
            v_t = proprio[:, 2:5]  # (B, 3) linear velocity in TCP frame
            gamma = 0.88
            kin_prior = torch.zeros_like(pred)
            kin_prior[:, :, 3:9] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device, dtype=pred.dtype
            )
            for h in range(self.pred_horizon):
                decay_sum = sum(gamma ** k for k in range(h + 1))
                kin_prior[:, h, :3] = v_t * decay_sum
            pred = kin_prior + pred

        return pred
