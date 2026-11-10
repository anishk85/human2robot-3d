"""Conditional Flow Matching (CFM) Policy for 3D Action Chunk Prediction.

Implements:
1. Optimal Transport (OT) displacement interpolation path between prior Gaussian noise and target action chunks.
2. Straight-line conditional vector field objective u_t(x_1 | x_0) = x_1 - (1 - sigma_min) x_0.
3. 1D Temporal U-Net backbone conditioned on PointNet++ 3D point cloud and proprioceptive state.
4. Ultra-fast 2-step Euler ODE solver for deterministic, low-latency sampling (dt = 0.5, t=0 -> 0.5 -> 1.0).
5. Integration with LinearNormalizer and Damped Kinematic Prior.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion import DiffusionUNet1D
from .normalizer import LinearNormalizer
from .pointnet import PointNet2Encoder


class CFMPolicy(nn.Module):
    """Conditional Flow Matching (CFM) Policy with Optimal Transport vector field."""

    def __init__(
        self,
        action_dim: int = 10,
        pred_horizon: int = 8,
        cloud_dim: int = 256,
        prop_dim: int = 64,
        prop_in_dim: int = 8,
        time_dim: int = 128,
        sigma_min: float = 1e-4,
        normalizer: LinearNormalizer | None = None,
        loss_weights: tuple[float, float, float] | None = (2.0, 0.5, 3.0),
        use_residual: bool = True,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.pred_horizon = pred_horizon
        self.sigma_min = sigma_min
        self.normalizer = normalizer
        self.loss_weights = loss_weights
        self.use_residual = use_residual

        # 1. Hierarchical 3D Point Cloud Encoder
        self.cloud_encoder = PointNet2Encoder(in_channel=0, out_dim=cloud_dim)

        # 2. Proprioception & Kinematic Velocity Encoder
        self.proprio_encoder = nn.Sequential(
            nn.Linear(prop_in_dim, prop_dim),
            nn.Mish(),
            nn.Linear(prop_dim, prop_dim),
        )

        total_cond_dim = cloud_dim + prop_dim

        # 3. 1D Temporal Vector Field Network (U-Net)
        self.net = DiffusionUNet1D(
            action_dim=action_dim,
            cond_dim=total_cond_dim,
            time_dim=time_dim,
            channels=[64, 128, 256],
        )

    def extract_features(self, cloud: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Extract conditioning observation features.
        
        Args:
            cloud: (B, N, 3) point cloud in canonical TCP frame
            proprio: (B, prop_in_dim) proprioceptive state and velocities
        Returns:
            cond: (B, cloud_dim + prop_dim)
        """
        z_cloud = self.cloud_encoder(cloud)
        z_prop = self.proprio_encoder(proprio)
        return torch.cat([z_cloud, z_prop], dim=-1)

    def forward_vector_field(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Evaluate the learned vector field v_theta(x, t, cond).
        
        Args:
            x: (B, H, action_dim) current flow state
            t: (B,) continuous time in [0, 1]
            cond: (B, cond_dim) observation condition
        Returns:
            v: (B, H, action_dim) velocity vector field
        """
        # Scale continuous time t in [0, 1] to match sinusoidal embedding frequency range (0 to 1000)
        t_scaled = t * 1000.0
        return self.net(x, t_scaled, cond)

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        return_dict: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Compute Optimal Transport Conditional Flow Matching (OT-CFM) regression loss.
        
        x_1: data target (normalized action chunk)
        x_0: Gaussian noise prior ~ N(0, I)
        t ~ Uniform(0, 1)
        x_t = (1 - (1 - sigma_min) * t) * x_0 + t * x_1
        u_t(x_1 | x_0) = x_1 - (1 - sigma_min) * x_0
        Loss = E || v_theta(x_t, t, cond) - u_t ||^2
        """
        actions = batch["action"]  # (B, H, 10)
        if self.normalizer is not None:
            actions = self.normalizer.normalize(actions)

        B, H, D = actions.shape
        device = actions.device

        cond = self.extract_features(batch["cloud"], batch["proprio"])

        # Sample prior noise and continuous time
        x_0 = torch.randn_like(actions)
        x_1 = actions
        t = torch.rand(B, device=device)  # (B,) in [0, 1]
        t_view = t.view(B, 1, 1)

        # Optimal Transport straight-line probability path
        x_t = (1.0 - (1.0 - self.sigma_min) * t_view) * x_0 + t_view * x_1
        # Target velocity field
        u_t = x_1 - (1.0 - self.sigma_min) * x_0

        # Predict vector field
        v_pred = self.forward_vector_field(x_t, t, cond)

        # Weighted MSE Loss
        if self.loss_weights is not None:
            w_pos, w_rot, w_ap = self.loss_weights
            weights = torch.tensor(
                [w_pos, w_pos, w_pos, w_rot, w_rot, w_rot, w_rot, w_rot, w_rot, w_ap],
                device=device,
                dtype=actions.dtype,
            ).view(1, 1, 10)
            loss = (F.mse_loss(v_pred, u_t, reduction="none") * weights).mean()
        else:
            loss = F.mse_loss(v_pred, u_t)

        if return_dict:
            return loss, {"loss": loss.item()}
        return loss

    @torch.no_grad()
    def predict_action(
        self,
        cloud: torch.Tensor,
        proprio: torch.Tensor,
        num_steps: int = 2,
    ) -> torch.Tensor:
        """Generate action trajectory chunk via Euler ODE integration.
        
        Default: 2-step Euler solver (t = 0.0 -> 0.5 -> 1.0, dt = 0.5).
        
        Args:
            cloud: (B, N, 3) or (N, 3) point cloud
            proprio: (B, prop_in_dim) or (prop_in_dim,) proprioception state
            num_steps: number of Euler integration steps (default: 2)
        Returns:
            action_chunk: (B, H, 10) predicted actions in physical units
        """
        if cloud.ndim == 2:
            cloud = cloud.unsqueeze(0)
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)

        device = cloud.device
        B = cloud.shape[0]

        cond = self.extract_features(cloud, proprio)

        # Sample initial state from standard normal prior x_0 ~ N(0, I)
        x = torch.randn(B, self.pred_horizon, self.action_dim, device=device)

        dt = 1.0 / float(num_steps)
        for i in range(num_steps):
            t_val = float(i) * dt
            t = torch.full((B,), t_val, device=device, dtype=torch.float32)
            v = self.forward_vector_field(x, t, cond)
            x = x + dt * v

        # Denormalize
        if self.normalizer is not None:
            x = self.normalizer.denormalize(x)

        # Add Kinematic Prior if residual learning is enabled
        if self.use_residual and proprio.shape[-1] >= 5:
            v_t = proprio[:, 2:5]
            gamma = 0.88
            kin_prior = torch.zeros_like(x)
            kin_prior[:, :, 3:9] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device, dtype=x.dtype
            )
            for h in range(self.pred_horizon):
                decay_sum = sum(gamma ** k for k in range(h + 1))
                kin_prior[:, h, :3] = v_t * decay_sum
            x = kin_prior + x

        return x
