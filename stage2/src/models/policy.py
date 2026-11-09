"""DP3 Policy: 3D Diffusion Policy for Robot Action Trajectories.

Unifies:
1. PointNet++ Set Abstraction 3D Visual Backbone (z_cloud in R^256)
2. Proprioception MLP for aperture and grasp state (z_prop in R^64)
3. 1D Temporal Denoising Diffusion U-Net for action trajectory chunks (H=16)
4. Fast DDIM reverse sampling for real-time robot policy rollout
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion import DDPMScheduler, DiffusionUNet1D
from .normalizer import LinearNormalizer
from .pointnet import PointNet2Encoder


class DP3Policy(nn.Module):
    """3D Diffusion Policy (DP3)."""

    def __init__(
        self,
        action_dim: int = 10,
        pred_horizon: int = 8,
        cloud_dim: int = 256,
        prop_dim: int = 64,
        prop_in_dim: int = 8,
        time_dim: int = 128,
        num_train_timesteps: int = 100,
        normalizer: LinearNormalizer | None = None,
        loss_weights: tuple[float, float, float] | None = None,
        use_residual: bool = False,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.pred_horizon = pred_horizon
        self.normalizer = normalizer
        self.loss_weights = loss_weights
        self.use_residual = use_residual

        # 1. Hierarchical 3D Point Cloud Encoder
        self.cloud_encoder = PointNet2Encoder(in_channel=0, out_dim=cloud_dim)

        # 2. Proprioception Encoder (aperture, grasp, velocity conditioning)
        self.proprio_encoder = nn.Sequential(
            nn.Linear(prop_in_dim, prop_dim),
            nn.Mish(),
            nn.Linear(prop_dim, prop_dim),
        )

        total_cond_dim = cloud_dim + prop_dim

        # 3. 1D Temporal Diffusion U-Net
        self.diffusion_model = DiffusionUNet1D(
            action_dim=action_dim,
            cond_dim=total_cond_dim,
            time_dim=time_dim,
            channels=[64, 128, 256],
        )

        # 4. DDPM Noise Scheduler
        self.scheduler = DDPMScheduler(num_timesteps=num_train_timesteps)

    def extract_features(self, cloud: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Extract conditioning observation features.
        
        Args:
            cloud: (B, N, 3) point cloud in canonical TCP frame
            proprio: (B, 2) [aperture, grasp]
        Returns:
            cond: (B, total_cond_dim)
        """
        z_cloud = self.cloud_encoder(cloud)
        z_prop = self.proprio_encoder(proprio)
        return torch.cat([z_cloud, z_prop], dim=-1)

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute diffusion training loss for a batch.
        
        Args:
            batch: dict containing:
                - 'cloud': (B, N, 3)
                - 'proprio': (B, 2)
                - 'action': (B, H, 10) clean target action chunk
        Returns:
            loss: scalar MSE / Smooth L1 loss
        """
        actions = batch["action"]
        if self.normalizer is not None:
            actions = self.normalizer.normalize(actions)
        B = actions.shape[0]
        device = actions.device

        # Extract conditioning features
        cond = self.extract_features(batch["cloud"], batch["proprio"])

        # Sample random diffusion timesteps
        timesteps = torch.randint(0, self.scheduler.num_timesteps, (B,), device=device).long()

        # Sample Gaussian noise
        noise = torch.randn_like(actions)

        # Add noise to target actions (forward diffusion)
        self.scheduler.to(device)
        noisy_actions = self.scheduler.add_noise(actions, noise, timesteps)

        # Predict noise
        pred_noise = self.diffusion_model(noisy_actions, timesteps, cond)

        # Smooth L1 loss provides cleaner convergence than pure MSE
        if self.loss_weights is not None:
            w_pos, w_rot, w_ap = self.loss_weights
            weights = torch.tensor(
                [w_pos, w_pos, w_pos, w_rot, w_rot, w_rot, w_rot, w_rot, w_rot, w_ap],
                device=device,
                dtype=actions.dtype,
            ).view(1, 1, 10)
            per_elem_loss = F.smooth_l1_loss(pred_noise, noise, reduction="none")
            return (per_elem_loss * weights).mean()

        return F.smooth_l1_loss(pred_noise, noise)

    @torch.no_grad()
    def predict_action(
        self,
        cloud: torch.Tensor,
        proprio: torch.Tensor,
        num_inference_steps: int = 10,
    ) -> torch.Tensor:
        """Generate action trajectory chunk via fast DDIM reverse sampling.
        
        Args:
            cloud: (B, N, 3) or (N, 3) point cloud in canonical TCP frame
            proprio: (B, 2) or (2,) [aperture, grasp]
            num_inference_steps: number of DDIM denoising steps (default: 10)
        Returns:
            action_chunk: (B, H, 10) predicted relative actions
        """
        if cloud.ndim == 2:
            cloud = cloud.unsqueeze(0)
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)

        device = cloud.device
        B = cloud.shape[0]
        self.scheduler.to(device)

        cond = self.extract_features(cloud, proprio)
        shape = (B, self.pred_horizon, self.action_dim)

        action_chunk = self.scheduler.ddim_sample(
            self.diffusion_model,
            cond=cond,
            shape=shape,
            num_inference_steps=num_inference_steps,
        )
        if self.normalizer is not None:
            action_chunk = self.normalizer.denormalize(action_chunk)

        if self.use_residual and proprio.shape[-1] >= 5:
            # Reconstruct kinematic prior chunk on the fly from proprio velocity
            v_t = proprio[:, 2:5]  # (B, 3)
            gamma = 0.88
            kin_prior = torch.zeros_like(action_chunk)
            kin_prior[:, :, 3:9] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device, dtype=action_chunk.dtype
            )
            for h in range(self.pred_horizon):
                decay_sum = sum(gamma ** k for k in range(h + 1))
                kin_prior[:, h, :3] = v_t * decay_sum
            action_chunk = kin_prior + action_chunk

        return action_chunk
