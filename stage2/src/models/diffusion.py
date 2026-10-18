"""1D Temporal Denoising Diffusion Model for 3D Robot Action Chunks (DP3).

Maps noisy future action trajectories A_t^(k) and conditioning features c_t to predicted noise eps.
Consumes continuous 10D actions:
  - Delta translation: (3,)
  - Delta 6D rotation: (6,)
  - Delta aperture: (1,)
Over a prediction horizon of H=16 steps.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embeddings for diffusion timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish activation block."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.gn = nn.GroupNorm(8, out_channels)
        self.act = nn.Mish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.conv(x)))


class ConditionalResidualBlock1D(nn.Module):
    """1D Residual Block with FiLM (Feature-wise Linear Modulation) conditioning."""

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, kernel_size: int = 3):
        super().__init__()
        self.block1 = Conv1dBlock(in_channels, out_channels, kernel_size)
        self.block2 = Conv1dBlock(out_channels, out_channels, kernel_size)

        # FiLM projection: scale and shift
        self.cond_proj = nn.Linear(cond_dim, out_channels * 2)

        if in_channels != out_channels:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H) temporal action sequence
            cond: (B, cond_dim) combined conditioning vector
        """
        res = self.residual_conv(x)
        h = self.block1(x)

        # Apply FiLM conditioning
        cond_embed = self.cond_proj(cond).unsqueeze(-1)  # (B, 2*out_channels, 1)
        scale, shift = torch.chunk(cond_embed, 2, dim=1)
        h = h * (scale + 1.0) + shift

        h = self.block2(h)
        return h + res


class DiffusionUNet1D(nn.Module):
    """1D Temporal U-Net for denoising action trajectories."""

    def __init__(
        self,
        action_dim: int = 10,
        cond_dim: int = 320,  # 256 (cloud) + 64 (proprio)
        time_dim: int = 128,
        channels: list[int] = [64, 128, 256],
    ):
        super().__init__()
        self.action_dim = action_dim
        self.cond_dim = cond_dim

        # Timestep embedding MLP
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.Mish(),
            nn.Linear(time_dim * 2, time_dim),
        )
        total_cond_dim = cond_dim + time_dim

        # Input projection
        self.in_proj = nn.Conv1d(action_dim, channels[0], 1)

        # Down-sampling blocks
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.down_blocks.append(
                ConditionalResidualBlock1D(channels[i], channels[i], total_cond_dim)
            )
            self.down_samples.append(nn.Conv1d(channels[i], channels[i + 1], 3, stride=2, padding=1))

        # Mid / Bottleneck block
        self.mid_block1 = ConditionalResidualBlock1D(channels[-1], channels[-1], total_cond_dim)
        self.mid_block2 = ConditionalResidualBlock1D(channels[-1], channels[-1], total_cond_dim)

        # Up-sampling blocks
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        for i in reversed(range(len(channels) - 1)):
            self.up_samples.append(
                nn.ConvTranspose1d(channels[i + 1], channels[i], 4, stride=2, padding=1)
            )
            # Concat skip connection from down path
            self.up_blocks.append(
                ConditionalResidualBlock1D(channels[i] * 2, channels[i], total_cond_dim)
            )

        # Output projection back to action space
        self.out_block = ConditionalResidualBlock1D(channels[0], channels[0], total_cond_dim)
        self.out_proj = nn.Conv1d(channels[0], action_dim, 1)

    def forward(self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            noisy_actions: (B, H, action_dim)
            timesteps: (B,) diffusion step indices
            cond: (B, cond_dim) observation features
        Returns:
            eps_pred: (B, H, action_dim)
        """
        # (B, H, D) -> (B, D, H)
        x = noisy_actions.transpose(1, 2)
        t_embed = self.time_mlp(timesteps)
        c = torch.cat([cond, t_embed], dim=-1)

        x = self.in_proj(x)
        skips = []
        for block, down in zip(self.down_blocks, self.down_samples):
            x = block(x, c)
            skips.append(x)
            x = down(x)

        x = self.mid_block1(x, c)
        x = self.mid_block2(x, c)

        for up, block in zip(self.up_samples, self.up_blocks):
            x = up(x)
            skip = skips.pop()
            x = torch.cat([x, skip], dim=1)
            x = block(x, c)

        x = self.out_block(x, c)
        x = self.out_proj(x)
        return x.transpose(1, 2)  # (B, H, D)


class DDPMScheduler:
    """Cosine Denoising Diffusion Probabilistic Model (DDPM) Scheduler."""

    def __init__(self, num_timesteps: int = 100, beta_start: float = 0.0001, beta_end: float = 0.02):
        self.num_timesteps = num_timesteps
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

    def to(self, device: torch.device) -> DDPMScheduler:
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.alphas_cumprod_prev = self.alphas_cumprod_prev.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        self.posterior_variance = self.posterior_variance.to(device)
        return self

    def add_noise(
        self, original_samples: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Forward diffusion process q(x_t | x_0)."""
        sqrt_alpha = self.sqrt_alphas_cumprod[timesteps].view(-1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[timesteps].view(-1, 1, 1)
        return sqrt_alpha * original_samples + sqrt_one_minus_alpha * noise

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        cond: torch.Tensor,
        shape: tuple[int, int, int],
        num_inference_steps: int = 10,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """Fast DDIM deterministic sampling for real-time robot policy rollout."""
        device = cond.device
        B, H, D = shape
        img = torch.randn(shape, device=device)

        step_ratio = self.num_timesteps // num_inference_steps
        timesteps = list(range(0, self.num_timesteps, step_ratio))
        timesteps = list(reversed(timesteps))

        for i, step in enumerate(timesteps):
            t = torch.full((B,), step, device=device, dtype=torch.long)
            eps_pred = model(img, t, cond)

            alpha_t = self.alphas_cumprod[step]
            prev_step = timesteps[i + 1] if i + 1 < len(timesteps) else -1
            alpha_prev = self.alphas_cumprod[prev_step] if prev_step >= 0 else torch.tensor(1.0, device=device)

            pred_x0 = (img - torch.sqrt(1.0 - alpha_t) * eps_pred) / torch.sqrt(alpha_t)
            dir_xt = torch.sqrt(1.0 - alpha_prev) * eps_pred
            img = torch.sqrt(alpha_prev) * pred_x0 + dir_xt

        return img
