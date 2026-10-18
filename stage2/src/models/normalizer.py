"""Action Normalizer for 3D Diffusion Policy.

Crucial mathematical requirement for Diffusion Models:
The forward diffusion process assumes data has variance ~1.0 matching standard Gaussian noise N(0, I).
Physical robot actions have small variance (e.g., standard deviation of translation ~0.05 m).
Without normalization, noise dominates the signal by 20x and reverse sampling predicts ~1.0 m (1000 mm).
Normalizing (A - mean) / std guarantees that DDPM operates on unit-variance manifolds and denormalizes
cleanly into physical metric units at inference.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LinearNormalizer(nn.Module):
    """Normalizes and denormalizes action tensors using precomputed dataset statistics."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-4):
        super().__init__()
        # Clamp std to avoid division by zero on static axes (e.g. fixed rotation)
        clamped_std = torch.clamp(std, min=eps)
        self.register_buffer("mean", mean)
        self.register_buffer("std", clamped_std)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean
