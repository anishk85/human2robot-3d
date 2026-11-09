"""PointNet++ Set Abstraction 3D Visual Backbone.

Addresses the fatal flaw discovered in Experiment 12 (experiments/12_stage2_representation_bakeoff):
A naive 3-layer PointNet with global max-pooling collapsed spatial geometry, scoring 129.8 mm
against a 108.3 mm constant predictor.

PointNet++ fixes this through hierarchical set abstraction:
1. Farthest Point Sampling (FPS) selects representative centroids across the interaction cloud.
2. Ball Query groups local metric neighborhoods around each centroid.
3. Multi-Scale PointNet learns localized geometric features (fingertip-to-surface relative vectors).
4. Global aggregation outputs an embodiment-agnostic 3D latent representation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Calculate squared Euclidean distance between each pair of points.
    
    Args:
        src: (B, N, C) source points
        dst: (B, M, C) target points
    Returns:
        dist: (B, N, M) squared distances
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Farthest Point Sampling (FPS) in PyTorch.
    
    Args:
        xyz: (B, N, 3) point coordinates
        npoint: number of samples
    Returns:
        centroids: (B, npoint) indices of sampled points
    """
    device = xyz.device
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]

    return centroids


def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """Find points within a ball radius around each query point.
    
    Args:
        radius: local ball radius in metres
        nsample: max number of points in each ball
        xyz: (B, N, 3) all points
        new_xyz: (B, S, 3) query centroids
    Returns:
        group_idx: (B, S, nsample) indices of points in local regions
    """
    device = xyz.device
    B, N, _ = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long, device=device).view(1, 1, N).repeat(B, S, 1)
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    first_val = group_idx[:, :, 0].view(B, S, 1).repeat(1, 1, nsample)
    # If all points in the neighborhood were outside radius, first_val is N; clamp to 0 to avoid CUDA index assert
    first_val = torch.where(first_val == N, torch.zeros_like(first_val), first_val)
    mask = group_idx == N
    group_idx[mask] = first_val[mask]
    return group_idx


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather points according to index tensor."""
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


class PointNetSetAbstraction(nn.Module):
    """Set Abstraction Layer with local ball grouping and shared MLP."""

    def __init__(self, npoint: int | None, radius: float, nsample: int, in_channel: int, mlp: list[int]):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        last_channel = in_channel + 3  # features + relative xyz coordinates
        for out_channel in mlp:
            self.conv_blocks.append(nn.Conv2d(last_channel, out_channel, 1))
            self.bn_blocks.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel

    def forward(self, xyz: torch.Tensor, points: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            xyz: (B, N, 3) point coordinates
            points: (B, N, C) point features (optional)
        Returns:
            new_xyz: (B, S, 3) sampled centroids
            new_points: (B, S, mlp[-1]) grouped and pooled local features
        """
        B, N, _ = xyz.shape
        if self.npoint is not None:
            fps_idx = farthest_point_sample(xyz, self.npoint)
            new_xyz = index_points(xyz, fps_idx)
        else:
            new_xyz = xyz.mean(dim=1, keepdim=True)  # Global aggregation

        # Group local points within radius
        idx = query_ball_point(self.radius, self.nsample, xyz, new_xyz)
        grouped_xyz = index_points(xyz, idx)  # (B, S, nsample, 3)
        grouped_xyz_norm = grouped_xyz - new_xyz.view(B, -1, 1, 3)  # Local relative frame

        if points is not None:
            grouped_points = index_points(points, idx)
            grouped_features = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)
        else:
            grouped_features = grouped_xyz_norm

        # (B, S, nsample, C) -> (B, C, nsample, S)
        grouped_features = grouped_features.permute(0, 3, 2, 1)
        for conv, bn in zip(self.conv_blocks, self.bn_blocks):
            grouped_features = F.relu(bn(conv(grouped_features)))

        # Local max pooling over neighbors
        new_points = torch.max(grouped_features, 2)[0]  # (B, C, S)
        new_points = new_points.permute(0, 2, 1)  # (B, S, C)

        return new_xyz, new_points


class PointNet2Encoder(nn.Module):
    """Hierarchical PointNet++ Encoder for TCP-frame Point Clouds.
    
    Input:
        x: (B, N, 3) point coordinates in canonical TCP frame
    Output:
        feat: (B, out_dim) latent geometric feature vector (default: 256)
    """

    def __init__(self, in_channel: int = 0, out_dim: int = 256):
        super().__init__()
        # Level 1: 1024 points -> 256 centroids (r = 40 mm, 32 neighbors)
        self.sa1 = PointNetSetAbstraction(
            npoint=256, radius=0.04, nsample=32, in_channel=in_channel, mlp=[32, 64, 128]
        )
        # Level 2: 256 centroids -> 64 centroids (r = 80 mm, 32 neighbors)
        self.sa2 = PointNetSetAbstraction(
            npoint=64, radius=0.08, nsample=32, in_channel=128, mlp=[128, 128, 256]
        )
        # Global set abstraction: 64 centroids -> 1 global feature
        self.sa3 = PointNetSetAbstraction(
            npoint=None, radius=0.18, nsample=64, in_channel=256, mlp=[256, 512, out_dim]
        )

    def forward(self, xyz: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass.
        
        Args:
            xyz: (B, N, 3) points in TCP frame
            features: (B, N, C) optional point features
        Returns:
            global_feat: (B, out_dim)
        """
        l1_xyz, l1_points = self.sa1(xyz, features)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        _, l3_points = self.sa3(l2_xyz, l2_points)
        return l3_points.squeeze(1)  # (B, out_dim)
