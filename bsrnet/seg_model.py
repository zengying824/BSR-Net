"""Lightweight PointNet++-style semantic segmentation network.

Used as the *fixed* segmentation network in the downstream evaluation
(``下一步.txt`` §八).  The architecture is intentionally simple (set-abstraction
encoder + feature-propagation decoder); Point Transformer / KPConv can be
dropped in later since the evaluation harness only depends on the model's
``(xyz) -> (N, num_classes)`` interface.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .model.common import build_mlp, farthest_point_sample


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    B, N, _ = src.shape
    _, M, _ = dst.shape
    return (src ** 2).sum(-1).unsqueeze(-1) + (dst ** 2).sum(-1).unsqueeze(1) \
        - 2 * src @ dst.transpose(-2, -1)


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather points by index: points (B,N,C), idx (B,S) -> (B,S,C)."""
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(idx.shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_idx = torch.arange(B, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    return points[batch_idx, idx, :]


def knn_indices(xyz: torch.Tensor, centers: torch.Tensor, nsample: int) -> torch.Tensor:
    """K-nearest-neighbour indices of ``centers`` in ``xyz`` -> (B, S, nsample)."""
    dist = square_distance(centers, xyz)
    return dist.topk(min(nsample, xyz.shape[1]), dim=-1, largest=False).indices


class SetAbstraction(nn.Module):
    def __init__(self, npoint: int | None, nsample: int, in_ch: int, mlp: list[int], group_all: bool = False):
        super().__init__()
        self.npoint = npoint
        self.nsample = nsample
        self.group_all = group_all
        self.mlp = build_mlp([in_ch, *mlp], bn=False)

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor | None):
        B, N, _ = xyz.shape
        if self.group_all:
            # One group over the whole cloud -> global feature.
            centers = xyz[:, :1, :]
            grouped = xyz.unsqueeze(1)                       # (B, 1, N, 3)
            rel = grouped - centers.unsqueeze(2)
            x = rel if feats is None else torch.cat([rel, feats.unsqueeze(1)], dim=-1)
            x = self.mlp(x).max(dim=2).values               # (B, 1, D)
            return centers, x

        if self.npoint is None or N <= self.npoint:
            centers = xyz
        else:
            idx = farthest_point_sample(xyz, self.npoint)
            centers = index_points(xyz, idx)

        kidx = knn_indices(xyz, centers, self.nsample)       # (B, S, k)
        grouped = index_points(xyz, kidx)                    # (B, S, k, 3)
        rel = grouped - centers.unsqueeze(2)
        if feats is not None:
            grouped_feats = index_points(feats, kidx)        # (B, S, k, C)
            x = torch.cat([rel, grouped_feats], dim=-1)
        else:
            x = rel
        x = self.mlp(x).max(dim=2).values                    # (B, S, D)
        return centers, x


class FeaturePropagation(nn.Module):
    def __init__(self, in_ch: int, mlp: list[int]):
        super().__init__()
        self.mlp = build_mlp([in_ch, *mlp], bn=False)

    def forward(self, xyz1, xyz2, points1, points2):
        # Interpolate points2 (on xyz2) to the xyz1 locations, then concat points1.
        B, N1, _ = xyz1.shape
        N2 = xyz2.shape[1]
        k = min(3, N2)
        dists, kidx = square_distance(xyz1, xyz2).topk(k, dim=-1, largest=False)
        dists = dists.clamp_min(1e-10)
        weights = 1.0 / dists
        weights = weights / weights.sum(-1, keepdim=True)
        interp = (index_points(points2, kidx) * weights.unsqueeze(-1)).sum(dim=2)  # (B, N1, C2)
        if points1 is not None:
            interp = torch.cat([interp, points1], dim=-1)
        return self.mlp(interp)


class PointNet2Seg(nn.Module):
    def __init__(self, num_classes: int = 13, feat_dim: int = 0):
        super().__init__()
        self.sa1 = SetAbstraction(512, 32, 3 + feat_dim, [64, 64, 128])
        self.sa2 = SetAbstraction(128, 32, 128 + 3, [128, 128, 256])
        self.sa3 = SetAbstraction(None, None, 256 + 3, [256, 512, 1024], group_all=True)
        self.fp3 = FeaturePropagation(1024 + 256, [256, 256])
        self.fp2 = FeaturePropagation(256 + 128, [256, 128])
        self.fp1 = FeaturePropagation(128, [128, 128, 128])
        self.head = nn.Linear(128, num_classes)

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        l0_xyz = xyz
        l1_xyz, l1_pts = self.sa1(l0_xyz, None)
        l2_xyz, l2_pts = self.sa2(l1_xyz, l1_pts)
        l3_xyz, l3_pts = self.sa3(l2_xyz, l2_pts)
        l2_pts = self.fp3(l2_xyz, l3_xyz, l2_pts, l3_pts)
        l1_pts = self.fp2(l1_xyz, l2_xyz, l1_pts, l2_pts)
        l0_pts = self.fp1(l0_xyz, l1_xyz, None, l1_pts)
        return self.head(l0_pts)                             # (B, N, num_classes)
