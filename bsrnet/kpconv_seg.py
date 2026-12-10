"""KPConv-style semantic segmentation network.

KPConv (Thomas et al. 2019) replaces fixed 2D kernels with *learnable kernel
points* in 3D.  This is the second, architecturally different segmentation
network for ``下一步.txt`` ④ Step 2 (to show the downstream result is not
specific to the Transformer).

Interface: ``(B, N, 3) -> (B, N, num_classes)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model.common import farthest_point_sample
from .seg_model import index_points, knn_indices, square_distance


class KPConv(nn.Module):
    """Kernel-point convolution over each point's k-NN neighbourhood."""

    def __init__(self, in_ch: int, out_ch: int, K: int = 15, k: int = 16, sigma: float = 0.1):
        super().__init__()
        self.K = K
        self.k = k
        self.sigma = sigma
        self.kernel_points = nn.Parameter(torch.randn(K, 3) * 0.02)  # learnable kernel points
        self.weights = nn.Parameter(torch.empty(K, in_ch, out_ch))
        nn.init.xavier_uniform_(self.weights)
        self.bias = nn.Parameter(torch.zeros(out_ch))

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        B, N, C = feats.shape
        kidx = knn_indices(xyz, xyz, self.k)                 # (B, N, k)
        knn_xyz = index_points(xyz, kidx)                    # (B, N, k, 3)
        rel = knn_xyz - xyz.unsqueeze(2)                     # (B, N, k, 3)
        knn_feats = index_points(feats, kidx)                # (B, N, k, C)

        # correlation h (B*N, k, K) = max(0, 1 - ||rel - kernel|| / sigma)
        rel_flat = rel.reshape(B * N, self.k, 3)
        dist = torch.cdist(rel_flat, self.kernel_points)     # (B*N, k, K)
        h = torch.clamp(1.0 - dist / self.sigma, min=0.0)

        feat_flat = knn_feats.reshape(B * N, self.k, C)
        feat_proj = torch.einsum("kcd,bjc->bjkd", self.weights, feat_flat)  # (B*N, k, K, out_ch)
        out = torch.einsum("bjk,bjkd->bd", h, feat_proj) + self.bias          # (B*N, out_ch)
        return out.reshape(B, N, -1)


class KPConvBlock(nn.Module):
    """KPConv + residual, with a small MLP on top."""

    def __init__(self, dim: int, K: int = 15, k: int = 16, sigma: float = 0.1):
        super().__init__()
        self.conv = KPConv(dim, dim, K=K, k=k, sigma=sigma)
        self.norm = nn.LayerNorm(dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, xyz, feats):
        return self.act(self.norm(feats + self.conv(xyz, feats)))


class TransitionDown(nn.Module):
    """FPS downsample + local KPConv aggregation."""

    def __init__(self, in_ch: int, out_ch: int, npoint: int, k: int = 16, K: int = 15):
        super().__init__()
        self.npoint = npoint
        self.k = k
        self.kpconv = KPConv(in_ch, out_ch, K=K, k=k)
        self.act = nn.ReLU(inplace=True)

    def forward(self, xyz, feats):
        B, N, _ = xyz.shape
        npoint = min(self.npoint, N)
        idx = farthest_point_sample(xyz, npoint)
        new_xyz = index_points(xyz, idx)
        kidx = knn_indices(xyz, new_xyz, self.k)
        grouped_feats = index_points(feats, kidx)            # (B, npoint, k, C)
        pooled = grouped_feats.max(dim=2).values             # (B, npoint, C)
        out = self.kpconv(new_xyz, pooled)
        return new_xyz, self.act(out)


class TransitionUp(nn.Module):
    """Interpolate features back + MLP."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_ch, out_ch), nn.ReLU(inplace=True), nn.Linear(out_ch, out_ch))

    def forward(self, xyz1, xyz2, feat1, feat2):
        k = min(3, xyz1.shape[1])
        dists, kidx = square_distance(xyz2, xyz1).topk(k, dim=-1, largest=False)
        dists = dists.clamp_min(1e-10)
        w = 1.0 / dists
        w = w / w.sum(-1, keepdim=True)
        interp = (index_points(feat1, kidx) * w.unsqueeze(-1)).sum(dim=2)
        if feat2 is not None:
            interp = torch.cat([interp, feat2], dim=-1)
        return self.mlp(interp)


class KPConvSeg(nn.Module):
    def __init__(self, num_classes: int = 13, dim: int = 64):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(3, dim), nn.ReLU(inplace=True))

        self.down1 = TransitionDown(dim, dim * 2, 1024)
        self.blk1 = KPConvBlock(dim * 2)
        self.down2 = TransitionDown(dim * 2, dim * 4, 256)
        self.blk2 = KPConvBlock(dim * 4)
        self.down3 = TransitionDown(dim * 4, dim * 8, 64)
        self.blk3 = KPConvBlock(dim * 8)

        self.up3 = TransitionUp(dim * 8 + dim * 4, dim * 4)
        self.up2 = TransitionUp(dim * 4 + dim * 2, dim * 2)
        self.up1 = TransitionUp(dim * 2, dim)

        self.head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, num_classes))

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        f0 = self.embed(xyz)

        xyz1, f1 = self.down1(xyz, f0)
        f1 = self.blk1(xyz1, f1)
        xyz2, f2 = self.down2(xyz1, f1)
        f2 = self.blk2(xyz2, f2)
        xyz3, f3 = self.down3(xyz2, f2)
        f3 = self.blk3(xyz3, f3)

        f2 = self.up3(xyz3, xyz2, f3, f2)
        f1 = self.up2(xyz2, xyz1, f2, f1)
        f0 = self.up1(xyz1, xyz, f1, None)
        return self.head(f0)
