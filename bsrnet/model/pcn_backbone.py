"""PointCleanNet-style point-feature encoder (backbone).

A PointNet-family set encoder: a shared MLP lifts each point, a global
max-pool summarises the patch, and the pooled descriptor is concatenated back
to every point so local decisions are informed by the whole neighbourhood.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .common import build_mlp


class PointCleanNetEncoder(nn.Module):
    def __init__(self, in_dim: int = 128, dims: tuple[int, ...] = (128, 256, 256)):
        super().__init__()
        self.lift = build_mlp([in_dim, *dims], bn=False)
        out = dims[-1]
        self.head = build_mlp([out * 2, out], bn=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x (B,N,in_dim).  Returns per-point features (B,N,out_dim)."""
        x = self.lift(x)                     # (B, N, out)
        g = x.max(dim=1, keepdim=True).values  # global patch descriptor
        g = g.expand_as(x)
        return self.head(torch.cat([x, g], dim=-1))
