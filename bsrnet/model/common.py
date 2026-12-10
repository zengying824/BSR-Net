"""Shared building blocks: MLPs, attention, and farthest-point sampling."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mlp(dims: list[int], act=nn.LeakyReLU, bn: bool = True, dropout: float = 0.0):
    """A plain MLP: Linear -> (BN) -> Act -> (Dropout) per layer."""
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if bn:
            layers.append(nn.BatchNorm1d(dims[i + 1]))
        layers.append(act(0.2, inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation channel attention (used by the NSDA branches)."""

    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        hidden = max(dim // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, C)
        scale = self.fc(x.mean(dim=1, keepdim=True))  # (B, 1, C)
        return x * scale


class MultiHeadSelfAttention(nn.Module):
    """Standard pre-LN multi-head self-attention over the point (N) axis."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)                    # (B, N, H, D)
        q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        return self.norm(x + out)


class TransformerBlock(nn.Module):
    """Self-attention + feed-forward residual block."""

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0,
                 dropout: float = 0.0):
        super().__init__()
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(x)
        return self.norm2(x + self.ffn(x))


def farthest_point_sample(xyz: torch.Tensor, n: int) -> torch.Tensor:
    """Greedy farthest-point sampling returning (B, n) indices.

    ``xyz`` is (B, N, 3).  Runs on the input device; O(B * N * n).
    """
    B, N, _ = xyz.shape
    device = xyz.device
    n = min(n, N)
    idx = torch.zeros(B, n, dtype=torch.long, device=device)
    dist = torch.full((B, N), 1e10, device=device)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    for i in range(n):
        idx[:, i] = farthest
        centroid = xyz[torch.arange(B, device=device), farthest].unsqueeze(1)
        d = ((xyz - centroid) ** 2).sum(dim=-1)
        dist = torch.minimum(dist, d)
        farthest = dist.argmax(dim=-1)
    return idx
