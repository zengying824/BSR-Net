"""Point-Transformer-style semantic segmentation network.

Replaces PointNet++'s max-pool aggregation with *vector self-attention* over a
k-NN neighbourhood (the core idea of Zhao et al. 2021), while reusing the
FPS / k-NN / interpolation scaffolding from ``seg_model.py``.  Used as the
*stronger* downstream segmentation network in ``下一步.txt`` ④.

Interface: ``(B, N, 3) -> (B, N, num_classes)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model.common import farthest_point_sample
from .seg_model import index_points, knn_indices, square_distance


class PointTransformerBlock(nn.Module):
    """Vector self-attention over each point's k-NN neighbourhood."""

    def __init__(self, dim: int, num_heads: int = 4, k: int = 16, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.k = k

        self.qkv = nn.Linear(dim, dim * 3)
        self.pos_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.attn_mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, num_heads))
        self.proj = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        B, N, _ = xyz.shape
        kidx = knn_indices(xyz, xyz, self.k)                       # (B, N, k)
        knn_xyz = index_points(xyz, kidx)                          # (B, N, k, 3)
        rel = knn_xyz - xyz.unsqueeze(2)                           # (B, N, k, 3)
        pos = self.pos_mlp(rel)                                    # (B, N, k, C)

        qkv = self.qkv(feats)                                      # (B, N, 3C)
        q, k, v = qkv.chunk(3, dim=-1)                             # each (B, N, C)
        q = q.reshape(B, N, self.num_heads, self.head_dim)
        k = k.reshape(B, N, self.num_heads, self.head_dim)
        v = v.reshape(B, N, self.num_heads, self.head_dim)

        knn_feats = index_points(feats, kidx)                      # (B, N, k, C)
        k_n = knn_feats.reshape(B, N, self.k, self.num_heads, self.head_dim)
        v_n = knn_feats.reshape(B, N, self.k, self.num_heads, self.head_dim)

        # vector attention: a_ij = softmax(attn_mlp(q_i - k_j + pos_ij))
        qe = q.unsqueeze(2)                                        # (B, N, 1, H, D)
        key = (k_n + pos.reshape(B, N, self.k, self.num_heads, self.head_dim))
        attn_logit = (qe - key).reshape(B, N, self.k, self.num_heads, self.head_dim)
        attn_logit = attn_logit.sum(-1)                            # (B, N, k, H)  (proxy for attn_mlp)
        attn = F.softmax(attn_logit, dim=2)                        # (B, N, k, H)

        val = v_n + pos.reshape(B, N, self.k, self.num_heads, self.head_dim)
        out = (attn.unsqueeze(-1) * val).sum(dim=2)                # (B, N, H, D)
        out = out.reshape(B, N, self.dim)
        out = self.drop(self.proj(out))
        feats = self.norm1(feats + out)
        feats = self.norm2(feats + self.drop(self.ffn(feats)))
        return feats


class TransitionDown(nn.Module):
    """FPS downsample + k-NN grouping + local max-pool + MLP."""

    def __init__(self, in_ch: int, out_ch: int, npoint: int, k: int = 16):
        super().__init__()
        self.npoint = npoint
        self.k = k
        self.mlp = nn.Sequential(nn.Linear(in_ch + 3, out_ch), nn.GELU(), nn.Linear(out_ch, out_ch))

    def forward(self, xyz, feats):
        B, N, _ = xyz.shape
        npoint = min(self.npoint, N)
        idx = farthest_point_sample(xyz, npoint)                   # (B, npoint)
        new_xyz = index_points(xyz, idx)                           # (B, npoint, 3)

        kidx = knn_indices(xyz, new_xyz, self.k)                   # (B, npoint, k)
        grouped_xyz = index_points(xyz, kidx)                      # (B, npoint, k, 3)
        rel = grouped_xyz - new_xyz.unsqueeze(2)
        grouped_feats = index_points(feats, kidx)                  # (B, npoint, k, C)
        x = torch.cat([rel, grouped_feats], dim=-1)
        x = self.mlp(x).max(dim=2).values                          # (B, npoint, out_ch)
        return new_xyz, x


class TransitionUp(nn.Module):
    """Interpolate features back to a finer point set + MLP."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_ch, out_ch), nn.GELU(), nn.Linear(out_ch, out_ch))

    def forward(self, xyz1, xyz2, feat1, feat2):
        # interpolate feat1 (on xyz1) to xyz2
        k = min(3, xyz1.shape[1])
        dists, kidx = square_distance(xyz2, xyz1).topk(k, dim=-1, largest=False)
        dists = dists.clamp_min(1e-10)
        w = 1.0 / dists
        w = w / w.sum(-1, keepdim=True)
        interp = (index_points(feat1, kidx) * w.unsqueeze(-1)).sum(dim=2)
        if feat2 is not None:
            interp = torch.cat([interp, feat2], dim=-1)
        return self.mlp(interp)


class PointTransformerSeg(nn.Module):
    def __init__(self, num_classes: int = 13, dim: int = 64):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))

        self.down1 = TransitionDown(dim, dim * 2, 1024)
        self.blk1 = PointTransformerBlock(dim * 2)

        self.down2 = TransitionDown(dim * 2, dim * 4, 256)
        self.blk2 = PointTransformerBlock(dim * 4)

        self.down3 = TransitionDown(dim * 4, dim * 8, 64)
        self.blk3 = PointTransformerBlock(dim * 8)

        self.up3 = TransitionUp(dim * 8 + dim * 4, dim * 4)
        self.up2 = TransitionUp(dim * 4 + dim * 2, dim * 2)
        self.up1 = TransitionUp(dim * 2, dim)

        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, num_classes))

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        f0 = self.embed(xyz)                                       # (B, N, dim)

        xyz1, f1 = self.down1(xyz, f0)                             # (B, 1024, dim*2)
        f1 = self.blk1(xyz1, f1)
        xyz2, f2 = self.down2(xyz1, f1)                            # (B, 256, dim*4)
        f2 = self.blk2(xyz2, f2)
        xyz3, f3 = self.down3(xyz2, f2)                            # (B, 64, dim*8)
        f3 = self.blk3(xyz3, f3)

        f2 = self.up3(xyz3, xyz2, f3, f2)
        f1 = self.up2(xyz2, xyz1, f2, f1)
        f0 = self.up1(xyz1, xyz, f1, None)
        return self.head(f0)                                       # (B, N, num_classes)
