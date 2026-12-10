"""Global-relation Transformer encoder.

Full N x N self-attention is intractable at patch sizes of ~16k points, so we
follow the scalable token design: farthest-point-sample a small set of anchor
tokens, run self-attention over the anchors (global relation), then cross-attend
every point onto the anchors to inject global context.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import TransformerBlock, farthest_point_sample


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        num_anchors: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_anchors = num_anchors
        self.anchor_proj = nn.Linear(dim + 3, dim)  # + xyz position
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.cross_q = nn.Linear(dim, dim)
        self.cross_kv = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, f: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        B, N, C = f.shape
        M = min(self.num_anchors, N)

        # 1. Anchor selection + global self-attention.
        idx = farthest_point_sample(xyz, M)                       # (B, M)
        anchor_xyz = torch.gather(
            xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3)
        )
        anchor_f = torch.gather(
            f, 1, idx.unsqueeze(-1).expand(-1, -1, C)
        )
        anchor = self.anchor_proj(torch.cat([anchor_f, anchor_xyz], dim=-1))
        for blk in self.blocks:
            anchor = blk(anchor)                                   # (B, M, C)

        # 2. Cross-attention: every point attends to the anchor tokens.
        q = self.cross_q(f)                                        # (B, N, C)
        kv = self.cross_kv(anchor)                                 # (B, M, C)
        scores = torch.matmul(q, kv.transpose(-2, -1)) / (C ** 0.5)
        attn = F.softmax(scores, dim=-1)                           # (B, N, M)
        ctx = torch.matmul(attn, kv)                               # (B, N, C)
        return self.proj(f + ctx)
