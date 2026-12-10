"""Module 2 — Noise-Surface Dual Attention (NSDA).

Instead of a single "is this point noise?" classifier, NSDA learns two
competing probability maps in parallel:

  * noise   branch  -> P_n  (outlier / flying-point evidence)
  * surface branch  -> P_s  (belongs-to-structure evidence)

Each branch attends over feature channels so the network can focus on
different cues for deletion vs. preservation, and an adaptive fusion gate
combines them.  This is the mechanism that prevents real architectural detail
(walls, window edges) from being mistaken for noise.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .common import ChannelAttention, build_mlp


class NoiseSurfaceDualAttention(nn.Module):
    def __init__(self, dim: int = 256, hidden: int = 128):
        super().__init__()
        self.noise_attn = ChannelAttention(dim)
        self.surface_attn = ChannelAttention(dim)

        self.noise_head = build_mlp([dim, hidden, 1], bn=False)
        self.surface_head = build_mlp([dim, hidden, 1], bn=False)

        # Adaptive fusion gate: learns how to weight noise vs surface evidence.
        self.gate = nn.Sequential(
            nn.Linear(2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 2),
            nn.Softmax(dim=-1),
        )

    def forward(self, f: torch.Tensor) -> dict[str, torch.Tensor]:
        f_n = self.noise_attn(f)
        f_s = self.surface_attn(f)

        logit_n = self.noise_head(f_n)      # (B, N, 1)
        logit_s = self.surface_head(f_s)    # (B, N, 1)

        p_n = torch.sigmoid(logit_n).squeeze(-1)  # (B, N) noise probability
        p_s = torch.sigmoid(logit_s).squeeze(-1)  # (B, N) surface probability

        # Adaptive fusion: keep-probability is a learned mix of the two.
        w = self.gate(torch.stack([p_n, p_s], dim=-1))        # (B, N, 2)
        keep = w[..., 0] * (1.0 - p_n) + w[..., 1] * p_s      # (B, N)

        return {
            "logit_noise": logit_n.squeeze(-1),
            "logit_surface": logit_s.squeeze(-1),
            "p_noise": p_n,
            "p_surface": p_s,
            "keep": keep,
        }
