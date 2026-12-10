"""Module 3 — Structural Recovery Decoder (SRD).

Rather than only *deleting* noise, the SRD *recovers* structure by jointly
predicting

    p' = p + Delta p        (position correction)
    n' = normalize(n + Delta n)   (normal correction)

so walls, roofs, and edges are pulled back onto their underlying surface.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import build_mlp


class StructuralRecoveryDecoder(nn.Module):
    def __init__(self, dim: int = 256, hidden: int = 128):
        super().__init__()
        self.pos_head = build_mlp([dim, hidden, hidden, 3], bn=False)
        self.normal_head = build_mlp([dim, hidden, hidden, 3], bn=False)
        # A small confidence for the displacement magnitude.
        self.conf_head = build_mlp([dim, hidden, 1], bn=False)

    def forward(self, f: torch.Tensor, in_normal: torch.Tensor) -> dict[str, torch.Tensor]:
        delta_p = self.pos_head(f)              # (B, N, 3)
        delta_n = self.normal_head(f)           # (B, N, 3)
        conf = torch.sigmoid(self.conf_head(f))  # (B, N, 1)

        n_hat = F.normalize(in_normal + delta_n, dim=-1)  # refined normal
        return {
            "delta_p": delta_p,
            "delta_n": delta_n,
            "normal_out": n_hat,
            "confidence": conf.squeeze(-1),
        }
