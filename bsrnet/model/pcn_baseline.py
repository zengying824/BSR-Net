"""PointCleanNet-style backbone denoiser (deep-learning baseline).

This is BSR-Net's PointCleanNet backbone *without* the three innovations
(Transformer global attention, Building-Geometry encoder, Noise-Surface dual
attention): a plain PointNet set-encoder on [xyz + geometric features] followed
by a displacement head.  Trained with the same data and losses as BSR-Net, so
the comparison isolates the value of the added modules.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import build_mlp


class PointCleanNetBaseline(nn.Module):
    def __init__(self, in_geom: int = 12, dims: tuple[int, ...] = (128, 256, 256)):
        super().__init__()
        self.lift = build_mlp([3 + in_geom, *dims], bn=False)
        out = dims[-1]
        self.head = build_mlp([out * 2, out, 3], bn=False)

    def forward(self, xyz: torch.Tensor, geom: torch.Tensor) -> dict[str, torch.Tensor]:
        B, N, _ = xyz.shape
        x = torch.cat([xyz, geom], dim=-1)                    # (B, N, 3+in_geom)
        x = self.lift(x)                                      # (B, N, out)
        g = x.max(dim=1, keepdim=True).values.expand_as(x)    # global patch feature
        delta_p = self.head(torch.cat([x, g], dim=-1))        # (B, N, 3)
        zeros = torch.zeros(B, N, device=xyz.device)
        return {
            "out": xyz + delta_p,
            "delta_p": delta_p,
            "normal_out": F.normalize(geom[:, :, :3], dim=-1),  # no normal refinement
            "confidence": torch.ones(B, N, device=xyz.device),
            "p_noise": zeros,                                  # no outlier detection
            "p_surface": torch.ones(B, N, device=xyz.device),
            "logit_noise": zeros,
            "logit_surface": zeros,
            "noise_type_logit": torch.zeros(B, N, 3, device=xyz.device),
            "keep": torch.ones(B, N, device=xyz.device),
        }
