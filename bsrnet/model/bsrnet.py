"""BSR-Net — Building-aware Structural Restoration Network.

Pipeline (see ``../../思路.txt``)::

    noisy xyz + geometry features
            |
    BGE  : Building Geometry-aware Encoder   (Module 1)
            |
    PCN  : PointCleanNet-style local encoder (backbone)
            |
    TF   : global-relation Transformer       (backbone)
            |
    NSDA : Noise-Surface Dual Attention      (Module 2)
            |
    SRD  : Structural Recovery Decoder       (Module 3)
            |
    clean xyz / refined normals / keep-score

Ablation flags: ``use_bge`` (geometry encoder), ``use_nsda`` (noise/surface dual
attention = outlier detection branch), ``use_na`` (noise type awareness).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .bge import BuildingGeometryEncoder
from .common import build_mlp
from .nsda import NoiseSurfaceDualAttention
from .pcn_backbone import PointCleanNetEncoder
from .srd import StructuralRecoveryDecoder
from .transformer import TransformerEncoder


class BSRNet(nn.Module):
    def __init__(
        self,
        in_geom: int = 12,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        num_anchors: int = 1024,
        dropout: float = 0.0,
        use_bge: bool = True,
        use_nsda: bool = True,
        use_na: bool = True,
        use_srd: bool = True,
    ):
        super().__init__()
        self.use_bge = use_bge
        self.use_nsda = use_nsda
        self.use_na = use_na
        self.use_srd = use_srd

        if use_bge:
            self.bge = BuildingGeometryEncoder(in_geom=in_geom, out_dim=embed_dim)
            enc_in = embed_dim
        else:
            # w/o BGE: no geometric features at all — the encoder sees xyz only.
            self.bge = None
            enc_in = 3

        self.encoder = PointCleanNetEncoder(in_dim=enc_in, dims=(embed_dim, hidden_dim, hidden_dim))
        self.transformer = TransformerEncoder(
            dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            num_anchors=num_anchors,
            dropout=dropout,
        )
        self.nsda = NoiseSurfaceDualAttention(dim=hidden_dim, hidden=embed_dim) if use_nsda else None
        self.srd = StructuralRecoveryDecoder(dim=hidden_dim, hidden=embed_dim) if use_srd else None
        # Noise Type Awareness (Step 2): 3-way softmax over {gaussian, outlier, density}.
        self.noise_type_head = build_mlp([hidden_dim, embed_dim, 3], bn=False) if use_na else None

    def forward(self, xyz: torch.Tensor, geom: torch.Tensor) -> dict[str, torch.Tensor]:
        B, N, _ = xyz.shape

        g = self.bge(xyz, geom) if self.use_bge else xyz
        f = self.encoder(g)                          # (B, N, hidden)
        f = self.transformer(f, xyz)                 # (B, N, hidden)

        noise_type_logit = self.noise_type_head(f) if self.use_na else torch.zeros(B, N, 3, device=xyz.device)

        if self.use_nsda:
            nsda_out = self.nsda(f)
        else:
            zero = torch.zeros(B, N, device=xyz.device)
            one = torch.ones(B, N, device=xyz.device)
            nsda_out = {
                "p_noise": zero, "p_surface": one,
                "logit_noise": zero, "logit_surface": zero, "keep": one,
            }

        # The SRD refines the estimated input normal (first 3 geom channels);
        # w/o BGE there is no geometric prior, so it predicts the normal directly.
        in_normal = geom[:, :, :3] if self.use_bge else torch.zeros_like(xyz)
        if self.use_srd:
            srd_out = self.srd(f, in_normal)
        else:
            # w/o SRD: no position / normal recovery — output keeps the noisy
            # position and the (unrefined) input normal estimate.
            srd_out = {
                "delta_p": torch.zeros_like(xyz),
                "normal_out": in_normal,
                "confidence": torch.ones(B, N, device=xyz.device),
            }

        return {
            "out": xyz + srd_out["delta_p"],         # p' = p + Delta p
            "delta_p": srd_out["delta_p"],
            "normal_out": srd_out["normal_out"],     # n' = normalize(n + Delta n)
            "confidence": srd_out["confidence"],
            "p_noise": nsda_out["p_noise"],
            "p_surface": nsda_out["p_surface"],
            "logit_noise": nsda_out["logit_noise"],
            "logit_surface": nsda_out["logit_surface"],
            "keep": nsda_out["keep"],
            "noise_type_logit": noise_type_logit,    # (B, N, 3)
            "features": f,
        }

    @torch.no_grad()
    def denoise(
        self,
        xyz: torch.Tensor,
        geom: torch.Tensor,
        keep_threshold: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference helper: return (clean xyz, keep mask) for the kept points.

        Points whose Outlier Detection Branch noise score exceeds
        ``keep_threshold`` are dropped (flying points).
        """
        out = self.forward(xyz, geom)
        keep = out["p_noise"] < keep_threshold        # (B, N) bool
        clean = out["out"]
        return clean, keep
