"""Module 1 — Building Geometry-aware Encoder (BGE).

Fuses raw XYZ with hand-crafted building-geometry attributes (normal,
planarity, linearity, curvature, verticality, normal-consistency) into a
learned per-point embedding.  This is what lets the network reason about
architectural structure (walls, roofs, floors, edges) instead of bare
point-to-point relations.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .common import build_mlp

# Order of the 12 precomputed geometric channels produced by
# ``bsrnet.utils.geometry.pack_geometric_features``.
GEOM_CHANNELS = ["normal_x", "normal_y", "normal_z", "planarity", "linearity",
                 "curvature", "verticality", "consistency", "density",
                 "centroid_x", "centroid_y", "centroid_z"]


class BuildingGeometryEncoder(nn.Module):
    def __init__(self, in_geom: int = 12, out_dim: int = 128, hidden: int = 128):
        super().__init__()
        self.in_geom = in_geom
        # XYZ (3) + geometry (in_geom) -> learned embedding.
        self.fuse = build_mlp([3 + in_geom, hidden, out_dim], bn=False)

    def forward(self, xyz: torch.Tensor, geom: torch.Tensor) -> torch.Tensor:
        """Args: xyz (B,N,3), geom (B,N,in_geom).  Returns embedding (B,N,out_dim)."""
        if geom.shape[-1] != self.in_geom:
            raise ValueError(
                f"BGE expects geom of width {self.in_geom}, got {geom.shape[-1]}"
            )
        x = torch.cat([xyz, geom], dim=-1)
        return self.fuse(x)
