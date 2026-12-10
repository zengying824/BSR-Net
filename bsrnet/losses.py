"""BSR-Net training losses.

Total objective (from the research plan):

    L = L_cd + lam_n * L_n + lam_s * L_s + lam_b * L_b (+ lam_c * L_cls)

  * L_cd  -- Chamfer distance (position recovery)
  * L_n   -- normal loss (surface orientation vs. nearest GT)
  * L_s   -- surface loss (point-to-plane residual, planarity-weighted)
  * L_b   -- boundary loss (curvature-weighted displacement, edge preservation)
  * L_cls -- noise/surface classification for the NSDA module
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import chamfer_distance, nearest_neighbor_indices


class BSRNLoss(nn.Module):
    def __init__(
        self,
        lam_n: float = 0.1,
        lam_s: float = 0.1,
        lam_b: float = 0.05,
        lam_cls: float = 0.1,
        lam_o: float = 1.0,
        lam_type: float = 0.5,
        chunk: int = 2048,
        loss_points: int = 0,
    ):
        super().__init__()
        self.lam_n = lam_n
        self.lam_s = lam_s
        self.lam_b = lam_b
        self.lam_cls = lam_cls
        self.lam_o = lam_o
        self.lam_type = lam_type
        self.chunk = chunk
        self.loss_points = int(loss_points)   # 0 = use every point

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        clean: torch.Tensor,
        clean_normals: torch.Tensor,
        geom: torch.Tensor,
        noise_label: torch.Tensor | None = None,
        noise_type: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the total loss and its components.

        Args
        ----
        pred          : output dict from ``BSRNet.forward``.
        clean         : (B, N, 3) GT positions.
        clean_normals : (B, N, 3) GT normals.
        geom          : (B, N, 8) input geometry features (channel 3 = planarity,
                        5 = curvature, 0:3 = estimated normal).
        noise_label   : (B, N) 1 = injected outlier, 0 = surface (optional).

        Returns
        -------
        (total_loss, component_dict) where component_dict holds detached scalars.
        """
        out = pred["out"]                       # (B, N, 3)
        normal_out = pred["normal_out"]         # (B, N, 3)
        delta_p = pred["delta_p"]               # (B, N, 3)

        # Optional subsampling for the (O(N^2)) distance terms.
        if self.loss_points and out.shape[1] > self.loss_points:
            idx = torch.randperm(out.shape[1], device=out.device)[: self.loss_points]
            out = out[:, idx]
            normal_out = normal_out[:, idx]
            delta_p = delta_p[:, idx]
            clean = clean[:, idx]
            clean_normals = clean_normals[:, idx]
            geom = geom[:, idx]
            logit_surface = pred["logit_surface"][:, idx]
            logit_noise = pred["logit_noise"][:, idx]
            noise_type_logit = pred["noise_type_logit"][:, idx]
            if noise_label is not None:
                noise_label = noise_label[:, idx]
            if noise_type is not None:
                noise_type = noise_type[:, idx]
        else:
            logit_surface = pred["logit_surface"]
            logit_noise = pred["logit_noise"]
            noise_type_logit = pred["noise_type_logit"]

        B, N, _ = out.shape

        # Surface mask: recovery losses apply to surface points only, so the
        # injected outliers are handled purely by the detection branch (noise
        # adaptive -- the network learns which points to delete vs. recover).
        if noise_label is not None:
            surf = (noise_label < 0.5).float()              # (B, N)
        else:
            surf = torch.ones(B, N, device=out.device)
        surf_sum = surf.sum() + 1e-8

        # ---- L_cd: Chamfer distance on surface points only ------------ #
        l_cd = 0.0
        for b in range(B):
            m = surf[b] > 0.5
            if m.sum() >= 2:
                l_cd = l_cd + chamfer_distance(out[b][m], clean[b][m], self.chunk)
        l_cd = l_cd / B

        # ---- per-point GT matching (out -> nearest clean) -------------- #
        ref_idx = torch.stack(
            [nearest_neighbor_indices(out[b], clean[b], self.chunk) for b in range(B)]
        )                                                  # (B, N) long
        ref_normals = torch.gather(
            clean_normals, 1, ref_idx.unsqueeze(-1).expand(-1, -1, 3)
        )                                                  # (B, N, 3)
        ref_points = torch.gather(
            clean, 1, ref_idx.unsqueeze(-1).expand(-1, -1, 3)
        )

        # ---- L_n: normal alignment (surface orientation, masked) ------- #
        n_out = F.normalize(normal_out, dim=-1)
        n_ref = F.normalize(ref_normals, dim=-1)
        cos = (n_out * n_ref).sum(dim=-1).abs()             # (B, N)
        l_n = ((1.0 - cos) * surf).sum() / surf_sum

        # ---- L_s: point-to-plane residual, planarity-weighted (masked) - #
        plane_dist = ((out - ref_points) * n_ref).sum(dim=-1).abs()
        planarity = geom[:, :, 3]                           # (B, N)
        w_s = planarity / (planarity.mean() + 1e-8)
        l_s = (w_s * plane_dist * surf).sum() / surf_sum

        # ---- L_b: curvature-weighted displacement (masked) ------------- #
        curvature = geom[:, :, 5]                           # (B, N)
        w_b = curvature / (curvature.mean() + 1e-8)
        l_b = (w_b * delta_p.norm(dim=-1) * surf).sum() / surf_sum

        # ---- L_o: outlier detection (Outlier Detection Branch) ---------- #
        # Direct BCE supervision of the noise score against the injected
        # outlier labels -- the key signal for "which points to delete".
        l_o = torch.zeros((), device=out.device)
        if noise_label is not None:
            l_o = F.binary_cross_entropy_with_logits(logit_noise, noise_label)

        # ---- L_cls: surface classification for NSDA (auxiliary) --------- #
        l_cls = torch.zeros((), device=out.device)
        if noise_label is not None:
            target = 1.0 - noise_label                      # keep = surface
            l_cls = F.binary_cross_entropy_with_logits(logit_surface, target)

        # ---- L_type: noise type awareness (3-way: gauss/outlier/density) - #
        l_type = torch.zeros((), device=out.device)
        if noise_type is not None:
            l_type = F.cross_entropy(
                noise_type_logit.reshape(-1, 3), noise_type.reshape(-1)
            )

        total = (
            l_cd
            + self.lam_n * l_n
            + self.lam_s * l_s
            + self.lam_b * l_b
            + self.lam_o * l_o
            + self.lam_cls * l_cls
            + self.lam_type * l_type
        )

        comps = {
            "total": total.detach(),
            "chamfer": l_cd.detach(),
            "normal": l_n.detach(),
            "surface": l_s.detach(),
            "boundary": l_b.detach(),
            "outlier": l_o.detach(),
            "classify": l_cls.detach(),
            "type": l_type.detach(),
        }
        return total, comps
