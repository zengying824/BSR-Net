"""Evaluation metrics for point-cloud denoising.

Implements the synthetic-benchmark metrics from the research plan: Chamfer
Distance, Hausdorff Distance, F-score, and Normal Consistency.  All distance
computations are chunked so they stay within GPU memory for ~10k-point clouds.
"""

from __future__ import annotations

import torch


def _min_dist_to(p1: torch.Tensor, p2: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """min_{j} ||p1[i] - p2[j]|| for every row i, computed in memory-safe chunks.

    Args: p1 (N,3), p2 (M,3).  Returns (N,) distances.

    NOTE: differentiable (used by the training loss).  Callers that only want
    metric values should wrap in ``torch.no_grad()``.
    """
    p1 = p1.contiguous()
    mins = torch.full((p1.shape[0],), float("inf"), device=p1.device, dtype=p1.dtype)
    for s in range(0, p1.shape[0], chunk):
        block = p1[s : s + chunk]                       # (c, 3)
        d = torch.cdist(block, p2)                      # (c, M)
        mins[s : s + chunk] = d.min(dim=1).values
    return mins


def chamfer_distance(p1: torch.Tensor, p2: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Bidirectional Chamfer distance (scalar mean over both directions)."""
    d12 = _min_dist_to(p1, p2, chunk).mean()
    d21 = _min_dist_to(p2, p1, chunk).mean()
    return d12 + d21


def hausdorff_distance(p1: torch.Tensor, p2: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Two-sided Hausdorff distance."""
    d12 = _min_dist_to(p1, p2, chunk).max()
    d21 = _min_dist_to(p2, p1, chunk).max()
    return torch.max(d12, d21)


def f_score(
    p1: torch.Tensor,
    p2: torch.Tensor,
    threshold: float = 0.01,
    chunk: int = 2048,
) -> dict[str, torch.Tensor]:
    """F-score at a distance threshold (precision / recall / f1)."""
    d12 = _min_dist_to(p1, p2, chunk)
    d21 = _min_dist_to(p2, p1, chunk)
    precision = (d12 < threshold).float().mean()
    recall = (d21 < threshold).float().mean()
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return {"precision": precision, "recall": recall, "fscore": f1}


@torch.no_grad()
def nearest_neighbor_indices(
    p1: torch.Tensor, p2: torch.Tensor, chunk: int = 2048
) -> torch.Tensor:
    """argmin_j ||p1[i] - p2[j]|| -> (N,) int64 indices into p2."""
    idx = torch.empty(p1.shape[0], dtype=torch.long, device=p1.device)
    for s in range(0, p1.shape[0], chunk):
        block = p1[s : s + chunk]
        d = torch.cdist(block, p2)
        idx[s : s + chunk] = d.argmin(dim=1)
    return idx


def normal_consistency(
    normals: torch.Tensor,
    ref_normals: torch.Tensor,
    ref_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean |<n_i, n_{nn(i)}>| alignment against a reference set.

    ``normals`` (N,3) are the predicted normals; ``ref_normals`` (M,3) are the
    reference (e.g. GT) normals.  If ``ref_idx`` is given it is the nearest
    reference index per point (from :func:`nearest_neighbor_indices`).
    """
    normals = torch.nn.functional.normalize(normals, dim=-1)
    if ref_idx is None:
        assert normals.shape[0] == ref_normals.shape[0]
        matched = torch.nn.functional.normalize(ref_normals, dim=-1)
    else:
        matched = torch.nn.functional.normalize(ref_normals[ref_idx], dim=-1)
    dot = (normals * matched).sum(dim=-1).abs()
    return dot.mean()


def evaluate(pred: torch.Tensor, gt: torch.Tensor, f_thresholds=(0.01, 0.02)) -> dict:
    """Run the full synthetic-benchmark metric suite.  Both args are (N,3)."""
    with torch.no_grad():
        return {
            "chamfer": chamfer_distance(pred, gt).item(),
            "hausdorff": hausdorff_distance(pred, gt).item(),
            **{f"fscore@{t}": f_score(pred, gt, threshold=t)["fscore"].item()
               for t in f_thresholds},
        }
