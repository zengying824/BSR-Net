"""Classical point-cloud denoising baselines for comparison.

  * ``raw``       -- identity (no denoising), the lower bound.
  * ``sor``       -- Statistical Outlier Removal (Rusu et al. 2008): removes
                     points whose mean k-neighbour distance is far from the
                     global mean.  Outlier removal only (no repositioning).
  * ``bilateral`` -- the point-cloud bilateral filter (Fleishman et al. 2003):
                     moves each point along its normal, weighted by spatial and
                     normal similarity to its neighbours.  Repositions points.

All operate on numpy (N, 3) arrays and return the denoised cloud.
"""

from __future__ import annotations

import numpy as np

from .utils.geometry import estimate_normals, nearest_neighbor_indices


def raw(points: np.ndarray, **_) -> np.ndarray:
    """Identity baseline."""
    return np.asarray(points)


def sor(points: np.ndarray, k: int = 16, std_ratio: float = 1.0,
        **_) -> np.ndarray:
    """Statistical Outlier Removal.

    A point is kept when ``mean_knn_dist < mu + std_ratio * sigma``.
    """
    points = np.asarray(points, dtype=np.float64)
    idx = nearest_neighbor_indices(points, k)
    knn = points[idx]                             # (N, k, 3)
    mean_d = np.linalg.norm(knn - points[:, None, :], axis=-1).mean(axis=1)
    mu, sigma = mean_d.mean(), mean_d.std()
    keep = mean_d < (mu + std_ratio * sigma)
    return points[keep]


def bilateral(
    points: np.ndarray,
    normals: np.ndarray | None = None,
    k: int = 16,
    sigma_d: float | None = None,
    sigma_n: float = 0.5,
    iterations: int = 2,
    **kwargs,
) -> np.ndarray:
    """Point-cloud bilateral filter.

    ``sigma_d`` defaults to the mean k-neighbour distance.  Each iteration
    shifts every point along its normal by a weighted average of the signed
    distances of its neighbours projected onto the point's normal.
    """
    points = np.asarray(points, dtype=np.float64)
    if normals is None:
        normals = estimate_normals(points, k=k)
    normals = np.asarray(normals, dtype=np.float64)

    idx = nearest_neighbor_indices(points, k)

    for _ in range(int(iterations)):
        neigh = points[idx]                       # (N, k, 3)
        delta = neigh - points[:, None, :]        # (N, k, 3)
        dist2 = (delta ** 2).sum(axis=-1)         # (N, k)

        if sigma_d is None:
            sigma_d = float(np.sqrt(dist2.mean())) + 1e-8

        # Normal-based weight: 1 - |<n_i, n_j>| in [0, 1].
        neigh_normals = normals[idx]
        cos = np.abs((neigh_normals * normals[:, None, :]).sum(axis=-1))
        normal_dist = 1.0 - cos                   # (N, k)

        w = (np.exp(-dist2 / (2 * sigma_d ** 2))
             * np.exp(-(normal_dist ** 2) / (2 * sigma_n ** 2)))   # (N, k)
        w = w / (w.sum(axis=1, keepdims=True) + 1e-8)

        # Signed distance of neighbours along the point's normal.
        signed = (delta * normals[:, None, :]).sum(axis=-1)        # (N, k)
        shift = (w * signed).sum(axis=1)[:, None]                  # (N, 1)

        points = points + shift * normals
        # Re-estimate normals after moving (keeps the filter stable).
        normals = estimate_normals(points, k=k)

    return points


# Registry used by the comparison CLI.
BASELINES = {
    "raw": raw,
    "sor": sor,
    "bilateral": bilateral,
}
