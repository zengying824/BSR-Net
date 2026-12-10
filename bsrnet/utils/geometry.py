"""Local-geometry utilities used by the Building Geometry-aware Encoder (BGE).

Everything here is pure numpy/sklearn so it can run on CPU for dataset
preprocessing, or be wrapped for torch tensors during training.
"""

from __future__ import annotations

import numpy as np

try:  # sklearn is the fast path; fall back to a brute-force search otherwise
    from sklearn.neighbors import KDTree as _KDTree
    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    _KDTree = None
    _HAS_SKLEARN = False


# --------------------------------------------------------------------------- #
# Neighbour search
# --------------------------------------------------------------------------- #
def nearest_neighbor_indices(points: np.ndarray, k: int = 16) -> np.ndarray:
    """Return the indices of the ``k`` nearest neighbours of every point.

    Parameters
    ----------
    points : (N, 3) float array
    k : number of neighbours (excluding the query point itself).

    Returns
    -------
    idx : (N, k) int array, ``idx[i]`` lists the k neighbours of ``points[i]``.
    """
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    if _HAS_SKLEARN:
        tree = _KDTree(points)
        _, idx = tree.query(points, k=k + 1)  # +1: self is always closest
        return idx[:, 1:]

    # Brute-force fallback (O(n^2)) — fine for small clouds.
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    order = np.argsort(dist, axis=1)
    # A point's own distance is 0, so drop the first column.
    return order[:, 1 : k + 1]


def _local_pca(points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-point PCA of the k-neighbourhood.

    Returns (normals, eigenvalues_descending, eigenvectors_descending).
    Normals are the eigenvectors of the *smallest* eigenvalue, oriented with
    a positive z-component for a consistent convention.
    """
    points = np.asarray(points, dtype=np.float64)
    idx = nearest_neighbor_indices(points, k)
    neighbors = points[idx]                       # (N, k, 3)
    centered = neighbors - points[:, None, :]     # centre at each query point
    cov = np.einsum("nij,nik->njk", centered, centered) / k  # (N, 3, 3)

    # eigh returns ascending eigenvalues (lam0 <= lam1 <= lam2); flip to desc.
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = eigvals[:, ::-1]                    # lam1 >= lam2 >= lam3
    eigvecs = eigvecs[:, :, ::-1]                 # columns sorted accordingly

    normals = eigvecs[:, :, 2]                    # smallest-eigenvalue vector
    flip = (normals[:, 2] < 0).astype(np.float64) * 2.0 - 1.0  # +1/-1
    normals = normals * flip[:, None]
    return normals, eigvals, eigvecs


# --------------------------------------------------------------------------- #
# Normals
# --------------------------------------------------------------------------- #
def estimate_normals(points: np.ndarray, k: int = 16) -> np.ndarray:
    """Estimate oriented surface normals via local PCA (Hoppe et al. 1992)."""
    dtype = np.asarray(points).dtype
    normals, _, _ = _local_pca(points, k)
    return normals.astype(dtype)


# --------------------------------------------------------------------------- #
# Geometric features (BGE input)
# --------------------------------------------------------------------------- #
def geometric_features(
    points: np.ndarray,
    k: int = 16,
    with_normals: bool = True,
) -> dict[str, np.ndarray]:
    """Compute the building-geometry attributes fed to the BGE encoder.

    Returns a dict with per-point arrays:
      normal      (N, 3)  oriented surface normal
      planarity   (N,)    (lam2 - lam3) / lam1           -> walls / roofs / floors
      linearity   (N,)    (lam1 - lam2) / lam1           -> edges, poles
      curvature   (N,)    lam3 / (lam1 + lam2 + lam3)    -> corners, door/window edges
      verticality (N,)    1 - |n_z|                      -> ground vs wall
      consistency (N,)    mean |<n_i, n_j>| over neighbours (normal agreement)
    """
    dtype = np.asarray(points).dtype
    points = np.asarray(points, dtype=np.float64)
    normals, eigvals, _ = _local_pca(points, k)

    lam1, lam2, lam3 = eigvals[:, 0], eigvals[:, 1], eigvals[:, 2]
    lam_sum = lam1 + lam2 + lam3
    eps = 1e-10

    planarity = (lam2 - lam3) / (lam1 + eps)
    linearity = (lam1 - lam2) / (lam1 + eps)
    curvature = lam3 / (lam_sum + eps)
    verticality = 1.0 - np.abs(normals[:, 2])

    # Normal consistency: agreement between a point's normal and its neighbours'.
    idx = nearest_neighbor_indices(points, k)
    neighbor_normals = normals[idx]                                  # (N, k, 3)
    consistency = np.mean(np.abs(np.einsum("nij,nj->ni", neighbor_normals, normals)),
                          axis=1)

    # Local density / isolation: mean k-nearest-neighbour distance, normalised
    # by the cloud mean.  >1 marks isolated flying points (the signal SOR uses).
    neighbor_pts = points[idx]                                       # (N, k, 3)
    knn_dist = np.linalg.norm(neighbor_pts - points[:, None, :], axis=-1).mean(axis=1)
    density = knn_dist / (knn_dist.mean() + 1e-8)

    # Local centroid offset: vector from each point to its neighbours' centroid.
    # For measurement noise the in-plane terms average out, so this points along
    # the surface normal toward the underlying surface -- the signal bilateral
    # filtering exploits for position recovery.  The *median* is used so flying
    # outliers mixed into a neighbourhood do not pull the centroid off-surface.
    centroid = np.median(neighbor_pts, axis=1)                       # (N, 3)
    centroid_offset = centroid - points                              # (N, 3)

    feats = {
        "planarity": planarity.astype(dtype),
        "linearity": linearity.astype(dtype),
        "curvature": curvature.astype(dtype),
        "verticality": verticality.astype(dtype),
        "consistency": consistency.astype(dtype),
        "density": density.astype(dtype),
        "centroid_offset": centroid_offset.astype(dtype),
    }
    if with_normals:
        feats["normal"] = normals.astype(dtype)
    return feats


def pack_geometric_features(
    points: np.ndarray, k: int = 16
) -> np.ndarray:
    """Stack [normal(3), planarity, linearity, curvature, verticality,
    consistency, density, centroid_offset(3)] into a single (N, 12) array — the
    BGE feature vector ``F_b``.  ``density`` is the isolation signal;
    ``centroid_offset`` is the local-surface recovery signal.
    """
    feats = geometric_features(points, k=k, with_normals=True)
    return np.column_stack(
        [
            feats["normal"],
            feats["planarity"],
            feats["linearity"],
            feats["curvature"],
            feats["verticality"],
            feats["consistency"],
            feats["density"],
            feats["centroid_offset"],
        ]
    )
