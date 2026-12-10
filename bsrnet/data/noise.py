"""Synthetic noise synthesis for building LiDAR denoising.

Implements the four perturbation families from the research plan:

  * Gaussian -- measurement error,   sigma = 0.005d / 0.01d / 0.02d
  * Outlier  -- flying points,       ratio = 5% / 10% / 20%
  * Density  -- occlusion drop,      ratio = 10% / 30% / 50%
  * Mixed    -- Gaussian + Outlier + Density (most realistic)

Every function returns ``(noisy, noise_label, type_label)``:

  * ``noise_label`` -- binary (1 = injected outlier, 0 = surface) for the
    Outlier Detection Branch (Step 1).
  * ``type_label``  -- 3-way (0 = gaussian/surface, 1 = outlier, 2 = density
    padding) for the Noise Type Awareness module (Step 2).

Point counts are kept fixed: outliers *replace* points; density drops then
re-pads by duplication (the duplicated points are labelled ``density``).
"""

from __future__ import annotations

import numpy as np


def _rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _diag(points: np.ndarray) -> float:
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def add_gaussian_noise(
    points: np.ndarray,
    sigma: float = 0.01,
    clip: float | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add isotropic jitter ``eps ~ N(0, sigma^2 I)`` (sigma relative to bbox diag)."""
    points = np.asarray(points)
    rng = _rng(seed)
    noise = rng.normal(0.0, sigma * _diag(points), size=points.shape).astype(points.dtype)
    if clip is not None:
        noise = np.clip(noise, -clip * _diag(points), clip * _diag(points))
    n = len(points)
    return points + noise, np.zeros(n), np.zeros(n, dtype=np.int64)


def add_outlier_noise(
    points: np.ndarray,
    ratio: float = 0.05,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replace ``ratio`` points with uniform random flying points."""
    points = np.asarray(points)
    rng = _rng(seed)
    n = len(points)
    k = int(round(ratio * n))
    if k <= 0:
        return points, np.zeros(n), np.zeros(n, dtype=np.int64)

    idx = rng.choice(n, size=k, replace=False)
    lo, hi = points.min(axis=0), points.max(axis=0)
    margin = 0.05 * (hi - lo)
    noisy = points.copy()
    noisy[idx] = rng.uniform(lo - margin, hi + margin, size=(k, points.shape[1])).astype(points.dtype)

    label = np.zeros(n)
    label[idx] = 1.0
    type_label = np.zeros(n, dtype=np.int64)
    type_label[idx] = 1
    return noisy, label, type_label


def add_density_noise(
    points: np.ndarray,
    ratio: float = 0.2,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomly drop ``ratio`` of points (occlusion) then re-pad by duplication.

    The duplicated (padding) points are labelled ``density`` (type 2).
    """
    points = np.asarray(points)
    rng = _rng(seed)
    n = len(points)
    keep = max(int(round((1.0 - ratio) * n)), 1)
    idx = rng.choice(n, size=keep, replace=False)
    kept = points[idx]

    type_label = np.zeros(n, dtype=np.int64)
    if keep < n:
        rep = rng.choice(keep, size=n - keep, replace=True)
        kept = np.vstack([kept, kept[rep]])
        type_label[keep:] = 2
    return kept, np.zeros(n), type_label


def add_mixed_noise(
    points: np.ndarray,
    sigma: float = 0.01,
    outlier_ratio: float = 0.10,
    drop_ratio: float = 0.20,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian + outlier + density in one pass, tracking noise & type labels."""
    rng = _rng(seed)
    n = len(points)
    pts = np.asarray(points)

    # 1) Gaussian.
    pts = pts + rng.normal(0.0, sigma * _diag(pts), size=pts.shape).astype(pts.dtype)
    label = np.zeros(n)
    type_label = np.zeros(n, dtype=np.int64)

    # 2) Outliers (replacement).
    k = int(round(outlier_ratio * n))
    if k > 0:
        oidx = rng.choice(n, size=k, replace=False)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        margin = 0.05 * (hi - lo)
        pts[oidx] = rng.uniform(lo - margin, hi + margin, size=(k, pts.shape[1])).astype(pts.dtype)
        label[oidx] = 1.0
        type_label[oidx] = 1

    # 3) Density drop + re-pad (padding points -> type 2).
    keep = max(int(round((1.0 - drop_ratio) * n)), 1)
    kidx = rng.choice(n, size=keep, replace=False)
    pts, label, type_label = pts[kidx], label[kidx], type_label[kidx]
    if keep < n:
        rep = rng.choice(keep, size=n - keep, replace=True)
        pts = np.vstack([pts, pts[rep]])
        label = np.concatenate([label, label[rep]])
        type_label = np.concatenate([type_label, type_label[rep]])
        type_label[keep:] = 2

    return pts, label, type_label


# Noise registry: name -> (function, default param grid).  Used by the CLI.
NOISE_TYPES = {
    "gaussian": (add_gaussian_noise, {"sigma": 0.01}),
    "outlier": (add_outlier_noise, {"ratio": 0.10}),
    "density": (add_density_noise, {"ratio": 0.30}),
    "mixed": (add_mixed_noise, {"sigma": 0.01, "outlier_ratio": 0.10, "drop_ratio": 0.20}),
}
