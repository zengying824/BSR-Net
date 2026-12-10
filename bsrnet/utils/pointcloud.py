"""Point-cloud I/O and sampling helpers."""

from __future__ import annotations

import numpy as np


def load_txt_point_cloud(path: str) -> np.ndarray:
    """Load an S3DIS ``.txt`` room file into an (N, C) array (XYZ + extras).

    S3DIS aligned rooms are plain-text with 6 or 7 columns:
    ``X Y Z R G B [label]``.  We return the raw array and let callers slice the
    first three columns as coordinates.

    A few upstream room files contain stray control bytes; ``np.loadtxt`` is
    used on the fast path and we fall back to a tolerant parser that drops the
    malformed rows instead of crashing.
    """
    try:
        data = np.loadtxt(path)
    except (ValueError, UnicodeDecodeError):
        data = np.genfromtxt(path, invalid_raise=False)
        data = data[~np.isnan(data).any(axis=1)]
    if data.ndim == 1:  # a single point
        data = data[None, :]
    return data


def normalize_point_cloud(points: np.ndarray, center: bool = True) -> np.ndarray:
    """Centre a cloud and scale it so its bounding sphere has radius 1."""
    points = np.asarray(points, dtype=np.float64)
    if center:
        points = points - points.mean(axis=0, keepdims=True)
    radius = np.linalg.norm(points, axis=1).max()
    if radius > 1e-12:
        points = points / radius
    return points


def random_subsample(points: np.ndarray, n: int) -> np.ndarray:
    """Uniformly subsample (or, if ``n`` exceeds N, pad by repetition) to n points.

    Preserves the input's dimensionality (works for (N, D) clouds and (N,)
    scalar arrays such as noise labels).
    """
    points = np.asarray(points)
    n_total = len(points)
    if n >= n_total:
        # Pad by repeating (used to guarantee a fixed patch size at train time).
        repeats = int(np.ceil(n / n_total))
        tiled = np.tile(points, repeats) if points.ndim == 1 else np.tile(points, (repeats, 1))
        return tiled[:n]
    idx = np.random.permutation(n_total)[:n]
    return points[idx]


def farthest_point_sampling(points: np.ndarray, n: int) -> np.ndarray:
    """Greedy farthest-point sampling (FPS) returning ``n`` point indices."""
    points = np.asarray(points, dtype=np.float64)
    n_total = len(points)
    n = min(n, n_total)
    chosen = np.zeros(n, dtype=np.int64)
    dist = np.full(n_total, np.inf)
    farthest = 0
    for i in range(n):
        chosen[i] = farthest
        d = np.linalg.norm(points - points[farthest], axis=1)
        dist = np.minimum(dist, d)
        farthest = int(np.argmax(dist))
    return chosen
