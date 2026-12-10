"""Real-building denoising dataset (fine-tuning).

Takes a *cleaned* real point cloud (your manually-refined GT), samples patches,
adds synthetic noise back, and returns (noisy -> clean) pairs in the same format
as the S3DIS dataset.  Fine-tuning on this adapts BSR-Net to your data's point
density and building geometry (the synthetic->real domain gap).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.geometry import estimate_normals, pack_geometric_features
from ..utils.pointcloud import load_txt_point_cloud, random_subsample
from .noise import add_density_noise, add_gaussian_noise, add_mixed_noise, add_outlier_noise

_NOISE_FN = {
    "gaussian": add_gaussian_noise,
    "outlier": add_outlier_noise,
    "density": add_density_noise,
    "mixed": add_mixed_noise,
}


def load_clean_cloud(path: str) -> np.ndarray:
    """Load a clean cloud from .npy (N,3) or a .las/.txt file."""
    p = str(path)
    if p.endswith(".npy"):
        return np.load(p).astype(np.float32)
    if p.endswith((".las", ".laz")):
        from .las import load_las
        return load_las(p, fields=("x", "y", "z"))
    return load_txt_point_cloud(p)[:, :3].astype(np.float32)


class RealDenoiseDataset(Dataset):
    def __init__(
        self,
        clean_cloud: np.ndarray,
        num_points: int = 8192,
        noise_type: str = "mixed",
        noise_params: dict | None = None,
        k: int = 16,
        num_patches: int = 1000,
        seed: int = 0,
    ):
        self.clean = np.asarray(clean_cloud, dtype=np.float32)
        self.num_points = num_points
        self.noise_type = noise_type
        self.noise_params = dict(noise_params or {})
        self.k = k
        self.num_patches = num_patches
        self._rng = np.random.default_rng(seed)

        if noise_type not in _NOISE_FN:
            raise ValueError(f"unknown noise_type {noise_type!r}")

    def __len__(self) -> int:
        return self.num_patches

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # Sample a clean patch, normalise to a unit sphere.
        clean = random_subsample(self.clean, self.num_points).astype(np.float32)
        center = clean.mean(axis=0)
        radius = float(np.linalg.norm(clean - center, axis=1).max()) + 1e-8
        clean_n = (clean - center) / radius

        # Degrade with the chosen noise family.
        noise_fn = _NOISE_FN[self.noise_type]
        noisy_n, noise_label, type_label = noise_fn(
            clean_n, seed=int(self._rng.integers(0, 2**31)), **self.noise_params
        )
        noisy_n = random_subsample(noisy_n, self.num_points).astype(np.float32)
        noise_label = random_subsample(noise_label, self.num_points).astype(np.float32)
        type_label = random_subsample(type_label, self.num_points).astype(np.int64)

        feats = pack_geometric_features(noisy_n, k=self.k).astype(np.float32)
        clean_normals = estimate_normals(clean_n, k=self.k).astype(np.float32)

        return {
            "noisy": torch.from_numpy(noisy_n),
            "feats": torch.from_numpy(feats),
            "noise_label": torch.from_numpy(noise_label),
            "noise_type": torch.from_numpy(type_label),
            "clean": torch.from_numpy(clean_n),
            "clean_normals": torch.from_numpy(clean_normals),
        }
