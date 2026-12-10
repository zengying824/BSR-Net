"""S3DIS denoising dataset.

Consumes the raw ``Stanford3dDataset_v1.2_Aligned_Version`` tree::

    Stanford3dDataset_v1.2_Aligned_Version/
        Area_1/
            conferenceRoom_1/
                conferenceRoom_1.txt      <- full room cloud (X Y Z R G B [label])
                Annotations/              <- per-object files (ignored)
            ...

Each sample is a fixed-size patch of ``num_points`` points, degraded by one of
the synthetic noise families and paired with its clean counterpart plus
geometry features computed *on the noisy input* (realistic setting).
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.geometry import estimate_normals, pack_geometric_features
from ..utils.pointcloud import load_txt_point_cloud, random_subsample
from .noise import (
    add_density_noise,
    add_gaussian_noise,
    add_mixed_noise,
    add_outlier_noise,
)

# Standard S3DIS 6-fold split (Area 5 held out), inherited from the semantic
# segmentation literature and used for the denoising benchmark as well.
STANDARD_AREAS = {"train": [1, 2, 3, 4, 6], "val": [5], "test": [5]}

_NOISE_FN = {
    "gaussian": add_gaussian_noise,
    "outlier": add_outlier_noise,
    "density": add_density_noise,
    "mixed": add_mixed_noise,
}


def _discover_rooms(root: Path) -> list[tuple[int, str, Path]]:
    """Return [(area, room_name, txt_path), ...] for every room-level file."""
    rooms: list[tuple[int, str, Path]] = []
    for area_dir in sorted(root.glob("Area_*")):
        area = int(area_dir.name.split("_")[-1])
        for txt in sorted(area_dir.rglob("*.txt")):
            # Room cloud lives at <room>/<room>.txt; skip the Annotations/ files.
            if "Annotations" in txt.parts:
                continue
            rooms.append((area, txt.parent.name, txt))
    return rooms


class S3DISDenoiseDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        areas: list[int] | None = None,
        num_points: int = 16384,
        noise_type: str = "gaussian",
        noise_params: dict | None = None,
        k: int = 16,
        seed: int = 0,
        max_cached_rooms: int = 8,
        patches_per_room: int = 1,
        preload: bool = False,
    ):
        self.root = Path(root)
        self.split = split
        self.num_points = num_points
        self.noise_type = noise_type
        self.noise_params = dict(noise_params or {})
        self.k = k
        self.max_cached_rooms = max_cached_rooms
        self.patches_per_room = max(1, int(patches_per_room))

        if noise_type not in _NOISE_FN:
            raise ValueError(f"unknown noise_type {noise_type!r}; "
                             f"expected one of {list(_NOISE_FN)}")

        all_rooms = _discover_rooms(self.root)
        if not all_rooms:
            raise FileNotFoundError(
                f"No S3DIS room files found under {self.root}. "
                "Is the dataset extracted?"
            )

        areas = areas or STANDARD_AREAS.get(split)
        if areas is None:
            raise ValueError(f"split {split!r} unknown and no explicit areas given")
        self.areas = set(areas)
        self.rooms = [(a, name, p) for (a, name, p) in all_rooms if a in self.areas]
        self._cache: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._preloaded: dict[Path, np.ndarray] = {}
        self._rng = np.random.default_rng(seed)

        if preload:
            print(f"[S3DIS] preloading {len(self.rooms)} rooms "
                  f"(Area {sorted(self.areas)}) into RAM ...")
            for _, _, path in self.rooms:
                self._preloaded[path] = load_txt_point_cloud(str(path))[:, :3].astype(np.float32)
            print("[S3DIS] preload done.")

    # ------------------------------------------------------------------ #
    def _load_room(self, path: Path) -> np.ndarray:
        """Parse a room file (XYZ only), serving from preload or an LRU cache."""
        if path in self._preloaded:
            return self._preloaded[path]
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        xyz = load_txt_point_cloud(str(path))[:, :3].astype(np.float32)
        self._cache[path] = xyz
        self._cache.move_to_end(path)
        while len(self._cache) > self.max_cached_rooms:
            self._cache.popitem(last=False)
        return xyz

    def __len__(self) -> int:
        return len(self.rooms) * self.patches_per_room

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        _, _, room_path = self.rooms[index % len(self.rooms)]
        room = self._load_room(room_path)

        # Clean GT patch, normalised to a unit sphere so the noise scale (sigma
        # relative to the bbox diagonal) is consistent across rooms — this is
        # what lets the network learn scale-invariant recovery.
        clean_np = random_subsample(room, self.num_points).astype(np.float32)
        center = clean_np.mean(axis=0)
        radius = float(np.linalg.norm(clean_np - center, axis=1).max()) + 1e-8
        clean_np = (clean_np - center) / radius
        clean = torch.from_numpy(clean_np)

        # Degrade it with the selected noise family (numpy path for simplicity).
        noise_fn = _NOISE_FN[self.noise_type]
        noisy_np, noise_label, type_label = noise_fn(
            clean_np, seed=int(self._rng.integers(0, 2**31)), **self.noise_params
        )
        noisy_np = random_subsample(noisy_np, self.num_points).astype(np.float32)
        noisy = torch.from_numpy(noisy_np)
        noise_label = torch.from_numpy(
            random_subsample(noise_label, self.num_points).astype(np.float32)
        )
        type_label = torch.from_numpy(
            random_subsample(type_label, self.num_points).astype(np.int64)
        )

        # Geometry features are computed on the *noisy* input — the network must
        # reason with degraded geometric cues (no GT leakage).
        noisy_feats = pack_geometric_features(noisy_np, k=self.k).astype(np.float32)

        # Clean normals are supervision for the normal-consistency loss.
        clean_normals = estimate_normals(clean_np, k=self.k).astype(np.float32)

        return {
            "noisy": noisy,                      # (N, 3)
            "feats": torch.from_numpy(noisy_feats),  # (N, 9)
            "noise_label": noise_label,          # (N,) 1 = outlier, 0 = surface
            "noise_type": type_label,            # (N,) 0=gauss 1=outlier 2=density
            "clean": clean,                      # (N, 3)
            "clean_normals": torch.from_numpy(clean_normals),  # (N, 3)
        }
