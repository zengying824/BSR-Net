"""S3DIS semantic-segmentation data (13 classes).

Parses the per-object ``Annotations/`` files to recover per-point semantic
labels, and serves fixed-size labelled blocks for a segmentation network.
Used by the downstream evaluation (``下一步.txt`` §八): denoise -> segment ->
mIoU.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.pointcloud import load_txt_point_cloud, random_subsample
from .s3dis import STANDARD_AREAS, _discover_rooms

# Standard S3DIS 13 classes (alphabetical).
CLASS_NAMES = [
    "ceiling", "floor", "wall", "beam", "column", "window",
    "door", "table", "chair", "sofa", "bookcase", "board", "clutter",
]
CLASS2IDX = {c: i for i, c in enumerate(CLASS_NAMES)}


def load_room_labels(room_txt: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (xyz, label) for a room, matching Annotations to the room cloud.

    ``stairs`` (not in the 13 classes) is mapped to ``clutter``.
    """
    xyz = load_txt_point_cloud(str(room_txt))[:, :3].astype(np.float32)
    labels = np.full(len(xyz), -1, dtype=np.int64)
    ann_dir = room_txt.parent / "Annotations"
    if not ann_dir.exists():
        return xyz, labels

    from sklearn.neighbors import KDTree
    tree = KDTree(xyz.astype(np.float64))

    for ann in ann_dir.glob("*.txt"):
        cls = re.sub(r"_\d+$", "", ann.stem)
        if cls == "stairs":
            cls = "clutter"
        if cls not in CLASS2IDX:
            continue
        ann_xyz = load_txt_point_cloud(str(ann))[:, :3].astype(np.float32)
        _, idx = tree.query(ann_xyz.astype(np.float64), k=1)
        labels[idx.ravel()] = CLASS2IDX[cls]

    valid = labels >= 0
    return xyz[valid], labels[valid]


class S3DISSegDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        areas: list[int] | None = None,
        num_points: int = 4096,
        seed: int = 0,
        max_cached_rooms: int = 4,
        patches_per_room: int = 1,
        max_rooms: int | None = None,
    ):
        self.root = Path(root)
        self.num_points = num_points
        self.max_cached_rooms = max_cached_rooms
        self.patches_per_room = max(1, int(patches_per_room))
        self._rng = np.random.default_rng(seed)

        areas = areas or STANDARD_AREAS.get(split)
        if areas is None:
            raise ValueError(f"unknown split {split!r}")
        all_rooms = _discover_rooms(self.root)
        self.rooms = [(a, n, p) for (a, n, p) in all_rooms if a in set(areas)]
        if max_rooms is not None:
            self.rooms = self.rooms[: max_rooms]
        self._cache: OrderedDict[Path, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def _load(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        # Disk cache: parse labels once, store next to the room file.
        cache_file = path.parent / f".{path.stem}_labels.npz"
        if cache_file.exists():
            d = np.load(cache_file)
            data = (d["xyz"], d["label"])
        else:
            data = load_room_labels(path)
            np.savez_compressed(cache_file, xyz=data[0], label=data[1])
        self._cache[path] = data
        self._cache.move_to_end(path)
        while len(self._cache) > self.max_cached_rooms:
            self._cache.popitem(last=False)
        return data

    def __len__(self) -> int:
        return len(self.rooms) * self.patches_per_room

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        _, _, path = self.rooms[index % len(self.rooms)]
        xyz, labels = self._load(path)
        idx = self._rng.choice(len(xyz), size=self.num_points, replace=len(xyz) < self.num_points)
        return {
            "xyz": torch.from_numpy(xyz[idx].astype(np.float32)),
            "label": torch.from_numpy(labels[idx].astype(np.int64)),
        }
