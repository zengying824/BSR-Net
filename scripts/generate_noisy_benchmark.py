"""Generate a fixed synthetic denoising benchmark from S3DIS.

Samples clean patches from the held-out test area (Area 5) and produces, for
every noise family at the parameter levels from the research plan, a
clean -> noisy pair stored as a self-contained .npz.

Output layout (default ``数据集/公开数据集/synthetic_benchmark``):

    gaussian_sigma0.005.npz   gaussian_sigma0.01.npz   gaussian_sigma0.02.npz
    outlier_ratio0.05.npz     outlier_ratio0.10.npz    outlier_ratio0.20.npz
    density_ratio0.10.npz     density_ratio0.30.npz    density_ratio0.50.npz
    mixed_default.npz
    manifest.json

Each .npz contains ``clean`` (P, N, 3), ``noisy`` (P, N, 3) and ``label``
(P, N) where label = 1 marks an injected outlier point.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make the project root importable when this script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bsrnet.data.noise import (
    add_density_noise,
    add_gaussian_noise,
    add_mixed_noise,
    add_outlier_noise,
)
from bsrnet.data.s3dis import _discover_rooms
from bsrnet.utils.pointcloud import load_txt_point_cloud, random_subsample

# noise family -> list of (suffix, param-dict) configs (from 思路.txt §六)
NOISE_CONFIGS = {
    "gaussian": [
        ("sigma0.005", {"sigma": 0.005}),
        ("sigma0.01", {"sigma": 0.01}),
        ("sigma0.02", {"sigma": 0.02}),
    ],
    "outlier": [
        ("ratio0.05", {"ratio": 0.05}),
        ("ratio0.10", {"ratio": 0.10}),
        ("ratio0.20", {"ratio": 0.20}),
    ],
    "density": [
        ("ratio0.10", {"ratio": 0.10}),
        ("ratio0.30", {"ratio": 0.30}),
        ("ratio0.50", {"ratio": 0.50}),
    ],
    "mixed": [
        ("default", {"sigma": 0.01, "outlier_ratio": 0.10, "drop_ratio": 0.20}),
    ],
}

NOISE_FN = {
    "gaussian": add_gaussian_noise,
    "outlier": add_outlier_noise,
    "density": add_density_noise,
    "mixed": add_mixed_noise,
}


def sample_clean_patches(root: Path, areas: set[int], num_patches: int,
                         patch_size: int, seed: int) -> tuple[np.ndarray, list[str]]:
    rooms = [(a, n, p) for (a, n, p) in _discover_rooms(root) if a in areas]
    rng = np.random.default_rng(seed)
    if num_patches > 0:
        rooms = rng.choice(rooms, size=min(num_patches, len(rooms)), replace=False)

    clean, names = [], []
    for area, name, path in rooms:
        xyz = load_txt_point_cloud(str(path))[:, :3].astype(np.float32)
        patch = random_subsample(xyz, patch_size).astype(np.float32)
        clean.append(patch)
        names.append(f"Area_{area}/{name}")
    return np.stack(clean), names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/My/22/数据集/公开数据集/Stanford3dDataset_v1.2_Aligned_Version")
    ap.add_argument("--out", default="D:/My/22/数据集/公开数据集/synthetic_benchmark")
    ap.add_argument("--areas", type=int, nargs="+", default=[5])
    ap.add_argument("--num-patches", type=int, default=0, help="0 = use every room in the area")
    ap.add_argument("--patch-size", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    clean, names = sample_clean_patches(
        root, set(args.areas), args.num_patches, args.patch_size, args.seed
    )
    P, N, _ = clean.shape
    print(f"[benchmark] {P} clean patches x {N} points from Area(s) {args.areas}")

    manifest = {
        "areas": args.areas,
        "num_patches": P,
        "patch_size": N,
        "rooms": names,
        "seed": args.seed,
        "files": [],
    }

    for family, configs in NOISE_CONFIGS.items():
        fn = NOISE_FN[family]
        for suffix, params in configs:
            noisy_all, label_all = [], []
            for i in range(P):
                seed_i = args.seed * 1000 + i
                noisy, label, _ = fn(clean[i], seed=seed_i, **params)
                noisy_all.append(random_subsample(noisy, N).astype(np.float32))
                label_all.append(random_subsample(label, N).astype(np.float32))

            fname = f"{family}_{suffix}.npz"
            np.savez_compressed(
                out / fname,
                clean=clean,
                noisy=np.stack(noisy_all),
                label=np.stack(label_all),
            )
            manifest["files"].append({"file": fname, "family": family, "params": params})
            print(f"  saved {fname}  (params={params})")

    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n[done] benchmark written to {out}")


if __name__ == "__main__":
    main()
