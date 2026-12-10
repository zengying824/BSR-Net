"""Denoise a real LiDAR (LAS) building scan with every method.

Real scans have no ground truth, so the deliverables are the denoised point
clouds (saved as .npy and .ply for CloudCompare / MeshLab) plus point-count /
density statistics that show how much flying noise each method removed.

Usage:
    python scripts/denoise_real.py --config configs/bsrnet_mixed.yaml \
        --checkpoint runs/bsrnet_mixed/best.pt \
        --las "D:/My/22/数据集/真实数据集/点云建筑（去噪方向）.las" \
        --max-points 500000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bsrnet.baselines import bilateral, raw, sor
from bsrnet.config import Config
from bsrnet.data.las import load_las
from bsrnet.train import build_model, device
from bsrnet.utils.geometry import pack_geometric_features


def denoise_bsrnet(xyz: np.ndarray, model, dev, patch_size: int = 8192,
                   keep_threshold: float = 0.5) -> np.ndarray:
    """Block-wise BSR-Net denoising: recover surface, drop flying points.

    Each patch is centred and scaled to a unit sphere before inference (the
    model was trained on near-origin metre-scale S3DIS coordinates, whereas a
    real LAS is in projected coordinates with a large offset), then un-done.
    """
    outs = []
    for i in tqdm(range(0, len(xyz), patch_size), desc="bsrnet", leave=False):
        patch = xyz[i : i + patch_size]
        if len(patch) < patch_size:
            pad = patch_size - len(patch)
            patch = np.vstack([patch, patch[np.arange(pad) % len(patch)]])
        center = patch.mean(axis=0)
        radius = float(np.linalg.norm(patch - center, axis=1).max()) + 1e-8
        patch_n = (patch - center) / radius

        feats = pack_geometric_features(patch_n, k=16).astype(np.float32)
        with torch.no_grad():
            out = model(
                torch.from_numpy(patch_n)[None].to(dev),
                torch.from_numpy(feats)[None].to(dev),
            )
        clean = out["out"][0].cpu().numpy() * radius + center
        keep = (out["p_noise"][0] < keep_threshold).cpu().numpy()
        outs.append(clean[keep])
    return np.vstack(outs)


def write_ply(path: Path, xyz: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(xyz))
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for p in xyz:
            f.write("%.3f %.3f %.3f\n" % (p[0], p[1], p[2]))


def report(name: str, pts: np.ndarray, n_in: int) -> None:
    removed = n_in - len(pts)
    print(f"  {name:<12} {len(pts):>9,} pts   removed {removed:>8,} "
          f"({100.0 * removed / n_in:.1f}%)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--las", default="D:/My/22/数据集/真实数据集/点云建筑（去噪方向）.las")
    ap.add_argument("--config", default="configs/bsrnet_mixed.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--max-points", type=int, default=500_000)
    ap.add_argument("--out-dir", default="D:/My/22/runs/denoise_real")
    args = ap.parse_args()

    dev = device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[real] loading up to {args.max_points:,} points from {args.las} ...")
    xyz = load_las(args.las, max_points=args.max_points)
    n_in = len(xyz)
    print(f"[real] loaded {n_in:,} points")

    results: dict[str, np.ndarray] = {"raw": raw(xyz)}
    results["sor"] = sor(xyz)
    results["bilateral"] = bilateral(xyz, iterations=2)

    if args.checkpoint:
        cfg = Config.from_yaml(args.config)
        model = build_model(cfg).to(dev).eval()
        model.load_state_dict(torch.load(args.checkpoint, map_location=dev))
        results["bsrnet"] = denoise_bsrnet(xyz, model, dev)

    print("\n[real] point counts (lower = more flying noise removed):")
    for name, pts in results.items():
        report(name, pts, n_in)
        np.save(out_dir / f"{name}.npy", pts.astype(np.float32))
        write_ply(out_dir / f"{name}.ply", pts)

    print(f"\n[real] outputs saved to {out_dir} (.npy + .ply)")


if __name__ == "__main__":
    main()
