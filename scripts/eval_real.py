"""Real building LiDAR evaluation (下一步.txt ③).

Denoises the real LAS with Raw / SOR / Bilateral / PCN / BSR-Net, saves the
results for visual comparison, and reports three *no-ground-truth* quality
metrics:

  * plane fitting residual  -- mean distance of each point to the plane fitted
    on its k-neighbourhood (lower = cleaner surface).
  * normal consistency      -- mean |<n_i, n_j>| with neighbours (higher = more
    coherent normals).
  * isolated-point ratio    -- fraction of points whose normalised kNN distance
    exceeds a threshold (lower = fewer flying outliers).

Usage:
    python scripts/eval_real.py --max-points 500000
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
from bsrnet.utils.geometry import (
    geometric_features,
    nearest_neighbor_indices,
    pack_geometric_features,
)


def plane_residual(points: np.ndarray, k: int = 16) -> float:
    """Mean distance of each point to the plane fitted on its k neighbours."""
    idx = nearest_neighbor_indices(points, k)
    neighbors = points[idx]
    centroid = neighbors.mean(axis=1)
    centered = neighbors - centroid[:, None, :]
    cov = np.einsum("nij,nik->njk", centered, centered) / k
    _, eigvecs = np.linalg.eigh(cov)          # ascending eigenvalues
    normal = eigvecs[:, :, 0]                 # smallest-eigenvalue direction
    dist = np.abs(((points - centroid) * normal).sum(axis=1))
    return float(dist.mean())


def normal_consistency(points: np.ndarray, k: int = 16) -> float:
    return float(geometric_features(points, k, with_normals=False)["consistency"].mean())


def isolated_ratio(points: np.ndarray, k: int = 16, threshold: float = 3.0) -> float:
    d = geometric_features(points, k, with_normals=False)["density"]
    return float((d > threshold).mean())


def denoise_bsrnet(xyz, model, dev, patch_size=8192, keep_threshold=0.5):
    outs = []
    for i in range(0, len(xyz), patch_size):
        patch = xyz[i : i + patch_size]
        center = patch.mean(axis=0)
        radius = float(np.linalg.norm(patch - center, axis=1).max()) + 1e-8
        patch_n = (patch - center) / radius
        feats = pack_geometric_features(patch_n, k=16).astype(np.float32)
        with torch.no_grad():
            out = model(torch.from_numpy(patch_n)[None].to(dev),
                        torch.from_numpy(feats)[None].to(dev))
        clean = out["out"][0].cpu().numpy() * radius + center
        keep = (out["p_noise"][0] < keep_threshold).cpu().numpy()
        outs.append(clean[keep])
    return np.vstack(outs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--las", default="D:/My/22/数据集/真实数据集/点云建筑（去噪方向）.las")
    ap.add_argument("--max-points", type=int, default=500_000)
    ap.add_argument("--bsrnet-config", default="configs/bsrnet_mixed.yaml")
    ap.add_argument("--bsrnet-checkpoint", default="runs/bsrnet_mixed_seed0/best.pt")
    ap.add_argument("--pcn-checkpoint", default="runs/pcn_mixed/best.pt")
    ap.add_argument("--out-dir", default="D:/My/22/runs/eval_real")
    args = ap.parse_args()

    dev = device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[real] loading up to {args.max_points:,} points ...")
    xyz = load_las(args.las, max_points=args.max_points)

    # Load models.
    cfg = Config.from_yaml(args.bsrnet_config)
    bsr = build_model(cfg).to(dev).eval()
    bsr.load_state_dict(torch.load(args.bsrnet_checkpoint, map_location=dev))
    from bsrnet.model.pcn_baseline import PointCleanNetBaseline
    pcn = PointCleanNetBaseline(in_geom=cfg.model.in_geom).to(dev).eval()
    pcn.load_state_dict(torch.load(args.pcn_checkpoint, map_location=dev))

    methods = {}
    methods["Raw"] = raw(xyz)
    methods["SOR"] = sor(xyz)
    methods["Bilateral"] = bilateral(xyz, iterations=2)
    methods["PCN"] = denoise_bsrnet(xyz, pcn, dev)
    methods["BSR-Net"] = denoise_bsrnet(xyz, bsr, dev)

    print(f"\n{'method':<12}{'pts':>10}{'plane_res':>12}{'normal_con':>12}{'iso_ratio':>12}")
    for name, pts in methods.items():
        pr = plane_residual(pts)
        nc = normal_consistency(pts)
        iso = isolated_ratio(pts)
        print(f"{name:<12}{len(pts):>10,}{pr:>12.5f}{nc:>12.5f}{iso:>12.4f}")
        np.save(out_dir / f"{name}.npy", pts.astype(np.float32))

    print(f"\n[real] saved denoised clouds to {out_dir} (.npy)")


if __name__ == "__main__":
    main()
