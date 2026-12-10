"""Compare BSR-Net against classical denoising baselines on the fixed benchmark.

Example:
    python -m bsrnet.compare \
        --config configs/bsrnet.yaml --checkpoint runs/bsrnet/best.pt \
        --benchmark "D:/My/22/数据集/公开数据集/synthetic_benchmark" \
        --noise-file gaussian_sigma0.01.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .baselines import BASELINES
from .config import Config
from .metrics import (
    chamfer_distance,
    f_score,
    hausdorff_distance,
    nearest_neighbor_indices,
    normal_consistency,
)
from .train import build_model, device
from .utils.geometry import estimate_normals, pack_geometric_features


def denoise(method: str, noisy: np.ndarray, model, dev, keep_threshold: float = 0.5):
    """Return (denoised_xyz (N,3), normals (N,3)) for one method."""
    if method in ("bsrnet", "pcn"):
        # Normalise to a unit sphere (matching the training distribution).
        center = noisy.mean(axis=0)
        radius = float(np.linalg.norm(noisy - center, axis=1).max()) + 1e-8
        noisy_n = (noisy - center) / radius
        feats = pack_geometric_features(noisy_n, k=16).astype(np.float32)
        xyz = torch.from_numpy(noisy_n)[None].to(dev)
        g = torch.from_numpy(feats)[None].to(dev)
        with torch.no_grad():
            out = model(xyz, g)
        clean = out["out"][0].cpu().numpy() * radius + center
        if method == "bsrnet":
            # BSR-Net also detects outliers (p_noise); PCN keeps all points.
            keep = (out["p_noise"][0] < keep_threshold).cpu().numpy()
        else:
            keep = np.ones(len(clean), dtype=bool)
        # Normal consistency is measured on the denoised surface (standard).
        normals = estimate_normals(clean, k=16)
        if keep.sum() < 3:
            keep = np.ones(len(keep), dtype=bool)
        return clean[keep], normals[keep]

    fn = BASELINES[method]
    denoised = fn(noisy)
    normals = estimate_normals(denoised, k=16)
    return denoised, normals


def evaluate_one(pred: np.ndarray, pred_n: np.ndarray, gt: np.ndarray, gt_n: np.ndarray,
                 dev) -> dict:
    p = torch.from_numpy(pred.astype(np.float32)).to(dev)
    g = torch.from_numpy(gt.astype(np.float32)).to(dev)
    cd = chamfer_distance(p, g).item()
    hd = hausdorff_distance(p, g).item()
    f1 = f_score(p, g, threshold=0.01)["fscore"].item()
    f2 = f_score(p, g, threshold=0.02)["fscore"].item()

    ref_idx = nearest_neighbor_indices(p, g)
    gn = torch.from_numpy(gt_n.astype(np.float32)).to(dev)
    pn = torch.from_numpy(pred_n.astype(np.float32)).to(dev)
    nc = normal_consistency(pn, gn, ref_idx).item()
    return {"CD": cd, "HD": hd, "F@1cm": f1, "F@2cm": f2, "NC": nc}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bsrnet.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--pcn-checkpoint", default=None)
    ap.add_argument("--benchmark", default="D:/My/22/数据集/公开数据集/synthetic_benchmark")
    ap.add_argument("--noise-file", default="gaussian_sigma0.01.npz")
    ap.add_argument("--methods", nargs="+", default=["raw", "sor", "bilateral", "bsrnet"])
    ap.add_argument("--max-patches", type=int, default=0, help="0 = all patches")
    args = ap.parse_args()

    dev = device()
    cfg = Config.from_yaml(args.config)

    models = {}
    if "bsrnet" in args.methods:
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required when comparing BSR-Net")
        models["bsrnet"] = build_model(cfg).to(dev).eval()
        models["bsrnet"].load_state_dict(torch.load(args.checkpoint, map_location=dev))
    if "pcn" in args.methods:
        if not args.pcn_checkpoint:
            raise SystemExit("--pcn-checkpoint is required when comparing PCN baseline")
        from .model.pcn_baseline import PointCleanNetBaseline
        models["pcn"] = PointCleanNetBaseline(in_geom=cfg.model.in_geom).to(dev).eval()
        models["pcn"].load_state_dict(torch.load(args.pcn_checkpoint, map_location=dev))

    data = np.load(Path(args.benchmark) / args.noise_file)
    clean, noisy = data["clean"], data["noisy"]
    P = len(clean)
    if args.max_patches:
        P = min(P, args.max_patches)

    print(f"[compare] {args.noise_file}: {P} patches, methods={args.methods}")

    # GT normals once per patch.
    gt_normals = [estimate_normals(clean[i], k=16) for i in range(P)]

    agg = {m: {k: 0.0 for k in ("CD", "HD", "F@1cm", "F@2cm", "NC")} for m in args.methods}
    for i in tqdm(range(P), desc="patches"):
        for m in args.methods:
            pred, pred_n = denoise(m, noisy[i], models.get(m), dev)
            r = evaluate_one(pred, pred_n, clean[i], gt_normals[i], dev)
            for k in r:
                agg[m][k] += r[k]

    # --- report --------------------------------------------------------- #
    header = f"{'method':<12}" + "".join(f"{k:>10}" for k in ("CD", "HD", "F@1cm", "F@2cm", "NC"))
    print("\n" + header)
    print("-" * len(header))
    for m in args.methods:
        row = f"{m:<12}" + "".join(f"{agg[m][k] / P:>10.5f}" for k in ("CD", "HD", "F@1cm", "F@2cm", "NC"))
        print(row)
    print("\n(lower CD/HD is better; higher F-score/NC is better)")


if __name__ == "__main__":
    main()
