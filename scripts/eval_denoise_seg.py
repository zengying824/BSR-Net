"""Downstream evaluation (下一步.txt §八): denoise -> segment -> mIoU.

Adds Gaussian noise to labelled S3DIS test blocks, denoises them with each
method, runs the *fixed* segmentation network, and reports mean IoU.  Clean
(no noise) is the upper bound; Raw (no denoising) is the lower bound.

Usage:
    python scripts/eval_denoise_seg.py \
        --seg-checkpoint runs/seg/best.pt \
        --bsrnet-config configs/bsrnet_mixed.yaml \
        --bsrnet-checkpoint runs/bsrnet_mixed/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bsrnet.baselines import bilateral
from bsrnet.config import Config
from bsrnet.data.noise import add_gaussian_noise, add_mixed_noise, add_outlier_noise
from bsrnet.data.s3dis_seg import CLASS_NAMES, S3DISSegDataset
from bsrnet.seg_model import PointNet2Seg
from bsrnet.train import build_model, device
from bsrnet.utils.geometry import pack_geometric_features, nearest_neighbor_indices

NUM_CLASSES = len(CLASS_NAMES)


def mIoU(pred: np.ndarray, label: np.ndarray, num_classes: int) -> float:
    ious = []
    for c in range(num_classes):
        tp = ((pred == c) & (label == c)).sum()
        fp = ((pred == c) & (label != c)).sum()
        fn = ((pred != c) & (label == c)).sum()
        ious.append(tp / (tp + fp + fn + 1e-8))
    return float(np.mean(ious))


def sor_with_idx(points: np.ndarray, k: int = 16, std_ratio: float = 1.0):
    """SOR returning (denoised, kept indices)."""
    idx = nearest_neighbor_indices(points, k)
    knn = points[idx]
    mean_d = np.linalg.norm(knn - points[:, None, :], axis=-1).mean(axis=1)
    mu, sigma = mean_d.mean(), mean_d.std()
    keep = mean_d < (mu + std_ratio * sigma)
    return points[keep], np.where(keep)[0]


def denoise_bsrnet(xyz: np.ndarray, model, dev, patch_size: int = 8192,
                   keep_threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Block-wise BSR-Net: return (denoised xyz, kept original indices)."""
    outs, keeps = [], []
    for i in range(0, len(xyz), patch_size):
        patch = xyz[i : i + patch_size]
        n = len(patch)
        orig_idx = np.arange(i, i + n)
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
        keeps.append(orig_idx[keep])
    return np.vstack(outs), np.concatenate(keeps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/My/22/数据集/公开数据集/Stanford3dDataset_v1.2_Aligned_Version")
    ap.add_argument("--seg-checkpoint", default="D:/My/22/runs/seg/best.pt")
    ap.add_argument("--bsrnet-config", default="configs/bsrnet_mixed.yaml")
    ap.add_argument("--bsrnet-checkpoint", default=None)
    ap.add_argument("--pcn-checkpoint", default=None)
    ap.add_argument("--num-points", type=int, default=8192)
    ap.add_argument("--num-blocks", type=int, default=30)
    ap.add_argument("--sigma", type=float, default=0.02)
    ap.add_argument("--noise-type", default="gaussian", choices=["gaussian", "mixed", "outlier"])
    ap.add_argument("--seg-model", default="pointnet2", choices=["pointnet2", "pointtransformer", "kpconv"])
    ap.add_argument("--seed", type=int, default=0, help="seed for val-block sampling and noise synthesis (3-seed runs)")
    args = ap.parse_args()

    dev = device()
    if args.seg_model == "pointtransformer":
        from bsrnet.pt_seg import PointTransformerSeg
        seg = PointTransformerSeg(num_classes=NUM_CLASSES).to(dev).eval()
    elif args.seg_model == "kpconv":
        from bsrnet.kpconv_seg import KPConvSeg
        seg = KPConvSeg(num_classes=NUM_CLASSES).to(dev).eval()
    else:
        seg = PointNet2Seg(num_classes=NUM_CLASSES).to(dev).eval()
    seg.load_state_dict(torch.load(args.seg_checkpoint, map_location=dev))

    cfg = Config.from_yaml(args.bsrnet_config)
    bsr = None
    if args.bsrnet_checkpoint:
        bsr = build_model(cfg).to(dev).eval()
        bsr.load_state_dict(torch.load(args.bsrnet_checkpoint, map_location=dev))
    pcn = None
    if args.pcn_checkpoint:
        from bsrnet.model.pcn_baseline import PointCleanNetBaseline
        pcn = PointCleanNetBaseline(in_geom=cfg.model.in_geom).to(dev).eval()
        pcn.load_state_dict(torch.load(args.pcn_checkpoint, map_location=dev))

    ds = S3DISSegDataset(args.root, split="val", num_points=args.num_points, seed=args.seed)
    methods = ["raw", "sor", "bilateral"]
    if pcn is not None:
        methods.append("pcn")
    if bsr is not None:
        methods.append("bsrnet")
    agg = {m: 0.0 for m in methods}
    agg["clean"] = 0.0

    n = 0
    for s in tqdm(ds, total=min(len(ds), args.num_blocks)):
        if n >= args.num_blocks:
            break
        clean = s["xyz"].numpy()
        label = s["label"].numpy()
        noise_seed = n + args.seed * 1000
        if args.noise_type == "mixed":
            noisy, _, _ = add_mixed_noise(clean, sigma=args.sigma, seed=noise_seed)
        elif args.noise_type == "outlier":
            noisy, _, _ = add_outlier_noise(clean, ratio=0.20, seed=noise_seed)
        else:
            noisy, _, _ = add_gaussian_noise(clean, sigma=args.sigma, seed=noise_seed)

        # clean (upper bound)
        with torch.no_grad():
            logits = seg(torch.from_numpy(clean)[None].to(dev))
        agg["clean"] += mIoU(logits[0].argmax(-1).cpu().numpy(), label, NUM_CLASSES)

        for m in methods:
            if m == "raw":
                denoised, kept = noisy, np.arange(len(noisy))
            elif m == "sor":
                denoised, kept = sor_with_idx(noisy)
            elif m == "bilateral":
                denoised, kept = bilateral(noisy), np.arange(len(noisy))
            elif m == "pcn":
                denoised, kept = denoise_bsrnet(noisy, pcn, dev)
            elif m == "bsrnet":
                denoised, kept = denoise_bsrnet(noisy, bsr, dev)
            with torch.no_grad():
                logits = seg(torch.from_numpy(denoised.astype(np.float32))[None].to(dev))
            pred = logits[0].argmax(-1).cpu().numpy()
            agg[m] += mIoU(pred, label[kept], NUM_CLASSES)
        n += 1

    print(f"\n=== Downstream segmentation mIoU (sigma={args.sigma}, {n} blocks) ===")
    for m in ["clean", *methods]:
        print(f"  {m:<12} mIoU={agg[m] / n:.4f}")


if __name__ == "__main__":
    main()
