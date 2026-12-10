"""Final real-data comparison: Raw / SOR / Bilateral / PCN / BSR-Net.

Both deep models (PCN and BSR-Net) are *fine-tuned on the same cleaned real
data*, so the comparison isolates the architectural contribution.  Held-out
patches are sampled from the same 20% val split used during fine-tuning.

Usage:
    python scripts/eval_real_compare.py \
        --clean cleaned_建筑_reduced.npy \
        --bsrnet-checkpoint runs/bsrnet_real/best.pt \
        --pcn-checkpoint runs/pcn_real/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bsrnet.baselines import bilateral, sor
from bsrnet.config import Config
from bsrnet.data.real_dataset import RealDenoiseDataset, load_clean_cloud
from bsrnet.metrics import chamfer_distance, hausdorff_distance, nearest_neighbor_indices, normal_consistency
from bsrnet.model.pcn_baseline import PointCleanNetBaseline
from bsrnet.train import build_model, device
from bsrnet.utils.geometry import estimate_normals, pack_geometric_features


def denoise_bsrnet(xyz, model, dev, patch_size=8192, keep_threshold=0.5):
    outs = []
    for i in range(0, len(xyz), patch_size):
        patch = xyz[i:i + patch_size]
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


def evaluate(pred, clean, gt_n, dev):
    p = torch.from_numpy(pred.astype(np.float32)).to(dev)
    g = torch.from_numpy(clean).to(dev)
    cd = chamfer_distance(p, g).item()
    hd = hausdorff_distance(p, g).item()
    ref = nearest_neighbor_indices(p, g)
    pn = torch.from_numpy(estimate_normals(pred, k=16)).to(dev)
    gn = torch.from_numpy(gt_n).to(dev)
    nc = normal_consistency(pn, gn, ref).item()
    return cd, hd, nc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--config", default="configs/bsrnet_mixed.yaml")
    ap.add_argument("--bsrnet-checkpoint", default="runs/bsrnet_real/best.pt")
    ap.add_argument("--pcn-checkpoint", default="runs/pcn_real/best.pt")
    ap.add_argument("--num-points", type=int, default=8192)
    ap.add_argument("--num-patches", type=int, default=200)
    args = ap.parse_args()

    dev = device()
    cfg = Config.from_yaml(args.config)
    clean = load_clean_cloud(args.clean)

    # same val split as fine-tuning (last 20% after seed-0 permutation)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(clean))
    split = int(len(clean) * 0.8)
    val_cloud = clean[idx[split:]]

    val_ds = RealDenoiseDataset(val_cloud, num_points=args.num_points,
                                noise_type="mixed", num_patches=args.num_patches, seed=1)

    bsr = build_model(cfg).to(dev).eval()
    bsr.load_state_dict(torch.load(args.bsrnet_checkpoint, map_location=dev))
    pcn = PointCleanNetBaseline(in_geom=cfg.model.in_geom).to(dev).eval()
    pcn.load_state_dict(torch.load(args.pcn_checkpoint, map_location=dev))

    agg = {m: [0.0, 0.0, 0.0] for m in ("raw", "sor", "bilateral", "pcn", "bsrnet")}
    n = 0
    for i in tqdm(range(len(val_ds)), desc="eval"):
        s = val_ds[i]
        clean = s["clean"].numpy()
        noisy = s["noisy"].numpy()
        gt_n = estimate_normals(clean, k=16)

        outs = {
            "raw": noisy,
            "sor": sor(noisy),
            "bilateral": bilateral(noisy),
            "pcn": denoise_bsrnet(noisy, pcn, dev),
            "bsrnet": denoise_bsrnet(noisy, bsr, dev),
        }
        for name, out in outs.items():
            cd, hd, nc = evaluate(out, clean, gt_n, dev)
            agg[name][0] += cd; agg[name][1] += hd; agg[name][2] += nc
        n += 1

    print(f"\n{'method':<12}{'CD':>10}{'HD':>10}{'NC':>10}")
    for name in ("raw", "sor", "bilateral", "pcn", "bsrnet"):
        print(f"{name:<12}{agg[name][0]/n:>10.5f}{agg[name][1]/n:>10.5f}{agg[name][2]/n:>10.5f}")


if __name__ == "__main__":
    main()
