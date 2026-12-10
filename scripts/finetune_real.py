"""Fine-tune BSR-Net on a cleaned real point cloud (下一步.txt ③ trial).

Loads your manually-cleaned GT, samples patches, adds mixed noise back, and
fine-tunes BSR-Net (optionally starting from the S3DIS-pretrained weights).
Then evaluates the fine-tuned model on held-out clean patches against Raw /
SOR / Bilateral / PCN / BSR-Net(s3dis).

Usage:
    python scripts/finetune_real.py --clean <path_to_clean_cloud> \
        --pretrained runs/bsrnet_mixed_seed0/best.pt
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
from bsrnet.losses import BSRNLoss
from bsrnet.metrics import chamfer_distance, hausdorff_distance, normal_consistency, nearest_neighbor_indices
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True, help="path to cleaned cloud (.npy/.las/.txt)")
    ap.add_argument("--config", default="configs/bsrnet_mixed.yaml")
    ap.add_argument("--model", default="bsrnet", choices=["bsrnet", "pcn"])
    ap.add_argument("--pretrained", default=None, help="S3DIS-pretrained checkpoint")
    ap.add_argument("--num-points", type=int, default=8192)
    ap.add_argument("--num-patches", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="D:/My/22/runs/bsrnet_real/best.pt")
    args = ap.parse_args()

    dev = device()
    cfg = Config.from_yaml(args.config)

    clean = load_clean_cloud(args.clean)
    print(f"[real] clean cloud: {clean.shape}")

    # train / val split (80/20)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(clean))
    split = int(len(clean) * 0.8)
    train_cloud, val_cloud = clean[idx[:split]], clean[idx[split:]]

    train_ds = RealDenoiseDataset(train_cloud, num_points=args.num_points,
                                  noise_type="mixed", num_patches=args.num_patches, seed=0)
    val_ds = RealDenoiseDataset(val_cloud, num_points=args.num_points,
                                noise_type="mixed", num_patches=100, seed=1)

    if args.model == "pcn":
        from bsrnet.model.pcn_baseline import PointCleanNetBaseline
        model = PointCleanNetBaseline(in_geom=cfg.model.in_geom).to(dev)
    else:
        model = build_model(cfg).to(dev)
    if args.pretrained:
        model.load_state_dict(torch.load(args.pretrained, map_location=dev))
        print("[real] loaded S3DIS-pretrained weights")

    loss_fn = BSRNLoss(
        lam_n=cfg.loss.lam_n, lam_s=cfg.loss.lam_s, lam_b=cfg.loss.lam_b,
        lam_o=cfg.loss.get("lam_o", 1.0), lam_cls=cfg.loss.get("lam_cls", 0.1),
        lam_type=cfg.loss.get("lam_type", 0.5),
        chunk=cfg.loss.chunk, loss_points=cfg.loss.get("loss_points", 4096),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    print(f"[real] fine-tuning {args.epochs} epochs on {len(train_ds)} patches ...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for i in tqdm(range(len(train_ds)), desc=f"epoch {epoch}/{args.epochs}", leave=False):
            s = train_ds[i]
            noisy = s["noisy"][None].to(dev)
            feats = s["feats"][None].to(dev)
            clean = s["clean"][None].to(dev)
            cn = s["clean_normals"][None].to(dev)
            lab = s["noise_label"][None].to(dev)
            typ = s["noise_type"][None].to(dev)
            opt.zero_grad()
            pred = model(noisy, feats)
            loss, _ = loss_fn(pred, clean, cn, feats, lab, typ)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        print(f"epoch {epoch}: loss={total/len(train_ds):.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"[real] saved fine-tuned model -> {args.out}")

    # ---- evaluation on held-out clean patches ------------------------- #
    print("\n[real] evaluating on held-out clean patches (mixed noise) ...")
    model.eval()
    pcn = PointCleanNetBaseline(in_geom=cfg.model.in_geom).to(dev).eval()
    # (PCN baseline: reuse S3DIS-trained pcn_mixed if present, else skip)
    from pathlib import Path as P
    pcn_ckpt = P("runs/pcn_mixed/best.pt")
    if pcn_ckpt.exists():
        pcn.load_state_dict(torch.load(pcn_ckpt, map_location=dev))
    else:
        pcn = None

    metrics = {"raw": [], "sor": [], "bilateral": [], "pcn": [], "bsrnet_real": []}
    for i in range(len(val_ds)):
        s = val_ds[i]
        clean = s["clean"].numpy()          # normalized patch
        noisy = s["noisy"].numpy()          # normalized + noise
        gt_n = estimate_normals(clean, k=16)
        for name, out in [("raw", noisy), ("sor", sor(noisy)), ("bilateral", bilateral(noisy))]:
            p = torch.from_numpy(out.astype(np.float32)).to(dev)
            g = torch.from_numpy(clean).to(dev)
            cd = chamfer_distance(p, g).item()
            hd = hausdorff_distance(p, g).item()
            ref = nearest_neighbor_indices(p, g)
            pn = torch.from_numpy(estimate_normals(out, k=16)).to(dev)
            gn = torch.from_numpy(gt_n).to(dev)
            nc = normal_consistency(pn, gn, ref).item()
            metrics[name].append((cd, hd, nc))
        out_real = denoise_bsrnet(noisy, model, dev)
        p = torch.from_numpy(out_real.astype(np.float32)).to(dev)
        g = torch.from_numpy(clean).to(dev)
        cd = chamfer_distance(p, g).item()
        hd = hausdorff_distance(p, g).item()
        ref = nearest_neighbor_indices(p, g)
        pn = torch.from_numpy(estimate_normals(out_real, k=16)).to(dev)
        gn = torch.from_numpy(gt_n).to(dev)
        nc = normal_consistency(pn, gn, ref).item()
        metrics["bsrnet_real"].append((cd, hd, nc))

    print(f"\n{'method':<14}{'CD':>10}{'HD':>10}{'NC':>10}")
    for name, vals in metrics.items():
        if not vals:
            continue
        a = np.array(vals)
        print(f"{name:<14}{a[:,0].mean():>10.5f}{a[:,1].mean():>10.5f}{a[:,2].mean():>10.5f}")


if __name__ == "__main__":
    main()
