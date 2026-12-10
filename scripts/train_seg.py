"""Train a (lightweight) semantic-segmentation network on clean S3DIS.

Strengthened vs. the first version:
  * trains at the same point count it is evaluated on (8192),
  * more rooms / patches and a cosine LR schedule for convergence,
  * ``--seed`` so the downstream 3-seed experiment is reproducible,
  * periodic clean val mIoU -> keeps the best checkpoint (not just the last).

Usage:
    python scripts/train_seg.py --model pointtransformer --out runs/seg_pt/best.pt
    python scripts/train_seg.py --model kpconv           --out runs/seg_kpconv/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bsrnet.data.s3dis_seg import CLASS_NAMES, S3DISSegDataset
from bsrnet.seg_model import PointNet2Seg

NUM_CLASSES = len(CLASS_NAMES)


def mIoU(logits: torch.Tensor, labels: torch.Tensor) -> float:
    pred = logits.argmax(dim=-1)
    ious = []
    for c in range(NUM_CLASSES):
        tp = ((pred == c) & (labels == c)).sum().item()
        fp = ((pred == c) & (labels != c)).sum().item()
        fn = ((pred != c) & (labels == c)).sum().item()
        ious.append(tp / (tp + fp + fn + 1e-8))
    return float(np.mean(ious))


def eval_clean(model, val_ds, dev, num_blocks=30) -> float:
    model.eval()
    tot, n = 0.0, 0
    for s in tqdm(val_ds, total=num_blocks, leave=False, desc="val"):
        if n >= num_blocks:
            break
        with torch.no_grad():
            logits = model(s["xyz"][None].to(dev))
        tot += mIoU(logits, s["label"].to(dev))
        n += 1
    model.train()
    return tot / n


def build_seg_model(name: str, dev):
    if name == "pointtransformer":
        from bsrnet.pt_seg import PointTransformerSeg
        return PointTransformerSeg(num_classes=NUM_CLASSES).to(dev)
    if name == "kpconv":
        from bsrnet.kpconv_seg import KPConvSeg
        return KPConvSeg(num_classes=NUM_CLASSES).to(dev)
    return PointNet2Seg(num_classes=NUM_CLASSES).to(dev)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/My/22/数据集/公开数据集/Stanford3dDataset_v1.2_Aligned_Version")
    ap.add_argument("--num-points", type=int, default=8192)
    ap.add_argument("--patches-per-room", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-rooms", type=int, default=68)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--model", default="pointnet2", choices=["pointnet2", "pointtransformer", "kpconv"])
    ap.add_argument("--out", default="D:/My/22/runs/seg/best.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = S3DISSegDataset(args.root, split="train", num_points=args.num_points,
                         patches_per_room=args.patches_per_room,
                         max_rooms=args.max_rooms, seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_ds = S3DISSegDataset(args.root, split="val", num_points=args.num_points)

    model = build_seg_model(args.model, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    print(f"[seg] {args.model} | {sum(p.numel() for p in model.parameters()):,} params | "
          f"{len(ds)} samples/epoch | seed={args.seed} | device={dev}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_miou = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            xyz = batch["xyz"].to(dev)
            label = batch["label"].to(dev)
            opt.zero_grad()
            logits = model(xyz)
            loss = F.cross_entropy(logits.reshape(-1, NUM_CLASSES), label.reshape(-1))
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()

        msg = f"epoch {epoch}: loss={total / len(loader):.4f}"
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            miou = eval_clean(model, val_ds, dev)
            msg += f"  val_mIoU={miou*100:.2f}%"
            if miou > best_miou:
                best_miou = miou
                torch.save(model.state_dict(), out_path)
                msg += "  [best]"
        print(msg, flush=True)

    # keep the last-epoch snapshot separately; out_path already holds the best
    torch.save(model.state_dict(), out_path.with_name(out_path.stem + "_last.pt"))
    print(f"[seg] best mIoU={best_miou*100:.2f}% -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
