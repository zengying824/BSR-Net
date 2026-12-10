"""BSR-Net evaluation on the synthetic S3DIS benchmark.

Reports Chamfer Distance, Hausdorff Distance, F-score (1cm/2cm) and Normal
Consistency, averaged over the held-out area.

Example:
    python -m bsrnet.eval --config configs/bsrnet.yaml --checkpoint runs/bsrnet/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .data import S3DISDenoiseDataset
from .metrics import evaluate, nearest_neighbor_indices, normal_consistency
from .model import BSRNet
from .train import build_model, device, move_batch


def run_eval(cfg: Config, checkpoint: str | None) -> None:
    dev = device()
    model = build_model(cfg).to(dev)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location=dev))
    model.eval()

    ds = S3DISDenoiseDataset(
        root=cfg.data.root,
        split="val",
        num_points=cfg.data.num_points,
        noise_type=cfg.data.noise_type,
        noise_params=cfg.data.noise_params,
        k=cfg.data.k,
        seed=999,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    agg = {"chamfer": 0.0, "hausdorff": 0.0, "fscore@0.01": 0.0,
           "fscore@0.02": 0.0, "normal": 0.0}
    n = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="eval"):
            batch = move_batch(batch, dev)
            pred = model(batch["noisy"], batch["feats"])

            out = pred["out"][0]
            clean = batch["clean"][0]
            metrics = evaluate(out, clean)
            for k in ("chamfer", "hausdorff", "fscore@0.01", "fscore@0.02"):
                agg[k] += metrics[k]

            ref_idx = nearest_neighbor_indices(out, clean)
            agg["normal"] += normal_consistency(
                pred["normal_out"][0], batch["clean_normals"][0], ref_idx
            ).item()
            n += 1

    print("\n=== BSR-Net evaluation (mean over %d patches) ===" % n)
    for k, v in agg.items():
        print(f"  {k:>14}: {v / n:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BSR-Net")
    parser.add_argument("--config", type=str, default="configs/bsrnet.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()
    run_eval(Config.from_yaml(args.config), args.checkpoint)


if __name__ == "__main__":
    main()
