"""BSR-Net training entry point.

Example:
    python -m bsrnet.train --config configs/bsrnet.yaml
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .data import S3DISDenoiseDataset
from .losses import BSRNLoss
from .metrics import chamfer_distance
from .model import BSRNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(cfg: Config):
    if cfg.model.get("type", "bsrnet") == "pcn":
        from .model.pcn_baseline import PointCleanNetBaseline
        return PointCleanNetBaseline(in_geom=cfg.model.in_geom)
    return BSRNet(
        in_geom=cfg.model.in_geom,
        embed_dim=cfg.model.embed_dim,
        hidden_dim=cfg.model.hidden_dim,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        num_anchors=cfg.model.num_anchors,
        dropout=cfg.model.dropout,
        use_bge=cfg.model.get("use_bge", True),
        use_nsda=cfg.model.get("use_nsda", True),
        use_na=cfg.model.get("use_na", True),
        use_srd=cfg.model.get("use_srd", True),
    )


def move_batch(batch: dict[str, torch.Tensor], dev: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(dev) for k, v in batch.items()}


def train(cfg: Config) -> None:
    dev = device()
    set_seed(cfg.train.seed)

    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Data ---------------------------------------------------------- #
    train_ds = S3DISDenoiseDataset(
        root=cfg.data.root,
        split="train",
        num_points=cfg.data.num_points,
        noise_type=cfg.data.noise_type,
        noise_params=cfg.data.noise_params,
        k=cfg.data.k,
        seed=cfg.train.seed,
        patches_per_room=cfg.data.get("patches_per_room", 1),
        preload=cfg.data.get("preload", False),
    )
    val_ds = S3DISDenoiseDataset(
        root=cfg.data.root,
        split="val",
        num_points=cfg.data.num_points,
        noise_type=cfg.data.noise_type,
        noise_params=cfg.data.noise_params,
        k=cfg.data.k,
        seed=cfg.train.seed + 1,
        patches_per_room=cfg.data.get("patches_per_room", 1),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size,
                              shuffle=True, num_workers=cfg.data.num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=cfg.data.num_workers)

    # --- Model / loss / optim ------------------------------------------ #
    model = build_model(cfg).to(dev)
    loss_fn = BSRNLoss(
        lam_n=cfg.loss.lam_n,
        lam_s=cfg.loss.lam_s,
        lam_b=cfg.loss.lam_b,
        lam_cls=cfg.loss.lam_cls,
        lam_o=cfg.loss.get("lam_o", 1.0),
        lam_type=cfg.loss.get("lam_type", 0.5),
        chunk=cfg.loss.chunk,
        loss_points=cfg.loss.get("loss_points", 0),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.train.epochs
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[BSR-Net] {n_params:,} parameters | device={dev} "
          f"| train samples={len(train_ds)} val samples={len(val_ds)}")

    best_cd = float("inf")
    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        total = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.train.epochs}")
        for step, batch in enumerate(pbar):
            batch = move_batch(batch, dev)
            optimizer.zero_grad()
            pred = model(batch["noisy"], batch["feats"])
            loss, comps = loss_fn(
                pred, batch["clean"], batch["clean_normals"],
                batch["feats"], batch.get("noise_label"), batch.get("noise_type"),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total += loss.item()
            if step % cfg.train.log_every == 0:
                pbar.set_postfix({k: f"{v.item():.4f}" for k, v in comps.items()})

        scheduler.step()

        # --- validation ------------------------------------------------- #
        if epoch % cfg.train.val_every == 0:
            model.eval()
            val_cd = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = move_batch(batch, dev)
                    pred = model(batch["noisy"], batch["feats"])
                    # Remove points the Outlier Detection Branch flags as noise.
                    keep = pred["p_noise"][0] < 0.5
                    out = pred["out"][0][keep] if keep.sum() >= 3 else pred["out"][0]
                    val_cd += chamfer_distance(out, batch["clean"][0]).item()
            val_cd /= max(len(val_loader), 1)
            print(f"  [val] epoch {epoch}: chamfer={val_cd:.6f}")

            if val_cd < best_cd:
                best_cd = val_cd
                torch.save(model.state_dict(), out_dir / "best.pt")
                print(f"  [val] new best -> {out_dir / 'best.pt'}")

        if epoch % cfg.train.save_every == 0:
            torch.save(model.state_dict(), out_dir / f"epoch_{epoch}.pt")

    torch.save(model.state_dict(), out_dir / "last.pt")
    print(f"[done] best val chamfer={best_cd:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BSR-Net")
    parser.add_argument("--config", type=str, default="configs/bsrnet.yaml")
    parser.add_argument("--seed", type=int, default=None, help="override train.seed")
    parser.add_argument("--out-dir", type=str, default=None, help="override train.out_dir")
    parser.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    args = parser.parse_args()
    cfg = Config.from_yaml(args.config)
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.out_dir is not None:
        cfg.train.out_dir = args.out_dir
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    train(cfg)


if __name__ == "__main__":
    main()
