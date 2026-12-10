"""Crop a ~500k-point structural region (beams / slabs / columns) from the full
building LAS and run BSR-Net denoising on it.

Streams the multi-GB LAS in chunks, keeps a user-specified 3D box, then
denoises the cropped region.  Outputs raw + denoised .npy / .ply.

Usage:
    python scripts/crop_structural_region.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bsrnet.config import Config
from bsrnet.train import build_model, device
from bsrnet.utils.geometry import pack_geometric_features


def denoise_bsrnet(xyz: np.ndarray, model, dev, patch_size: int = 8192,
                   keep_threshold: float = 0.5) -> np.ndarray:
    """Block-wise BSR-Net denoising (unit-sphere normalise -> infer -> un-normalise)."""
    outs = []
    for i in tqdm(range(0, len(xyz), patch_size), desc="bsrnet", leave=False):
        patch = xyz[i : i + patch_size]
        n_real = len(patch)
        if n_real < patch_size:
            pad = patch_size - n_real
            patch = np.vstack([patch, patch[np.arange(pad) % n_real]])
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
        clean, keep = clean[:n_real], keep[:n_real]  # drop padding copies
        outs.append(clean[keep])
    return np.vstack(outs)


def write_ply(path: Path, xyz: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(xyz))
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for p in xyz:
            f.write("%.3f %.3f %.3f\n" % (p[0], p[1], p[2]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--las", default="D:/My/22/数据集/真实数据集/点云建筑（去噪方向）.las")
    ap.add_argument("--x0", type=float, default=8273.75)
    ap.add_argument("--x1", type=float, default=8279.25)
    ap.add_argument("--y0", type=float, default=5729.75)
    ap.add_argument("--y1", type=float, default=5735.25)
    ap.add_argument("--z0", type=float, default=2094.0)
    ap.add_argument("--z1", type=float, default=2130.0)
    ap.add_argument("--config", default="configs/bsrnet_mixed.yaml")
    ap.add_argument("--checkpoint", default="runs/bsrnet_mixed/best.pt")
    ap.add_argument("--out-dir", default="D:/My/22/runs/structural_region")
    args = ap.parse_args()

    # 1. stream + crop
    import laspy
    f = laspy.open(args.las)
    parts = []
    for chunk in tqdm(f.chunk_iterator(3_000_000), desc="crop"):
        x = np.asarray(chunk.x); y = np.asarray(chunk.y); z = np.asarray(chunk.z)
        m = (x >= args.x0) & (x <= args.x1) & (y >= args.y0) & (y <= args.y1) \
            & (z >= args.z0) & (z <= args.z1)
        if m.any():
            parts.append(np.stack([x[m], y[m], z[m]], axis=1))
    f.close()
    region = np.vstack(parts).astype(np.float32)
    print(f"[crop] x[{args.x0},{args.x1}] y[{args.y0},{args.y1}] "
          f"z[{args.z0},{args.z1}] -> {len(region):,} pts")

    # 2. BSR denoise
    dev = device()
    cfg = Config.from_yaml(args.config)
    model = build_model(cfg).to(dev).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location=dev))
    clean = denoise_bsrnet(region, model, dev)
    removed = len(region) - len(clean)
    print(f"[bsr]   {len(region):,} -> {len(clean):,}  "
          f"removed {removed:,} flying pts ({100.0 * removed / len(region):.1f}%)")

    # 3. save
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "structural_raw.npy", region)
    np.save(out_dir / "structural_bsrnet.npy", clean.astype(np.float32))
    write_ply(out_dir / "structural_raw.ply", region)
    write_ply(out_dir / "structural_bsrnet.ply", clean)
    print(f"[save]  -> {out_dir}  (structural_raw.ply / structural_bsrnet.ply + .npy)")


if __name__ == "__main__":
    main()
