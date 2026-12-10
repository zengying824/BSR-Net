"""Quick self-test: forward + loss + metrics on random data (no dataset needed).

Run:  python -m bsrnet.selftest
"""

from __future__ import annotations

import numpy as np
import torch

from .data.noise import add_gaussian_noise, add_mixed_noise, add_outlier_noise
from .losses import BSRNLoss
from .metrics import evaluate, normal_consistency
from .model import BSRNet
from .utils.geometry import pack_geometric_features


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, N = 1, 2048
    print(f"[selftest] device={dev}")

    # --- noise synthesis ------------------------------------------------- #
    clean = np.random.default_rng(0).normal(size=(N, 3)).astype(np.float32)
    noisy, label, _ = add_gaussian_noise(clean, sigma=0.01, seed=0)
    assert noisy.shape == (N, 3) and label.shape == (N,)
    noisy_o, label_o, type_o = add_outlier_noise(clean, ratio=0.1, seed=0)
    assert (label_o == 1.0).sum() > 0 and (type_o == 1).sum() > 0
    noisy_m, label_m, type_m = add_mixed_noise(clean, seed=0)
    assert type_m.min() >= 0 and type_m.max() <= 2
    print("[selftest] noise synthesis OK "
          f"(outlier={int(label_o.sum())}, mixed types={np.unique(type_m).tolist()})")

    # --- geometry features ------------------------------------------------ #
    feats = pack_geometric_features(noisy, k=16)
    assert feats.shape == (N, 12), feats.shape
    print("[selftest] geometric features OK (N, 12)")

    # --- model forward ---------------------------------------------------- #
    model = BSRNet(in_geom=12).to(dev).eval()
    n_params = sum(p.numel() for p in model.parameters())
    xyz = torch.from_numpy(noisy)[None].to(dev)
    g = torch.from_numpy(feats)[None].to(dev)
    with torch.no_grad():
        out = model(xyz, g)
    assert out["out"].shape == (B, N, 3)
    assert out["normal_out"].shape == (B, N, 3)
    assert out["keep"].shape == (B, N)
    print(f"[selftest] BSR-Net forward OK ({n_params:,} params)")

    # --- loss ------------------------------------------------------------- #
    loss_fn = BSRNLoss()
    clean_t = torch.from_numpy(clean)[None].to(dev)
    normals_t = torch.from_numpy(
        np.abs(np.random.default_rng(1).normal(size=(N, 3))).astype(np.float32)
    )[None].to(dev)
    total, comps = loss_fn(out, clean_t, normals_t, g, None)
    print("[selftest] loss OK:", {k: round(v.item(), 4) for k, v in comps.items()})

    # --- metrics ---------------------------------------------------------- #
    m = evaluate(out["out"][0], clean_t[0])
    print("[selftest] metrics OK:", {k: round(v, 4) for k, v in m.items()})

    print("\n[selftest] ALL PASSED [OK]")


if __name__ == "__main__":
    main()
