"""Model complexity table (下一步.txt 第 4 条): params / inference time / memory.

Measures the five denoising methods (Raw / SOR / Bilateral / PCN / BSR-Net) on a
fixed 8192-point patch and prints a Markdown-ready table.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bsrnet.baselines import bilateral, sor
from bsrnet.config import Config
from bsrnet.model.pcn_baseline import PointCleanNetBaseline
from bsrnet.train import build_model, device
from bsrnet.utils.geometry import pack_geometric_features

N = 8192
REPS = 10


def timed(fn, reps=REPS):
    # warmup
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def main() -> None:
    dev = device()
    rng = np.random.default_rng(0)
    xyz = rng.standard_normal((N, 3)).astype(np.float32)

    cfg = Config.from_yaml("configs/bsrnet_mixed.yaml")
    bsr = build_model(cfg).to(dev).eval()
    bsr.load_state_dict(torch.load("runs/bsrnet_real/best.pt", map_location=dev))
    pcn = PointCleanNetBaseline(in_geom=cfg.model.in_geom).to(dev).eval()
    pcn.load_state_dict(torch.load("runs/pcn_real/best.pt", map_location=dev))

    feat = pack_geometric_features(xyz, k=16).astype(np.float32)
    xt = torch.from_numpy(xyz)[None].to(dev)
    ft = torch.from_numpy(feat)[None].to(dev)

    def run_raw():
        return xyz

    def run_sor():
        return sor(xyz)

    def run_bil():
        return bilateral(xyz, iterations=2)

    def run_pcn():
        with torch.no_grad():
            return pcn(xt, ft)["out"][0].cpu().numpy()

    def run_bsr():
        with torch.no_grad():
            return bsr(xt, ft)["out"][0].cpu().numpy()

    # memory (peak)
    torch.cuda.reset_peak_memory_stats(dev)
    run_pcn()
    pcn_mem = torch.cuda.max_memory_allocated(dev) / 1e6
    torch.cuda.reset_peak_memory_stats(dev)
    run_bsr()
    bsr_mem = torch.cuda.max_memory_allocated(dev) / 1e6

    rows = [
        ("Raw", 0, timed(run_raw, reps=1), 0.0),
        ("SOR", 0, timed(run_sor, reps=1), 0.0),
        ("Bilateral", 0, timed(run_bil, reps=1), 0.0),
        ("PCN", sum(p.numel() for p in pcn.parameters()),
         timed(run_pcn), pcn_mem),
        ("BSR-Net", sum(p.numel() for p in bsr.parameters()),
         timed(run_bsr), bsr_mem),
    ]

    print("\n| 方法 | 参数量 | 推理时间 (8192点) | 峰值显存 |")
    print("|---|---|---|---|")
    for name, params, t, mem in rows:
        if params >= 1e6:
            pstr = f"{params/1e6:.2f}M"
        else:
            pstr = f"{params/1e3:.0f}K" if params else "—"
        memstr = f"{mem:.0f} MB" if mem else "—"
        tstr = f"{t*1000:.1f} ms" if t > 1e-3 else f"{t*1e6:.1f} us"
        print(f"| {name} | {pstr} | {tstr} | {memstr} |")


if __name__ == "__main__":
    main()
