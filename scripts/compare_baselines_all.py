"""Run raw/sor/bilateral baselines on every synthetic benchmark noise file.

Prints one table per noise file: CD / HD / F@1cm / F@2cm / NC.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bsrnet.baselines import BASELINES
from bsrnet.metrics import (
    chamfer_distance,
    f_score,
    hausdorff_distance,
    nearest_neighbor_indices,
    normal_consistency,
)
from bsrnet.utils.geometry import estimate_normals


def eval_baseline(method, noisy, clean, gt_normals, dev):
    fn = BASELINES[method]
    cd = hd = f1 = f2 = nc = 0.0
    P = len(noisy)
    for i in range(P):
        denoised = fn(noisy[i])
        normals = estimate_normals(denoised, k=16)
        p = torch.from_numpy(denoised.astype(np.float32)).to(dev)
        g = torch.from_numpy(clean[i].astype(np.float32)).to(dev)
        cd += chamfer_distance(p, g).item()
        hd += hausdorff_distance(p, g).item()
        f1 += f_score(p, g, 0.01)["fscore"].item()
        f2 += f_score(p, g, 0.02)["fscore"].item()
        ref = nearest_neighbor_indices(p, g)
        pn = torch.from_numpy(normals.astype(np.float32)).to(dev)
        gn = torch.from_numpy(gt_normals[i].astype(np.float32)).to(dev)
        nc += normal_consistency(pn, gn, ref).item()
    return cd / P, hd / P, f1 / P, f2 / P, nc / P


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bench = Path("D:/My/22/数据集/公开数据集/synthetic_benchmark")
    files = sorted(bench.glob("*.npz"))
    methods = ["raw", "sor", "bilateral"]

    for f in files:
        d = np.load(f)
        clean, noisy = d["clean"], d["noisy"]
        gt_normals = [estimate_normals(clean[i], k=16) for i in range(len(clean))]
        print(f"\n=== {f.name} ===")
        print(f"{'method':<12}{'CD':>10}{'HD':>10}{'F@1cm':>10}{'F@2cm':>10}{'NC':>10}")
        for m in methods:
            cd, hd, f1, f2, nc = eval_baseline(m, noisy, clean, gt_normals, dev)
            print(f"{m:<12}{cd:>10.5f}{hd:>10.5f}{f1:>10.5f}{f2:>10.5f}{nc:>10.5f}")


if __name__ == "__main__":
    main()
