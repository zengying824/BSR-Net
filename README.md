# BSR-Net: A Noise-Adaptive and Structural Preservation Point Cloud Denoising Network for Complex Building Scanning Environments

Official code, pretrained checkpoints, synthetic evaluation benchmarks, and real-world terrestrial laser scanning (TLS) sample data for **BSR-Net** (*Building Structure-aware Robust Network*).

## Overview

Real-world building TLS point clouds suffer from isolated flying-point outliers, range measurement noise, and uneven sampling density. **BSR-Net** combines a PointCleanNet-style local encoder and a 2-layer global Transformer with three specialized modules:

| Module | Full Name | Core Function |
| :--- | :--- | :--- |
| **BGE** | Building Geometry-aware Encoder | Computes 12-D local architectural priors (unit normal, planarity, linearity, curvature, verticality, normal consistency, normalized neighborhood density, and median centroid offset) and fuses them with normalized XYZ coordinates. |
| **NSDA** | Noise-Surface Dual Attention | Employs separately supervised noise and surface channel-attention branches; applies predicted outlier probabilities ($p_n < 0.5$) for explicit point filtering during inference. |
| **SRD** | Structural Recovery Decoder | Jointly predicts 3-D positional residuals ($\mathbf{p}' = \mathbf{p} + \Delta\mathbf{p}$) and unit-normal residuals ($\mathbf{n}' = \mathrm{normalize}(\mathbf{n} + \Delta\mathbf{n})$). |

---

## Repository Structure

```text
.
├── bsrnet/                         # Core PyTorch implementation (BGE, NSDA, SRD, Transformer, losses, metrics, baselines, seg models)
├── configs/                        # Training & ablation YAML configurations
├── scripts/                        # Benchmark generation, real-domain fine-tuning, evaluation, and downstream segmentation scripts
├── checkpoints/                    # Pretrained BSR-Net & ablation weights (.pt)
├── data/
│   ├── synthetic_benchmark/        # S3DIS Area 5 fixed benchmarks (69 rooms × 8,192 pts) for Gaussian, Outlier, Density, Mixed
│   └── real_tls_samples/           # Real-world building TLS samples (500k overview + 5m×5m beam-column-slab crop, raw & denoised)
├── bsr_train.py                    # Standalone training script
├── bsr_denoise.py                  # Standalone inference script for .npy / .ply / .las point clouds
├── requirements.txt
└── LICENSE
```

---

## Installation

Tested with Python 3.12 and PyTorch 2.x (CUDA 12.x):

```bash
pip install -r requirements.txt
```

Quick self-test (no dataset required):

```bash
python -m bsrnet.selftest
```

---

## Pretrained Checkpoints (`checkpoints/`)

| File | Noise Configuration / Role | Notes |
| :--- | :--- | :--- |
| `bsrnet_outlier.pt` | 10% Outlier | Best outlier suppression (CD = 0.0145, HD = 0.4512, NC = 0.9794 on S3DIS Area 5) |
| `bsrnet_gaussian_seed0.pt` | Gaussian ($\sigma = 0.01$) | Positional & normal residual restoration |
| `bsrnet_density.pt` | Density Drop (30%) | Random sampling loss stability |
| `bsrnet_mixed.pt` | Mixed Composite | Gaussian + 10% Outlier + 20% Density drop (lowest HD = 0.4921) |
| `bsrnet_real.pt` | Real-Domain Fine-Tuned | Fine-tuned on processed real-world building TLS data |
| `abl_wo_bge.pt` / `abl_wo_odb.pt` / `abl_wo_srd.pt` | Module Ablation | Removing BGE, NSDA (ODB), or SRD under Outlier noise |

---

## Usage

### 1. Evaluate on Provided Synthetic Benchmarks (`data/synthetic_benchmark/`)

```bash
python -m bsrnet.compare \
    --config configs/bsrnet_outlier.yaml \
    --checkpoint checkpoints/bsrnet_outlier.pt \
    --benchmark data/synthetic_benchmark \
    --noise-file outlier_ratio0.10.npz \
    --methods raw sor bilateral bsrnet
```

### 2. Denoise a Custom Point Cloud (`.ply` / `.npy` / `.las`)

```bash
python bsr_denoise.py \
    --input data/real_tls_samples/structural_raw.npy \
    --output denoised_structural.npy \
    --checkpoint checkpoints/bsrnet_mixed.pt
```

### 3. Training from Scratch on S3DIS

Download the official Stanford 3D Indoor Spaces Dataset (S3DIS, aligned version) and prepare via `scripts/prepare_s3dis.py`, then run:

```bash
python -m bsrnet.train --config configs/bsrnet_outlier.yaml
```

---

## Data Description

- **Public Dataset (S3DIS)**: Pre-training uses S3DIS Areas 1–4 and 6; quantitative benchmarks in `data/synthetic_benchmark/` contain all 69 held-out Area 5 rooms sampled to 8,192 points per room across four representative degradations (`gaussian_sigma0.01.npz`, `outlier_ratio0.10.npz`, `density_ratio0.30.npz`, `mixed_default.npz`).
- **Real-World Building TLS Samples (`data/real_tls_samples/`)**: Due to file size constraints of the full 65.13M-point raw TLS scan (2.2 GB), we provide representative `.npy` subsets for direct reproducibility and visualization:
  - `500k_raw.npy` / `500k_bsrnet.npy`: 500,000-point real building scan before and after BSR-Net denoising.
  - `structural_raw.npy` / `structural_bsrnet.npy`: High-density 5 m × 5 m beam–column–slab region (536,499 raw points → 530,589 denoised points).

---

## License

This project is released under the [MIT License](LICENSE).
