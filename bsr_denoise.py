"""BSR-Net — complete self-contained denoising (inference) script.

Takes a noisy point cloud (.npy / .las / .laz / .txt, N x 3) and a trained
BSR-Net checkpoint, and writes the denoised point cloud (flying points removed,
surface positions recovered).

This file is self-contained: it re-declares the full BSR-Net architecture and
the geometric-feature pipeline, so it does NOT need the `bsrnet` package.  It
only needs numpy, torch, and (optionally) scikit-learn / laspy.

Usage:
    python bsr_denoise.py \
        --input  noisy.npy \
        --checkpoint runs/bsrnet_mixed/best.pt \
        --output  clean.ply \
        [--keep-threshold 0.5] [--patch-size 8192] [--k 16] [--cpu]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


# =========================================================================== #
# 1. Model building blocks (mirror of bsrnet/model/*.py)
# =========================================================================== #
def build_mlp(dims, act=nn.LeakyReLU, bn=True, dropout=0.0):
    """Linear -> (BN) -> Act -> (Dropout) per layer (activation on every layer)."""
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if bn:
            layers.append(nn.BatchNorm1d(dims[i + 1]))
        layers.append(act(0.2, inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation channel attention (NSDA branches)."""

    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        hidden = max(dim // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, dim), nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.fc(x.mean(dim=1, keepdim=True))  # (B, 1, C)
        return x * scale


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        return self.norm(x + out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=2.0, dropout=0.0):
        super().__init__()
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.attn(x)
        return self.norm2(x + self.ffn(x))


def farthest_point_sample(xyz: torch.Tensor, n: int) -> torch.Tensor:
    """Greedy FPS returning (B, n) indices."""
    B, N, _ = xyz.shape
    device = xyz.device
    n = min(n, N)
    idx = torch.zeros(B, n, dtype=torch.long, device=device)
    dist = torch.full((B, N), 1e10, device=device)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    for i in range(n):
        idx[:, i] = farthest
        centroid = xyz[torch.arange(B, device=device), farthest].unsqueeze(1)
        d = ((xyz - centroid) ** 2).sum(dim=-1)
        dist = torch.minimum(dist, d)
        farthest = dist.argmax(dim=-1)
    return idx


# =========================================================================== #
# 2. BSR-Net modules
# =========================================================================== #
class BuildingGeometryEncoder(nn.Module):
    """Module 1 (BGE): fuse xyz(3) + geometry(in_geom) -> per-point embedding."""

    def __init__(self, in_geom: int = 12, out_dim: int = 128, hidden: int = 128):
        super().__init__()
        self.in_geom = in_geom
        self.fuse = build_mlp([3 + in_geom, hidden, out_dim], bn=False)

    def forward(self, xyz, geom):
        return self.fuse(torch.cat([xyz, geom], dim=-1))


class PointCleanNetEncoder(nn.Module):
    """PointNet-family backbone: shared MLP + global max-pool + concat."""

    def __init__(self, in_dim: int = 128, dims=(128, 256, 256)):
        super().__init__()
        self.lift = build_mlp([in_dim, *dims], bn=False)
        out = dims[-1]
        self.head = build_mlp([out * 2, out], bn=False)

    def forward(self, x):
        x = self.lift(x)
        g = x.max(dim=1, keepdim=True).values.expand_as(x)
        return self.head(torch.cat([x, g], dim=-1))


class TransformerEncoder(nn.Module):
    """Global-relation transformer: FPS anchors + self-attn + cross-attn."""

    def __init__(self, dim=256, num_heads=4, num_layers=2, num_anchors=1024,
                 dropout=0.0):
        super().__init__()
        self.num_anchors = num_anchors
        self.anchor_proj = nn.Linear(dim + 3, dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, num_heads, dropout=dropout)
             for _ in range(num_layers)]
        )
        self.cross_q = nn.Linear(dim, dim)
        self.cross_kv = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, f, xyz):
        B, N, C = f.shape
        M = min(self.num_anchors, N)
        idx = farthest_point_sample(xyz, M)
        anchor_xyz = torch.gather(xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        anchor_f = torch.gather(f, 1, idx.unsqueeze(-1).expand(-1, -1, C))
        anchor = self.anchor_proj(torch.cat([anchor_f, anchor_xyz], dim=-1))
        for blk in self.blocks:
            anchor = blk(anchor)
        q = self.cross_q(f)
        kv = self.cross_kv(anchor)
        scores = torch.matmul(q, kv.transpose(-2, -1)) / (C ** 0.5)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, kv)
        return self.proj(f + ctx)


class NoiseSurfaceDualAttention(nn.Module):
    """Module 2 (NSDA): noise vs surface dual attention + fusion gate."""

    def __init__(self, dim: int = 256, hidden: int = 128):
        super().__init__()
        self.noise_attn = ChannelAttention(dim)
        self.surface_attn = ChannelAttention(dim)
        self.noise_head = build_mlp([dim, hidden, 1], bn=False)
        self.surface_head = build_mlp([dim, hidden, 1], bn=False)
        self.gate = nn.Sequential(
            nn.Linear(2, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 2), nn.Softmax(dim=-1),
        )

    def forward(self, f):
        f_n = self.noise_attn(f)
        f_s = self.surface_attn(f)
        logit_n = self.noise_head(f_n)
        logit_s = self.surface_head(f_s)
        p_n = torch.sigmoid(logit_n).squeeze(-1)
        p_s = torch.sigmoid(logit_s).squeeze(-1)
        w = self.gate(torch.stack([p_n, p_s], dim=-1))
        keep = w[..., 0] * (1.0 - p_n) + w[..., 1] * p_s
        return {
            "logit_noise": logit_n.squeeze(-1),
            "logit_surface": logit_s.squeeze(-1),
            "p_noise": p_n,
            "p_surface": p_s,
            "keep": keep,
        }


class StructuralRecoveryDecoder(nn.Module):
    """Module 3 (SRD): predict position + normal corrections."""

    def __init__(self, dim: int = 256, hidden: int = 128):
        super().__init__()
        self.pos_head = build_mlp([dim, hidden, hidden, 3], bn=False)
        self.normal_head = build_mlp([dim, hidden, hidden, 3], bn=False)
        self.conf_head = build_mlp([dim, hidden, 1], bn=False)

    def forward(self, f, in_normal):
        delta_p = self.pos_head(f)
        delta_n = self.normal_head(f)
        conf = torch.sigmoid(self.conf_head(f))
        n_hat = F.normalize(in_normal + delta_n, dim=-1)
        return {
            "delta_p": delta_p, "delta_n": delta_n,
            "normal_out": n_hat, "confidence": conf.squeeze(-1),
        }


class BSRNet(nn.Module):
    def __init__(self, in_geom=12, embed_dim=128, hidden_dim=256, num_heads=4,
                 num_layers=2, num_anchors=1024, dropout=0.0,
                 use_bge=True, use_nsda=True, use_na=True, use_srd=True):
        super().__init__()
        self.use_bge = use_bge
        self.use_nsda = use_nsda
        self.use_na = use_na
        self.use_srd = use_srd

        if use_bge:
            self.bge = BuildingGeometryEncoder(in_geom=in_geom, out_dim=embed_dim)
            enc_in = embed_dim
        else:
            self.bge = None
            enc_in = 3

        self.encoder = PointCleanNetEncoder(in_dim=enc_in,
                                            dims=(embed_dim, hidden_dim, hidden_dim))
        self.transformer = TransformerEncoder(dim=hidden_dim, num_heads=num_heads,
                                              num_layers=num_layers,
                                              num_anchors=num_anchors, dropout=dropout)
        self.nsda = NoiseSurfaceDualAttention(dim=hidden_dim, hidden=embed_dim) \
            if use_nsda else None
        self.srd = StructuralRecoveryDecoder(dim=hidden_dim, hidden=embed_dim) \
            if use_srd else None
        self.noise_type_head = build_mlp([hidden_dim, embed_dim, 3], bn=False) \
            if use_na else None

    def forward(self, xyz, geom):
        B, N, _ = xyz.shape
        g = self.bge(xyz, geom) if self.use_bge else xyz
        f = self.encoder(g)
        f = self.transformer(f, xyz)

        noise_type_logit = (self.noise_type_head(f) if self.use_na
                            else torch.zeros(B, N, 3, device=xyz.device))

        if self.use_nsda:
            nsda_out = self.nsda(f)
        else:
            zero = torch.zeros(B, N, device=xyz.device)
            one = torch.ones(B, N, device=xyz.device)
            nsda_out = {"p_noise": zero, "p_surface": one, "logit_noise": zero,
                        "logit_surface": zero, "keep": one}

        in_normal = geom[:, :, :3] if self.use_bge else torch.zeros_like(xyz)
        if self.use_srd:
            srd_out = self.srd(f, in_normal)
        else:
            srd_out = {"delta_p": torch.zeros_like(xyz), "normal_out": in_normal,
                       "confidence": torch.ones(B, N, device=xyz.device)}

        return {
            "out": xyz + srd_out["delta_p"],
            "delta_p": srd_out["delta_p"],
            "normal_out": srd_out["normal_out"],
            "confidence": srd_out["confidence"],
            "p_noise": nsda_out["p_noise"],
            "p_surface": nsda_out["p_surface"],
            "logit_noise": nsda_out["logit_noise"],
            "logit_surface": nsda_out["logit_surface"],
            "keep": nsda_out["keep"],
            "noise_type_logit": noise_type_logit,
            "features": f,
        }


# =========================================================================== #
# 3. Geometric features (mirror of bsrnet/utils/geometry.py)
# =========================================================================== #
try:
    from sklearn.neighbors import KDTree as _KDTree
    _HAS_SKLEARN = True
except ImportError:
    _KDTree = None
    _HAS_SKLEARN = False


def nearest_neighbor_indices(points, k=16):
    points = np.asarray(points, dtype=np.float64)
    if _HAS_SKLEARN:
        tree = _KDTree(points)
        _, idx = tree.query(points, k=k + 1)
        return idx[:, 1:]
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    order = np.argsort(dist, axis=1)
    return order[:, 1:k + 1]


def _local_pca(points, k):
    points = np.asarray(points, dtype=np.float64)
    idx = nearest_neighbor_indices(points, k)
    neighbors = points[idx]
    centered = neighbors - points[:, None, :]
    cov = np.einsum("nij,nik->njk", centered, centered) / k
    eigvals, eigvecs = np.linalg.eigh(cov)          # ascending
    eigvals = eigvals[:, ::-1]
    eigvecs = eigvecs[:, :, ::-1]
    normals = eigvecs[:, :, 2]
    flip = (normals[:, 2] < 0).astype(np.float64) * 2.0 - 1.0
    normals = normals * flip[:, None]
    return normals, eigvals, eigvecs


def pack_geometric_features(points, k=16):
    """Return (N, 12) BGE feature vector F_b.

    Channels: normal(3), planarity, linearity, curvature, verticality,
    consistency, density, centroid_offset(3).
    """
    dtype = np.asarray(points).dtype
    points = np.asarray(points, dtype=np.float64)
    normals, eigvals, _ = _local_pca(points, k)

    lam1, lam2, lam3 = eigvals[:, 0], eigvals[:, 1], eigvals[:, 2]
    lam_sum = lam1 + lam2 + lam3
    eps = 1e-10
    planarity = (lam2 - lam3) / (lam1 + eps)
    linearity = (lam1 - lam2) / (lam1 + eps)
    curvature = lam3 / (lam_sum + eps)
    verticality = 1.0 - np.abs(normals[:, 2])

    idx = nearest_neighbor_indices(points, k)
    neighbor_normals = normals[idx]
    consistency = np.mean(np.abs(np.einsum("nij,nj->ni", neighbor_normals, normals)),
                          axis=1)

    neighbor_pts = points[idx]
    knn_dist = np.linalg.norm(neighbor_pts - points[:, None, :], axis=-1).mean(axis=1)
    density = knn_dist / (knn_dist.mean() + 1e-8)

    centroid = np.median(neighbor_pts, axis=1)
    centroid_offset = centroid - points

    return np.column_stack([
        normals.astype(dtype), planarity.astype(dtype), linearity.astype(dtype),
        curvature.astype(dtype), verticality.astype(dtype), consistency.astype(dtype),
        density.astype(dtype), centroid_offset.astype(dtype),
    ])


# =========================================================================== #
# 4. Denoising
# =========================================================================== #
def denoise_bsrnet(xyz: np.ndarray, model, dev, patch_size=8192,
                   keep_threshold=0.5, k=16) -> np.ndarray:
    """Block-wise denoising: unit-sphere normalise -> infer -> un-normalise.

    The model is trained on near-origin unit-sphere patches, so each block is
    centred and scaled before inference and un-done afterwards.  Points whose
    NSDA noise score exceeds ``keep_threshold`` are dropped (flying points).
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    outs = []
    for i in tqdm(range(0, len(xyz), patch_size), desc="denoise"):
        patch = xyz[i:i + patch_size]
        n_real = len(patch)
        if n_real < patch_size:  # pad the last block, then drop the copies
            pad = patch_size - n_real
            patch = np.vstack([patch, patch[np.arange(pad) % n_real]])

        center = patch.mean(axis=0)
        radius = float(np.linalg.norm(patch - center, axis=1).max()) + 1e-8
        patch_n = (patch - center) / radius

        feats = pack_geometric_features(patch_n, k=k).astype(np.float32)
        with torch.no_grad():
            out = model(torch.from_numpy(patch_n)[None].to(dev),
                        torch.from_numpy(feats)[None].to(dev))
        clean = out["out"][0].cpu().numpy() * radius + center
        keep = (out["p_noise"][0] < keep_threshold).cpu().numpy()
        clean, keep = clean[:n_real], keep[:n_real]   # drop padding copies
        outs.append(clean[keep])
    return np.vstack(outs)


# =========================================================================== #
# 5. I/O
# =========================================================================== #
def load_cloud(path: str) -> np.ndarray:
    p = str(path).lower()
    if p.endswith(".npy"):
        a = np.load(path)
    elif p.endswith((".las", ".laz")):
        import laspy
        with laspy.open(path) as f:
            parts = [np.stack([np.asarray(c.x), np.asarray(c.y), np.asarray(c.z)],
                              axis=1) for c in f.chunk_iterator(2_000_000)]
        a = np.vstack(parts)
    else:  # ASCII xyz
        a = np.loadtxt(path)
    a = np.asarray(a, dtype=np.float32)
    assert a.ndim == 2 and a.shape[1] >= 3, f"expected (N, >=3), got {a.shape}"
    return a[:, :3]


def write_ply(path: str, xyz: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(xyz))
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for p in xyz:
            f.write("%.3f %.3f %.3f\n" % (p[0], p[1], p[2]))


def main() -> None:
    ap = argparse.ArgumentParser(description="BSR-Net denoising")
    ap.add_argument("--input", required=True, help="noisy cloud (.npy/.las/.laz/.txt)")
    ap.add_argument("--checkpoint", required=True, help=".pt state_dict checkpoint")
    ap.add_argument("--output", required=True, help="output .npy or .ply")
    ap.add_argument("--keep-threshold", type=float, default=0.5)
    ap.add_argument("--patch-size", type=int, default=8192)
    ap.add_argument("--k", type=int, default=16, help="kNN for geometric features")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[bsr] device = {dev}")

    model = BSRNet().to(dev).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location=dev))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[bsr] BSR-Net {n_params:,} params loaded from {args.checkpoint}")

    xyz = load_cloud(args.input)
    print(f"[bsr] loaded {len(xyz):,} points from {args.input}")

    clean = denoise_bsrnet(xyz, model, dev, patch_size=args.patch_size,
                           keep_threshold=args.keep_threshold, k=args.k)
    removed = len(xyz) - len(clean)
    print(f"[bsr] {len(xyz):,} -> {len(clean):,}  "
          f"removed {removed:,} flying pts ({100.0 * removed / len(xyz):.1f}%)")

    out = args.output
    if out.lower().endswith(".npy"):
        np.save(out, clean.astype(np.float32))
    else:
        write_ply(out, clean)
    print(f"[bsr] saved -> {out}")


if __name__ == "__main__":
    main()
