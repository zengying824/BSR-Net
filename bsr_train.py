"""BSR-Net — complete self-contained training script.

Trains BSR-Net on S3DIS (or a single clean cloud for fine-tuning), mirroring
``bsrnet/train.py`` + ``bsrnet/losses.py`` + ``bsrnet/data/*.py`` + the
geometric-feature pipeline, in ONE file (no ``bsrnet`` package needed).

Only numpy + torch (+ optional scikit-learn) are required.

Usage (S3DIS):
    python bsr_train.py --root <Stanford3dDataset...> --noise mixed \
        --out-dir runs/bsrnet_mixed

Usage (fine-tune on a clean real cloud):
    python bsr_train.py --clean-cloud cleaned.npy --noise mixed \
        --out-dir runs/bsrnet_real --epochs 8

Defaults match ``configs/bsrnet_mixed.yaml``.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


# =========================================================================== #
# 1. Model building blocks (identical to bsr_denoise.py)
# =========================================================================== #
def build_mlp(dims, act=nn.LeakyReLU, bn=True, dropout=0.0):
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
    def __init__(self, dim, reduction=4):
        super().__init__()
        hidden = max(dim // reduction, 8)
        self.fc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(inplace=True),
                                nn.Linear(hidden, dim), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(dim=1, keepdim=True))


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.0):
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
        return self.norm(x + self.proj(out))


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=2.0, dropout=0.0):
        super().__init__()
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.attn(x)
        return self.norm2(x + self.ffn(x))


def farthest_point_sample(xyz, n):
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


class BuildingGeometryEncoder(nn.Module):
    def __init__(self, in_geom=12, out_dim=128, hidden=128):
        super().__init__()
        self.in_geom = in_geom
        self.fuse = build_mlp([3 + in_geom, hidden, out_dim], bn=False)

    def forward(self, xyz, geom):
        return self.fuse(torch.cat([xyz, geom], dim=-1))


class PointCleanNetEncoder(nn.Module):
    def __init__(self, in_dim=128, dims=(128, 256, 256)):
        super().__init__()
        self.lift = build_mlp([in_dim, *dims], bn=False)
        out = dims[-1]
        self.head = build_mlp([out * 2, out], bn=False)

    def forward(self, x):
        x = self.lift(x)
        g = x.max(dim=1, keepdim=True).values.expand_as(x)
        return self.head(torch.cat([x, g], dim=-1))


class TransformerEncoder(nn.Module):
    def __init__(self, dim=256, num_heads=4, num_layers=2, num_anchors=1024,
                 dropout=0.0):
        super().__init__()
        self.num_anchors = num_anchors
        self.anchor_proj = nn.Linear(dim + 3, dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, num_heads, dropout=dropout) for _ in range(num_layers)])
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
        attn = F.softmax(torch.matmul(q, kv.transpose(-2, -1)) / (C ** 0.5), dim=-1)
        ctx = torch.matmul(attn, kv)
        return self.proj(f + ctx)


class NoiseSurfaceDualAttention(nn.Module):
    def __init__(self, dim=256, hidden=128):
        super().__init__()
        self.noise_attn = ChannelAttention(dim)
        self.surface_attn = ChannelAttention(dim)
        self.noise_head = build_mlp([dim, hidden, 1], bn=False)
        self.surface_head = build_mlp([dim, hidden, 1], bn=False)
        self.gate = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(inplace=True),
                                  nn.Linear(hidden, 2), nn.Softmax(dim=-1))

    def forward(self, f):
        f_n = self.noise_attn(f)
        f_s = self.surface_attn(f)
        logit_n = self.noise_head(f_n)
        logit_s = self.surface_head(f_s)
        p_n = torch.sigmoid(logit_n).squeeze(-1)
        p_s = torch.sigmoid(logit_s).squeeze(-1)
        w = self.gate(torch.stack([p_n, p_s], dim=-1))
        keep = w[..., 0] * (1.0 - p_n) + w[..., 1] * p_s
        return {"logit_noise": logit_n.squeeze(-1), "logit_surface": logit_s.squeeze(-1),
                "p_noise": p_n, "p_surface": p_s, "keep": keep}


class StructuralRecoveryDecoder(nn.Module):
    def __init__(self, dim=256, hidden=128):
        super().__init__()
        self.pos_head = build_mlp([dim, hidden, hidden, 3], bn=False)
        self.normal_head = build_mlp([dim, hidden, hidden, 3], bn=False)
        self.conf_head = build_mlp([dim, hidden, 1], bn=False)

    def forward(self, f, in_normal):
        delta_p = self.pos_head(f)
        delta_n = self.normal_head(f)
        conf = torch.sigmoid(self.conf_head(f))
        n_hat = F.normalize(in_normal + delta_n, dim=-1)
        return {"delta_p": delta_p, "delta_n": delta_n, "normal_out": n_hat,
                "confidence": conf.squeeze(-1)}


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
        self.nsda = NoiseSurfaceDualAttention(dim=hidden_dim, hidden=embed_dim) if use_nsda else None
        self.srd = StructuralRecoveryDecoder(dim=hidden_dim, hidden=embed_dim) if use_srd else None
        self.noise_type_head = build_mlp([hidden_dim, embed_dim, 3], bn=False) if use_na else None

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
        return {"out": xyz + srd_out["delta_p"], "delta_p": srd_out["delta_p"],
                "normal_out": srd_out["normal_out"], "confidence": srd_out["confidence"],
                "p_noise": nsda_out["p_noise"], "p_surface": nsda_out["p_surface"],
                "logit_noise": nsda_out["logit_noise"], "logit_surface": nsda_out["logit_surface"],
                "keep": nsda_out["keep"], "noise_type_logit": noise_type_logit, "features": f}


# =========================================================================== #
# 2. Geometric features (identical to bsr_denoise.py)
# =========================================================================== #
try:
    from sklearn.neighbors import KDTree as _KDTree
    _HAS_SKLEARN = True
except ImportError:
    _KDTree = None
    _HAS_SKLEARN = False


def nearest_neighbor_indices_np(points, k=16):
    points = np.asarray(points, dtype=np.float64)
    if _HAS_SKLEARN:
        tree = _KDTree(points)
        _, idx = tree.query(points, k=k + 1)
        return idx[:, 1:]
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    return np.argsort(dist, axis=1)[:, 1:k + 1]


def _local_pca(points, k):
    points = np.asarray(points, dtype=np.float64)
    idx = nearest_neighbor_indices_np(points, k)
    neighbors = points[idx]
    centered = neighbors - points[:, None, :]
    cov = np.einsum("nij,nik->njk", centered, centered) / k
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = eigvals[:, ::-1]
    eigvecs = eigvecs[:, :, ::-1]
    normals = eigvecs[:, :, 2]
    flip = (normals[:, 2] < 0).astype(np.float64) * 2.0 - 1.0
    return normals * flip[:, None], eigvals, eigvecs


def estimate_normals(points, k=16):
    n, _, _ = _local_pca(points, k)
    return n.astype(np.asarray(points).dtype)


def pack_geometric_features(points, k=16):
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
    idx = nearest_neighbor_indices_np(points, k)
    neighbor_normals = normals[idx]
    consistency = np.mean(np.abs(np.einsum("nij,nj->ni", neighbor_normals, normals)), axis=1)
    neighbor_pts = points[idx]
    knn_dist = np.linalg.norm(neighbor_pts - points[:, None, :], axis=-1).mean(axis=1)
    density = knn_dist / (knn_dist.mean() + 1e-8)
    centroid_offset = np.median(neighbor_pts, axis=1) - points
    return np.column_stack([normals.astype(dtype), planarity.astype(dtype),
                            linearity.astype(dtype), curvature.astype(dtype),
                            verticality.astype(dtype), consistency.astype(dtype),
                            density.astype(dtype), centroid_offset.astype(dtype)])


# =========================================================================== #
# 3. Noise synthesis (identical to bsrnet/data/noise.py)
# =========================================================================== #
def _diag(points):
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def add_gaussian_noise(points, sigma=0.01, seed=None):
    rng = np.random.default_rng(seed)
    pts = np.asarray(points)
    noise = rng.normal(0.0, sigma * _diag(pts), size=pts.shape).astype(pts.dtype)
    return pts + noise, np.zeros(len(pts)), np.zeros(len(pts), dtype=np.int64)


def add_outlier_noise(points, ratio=0.10, seed=None):
    rng = np.random.default_rng(seed)
    pts = np.asarray(points)
    n = len(pts)
    k = int(round(ratio * n))
    if k <= 0:
        return pts, np.zeros(n), np.zeros(n, dtype=np.int64)
    idx = rng.choice(n, size=k, replace=False)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    margin = 0.05 * (hi - lo)
    noisy = pts.copy()
    noisy[idx] = rng.uniform(lo - margin, hi + margin, size=(k, pts.shape[1])).astype(pts.dtype)
    label = np.zeros(n); label[idx] = 1.0
    type_label = np.zeros(n, dtype=np.int64); type_label[idx] = 1
    return noisy, label, type_label


def add_density_noise(points, ratio=0.30, seed=None):
    rng = np.random.default_rng(seed)
    pts = np.asarray(points)
    n = len(pts)
    keep = max(int(round((1.0 - ratio) * n)), 1)
    idx = rng.choice(n, size=keep, replace=False)
    kept = pts[idx]
    type_label = np.zeros(n, dtype=np.int64)
    if keep < n:
        rep = rng.choice(keep, size=n - keep, replace=True)
        kept = np.vstack([kept, kept[rep]])
        type_label[keep:] = 2
    return kept, np.zeros(n), type_label


def add_mixed_noise(points, sigma=0.01, outlier_ratio=0.10, drop_ratio=0.20, seed=None):
    rng = np.random.default_rng(seed)
    n = len(points)
    pts = np.asarray(points)
    pts = pts + rng.normal(0.0, sigma * _diag(pts), size=pts.shape).astype(pts.dtype)
    label = np.zeros(n)
    type_label = np.zeros(n, dtype=np.int64)
    k = int(round(outlier_ratio * n))
    if k > 0:
        oidx = rng.choice(n, size=k, replace=False)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        margin = 0.05 * (hi - lo)
        pts[oidx] = rng.uniform(lo - margin, hi + margin, size=(k, pts.shape[1])).astype(pts.dtype)
        label[oidx] = 1.0
        type_label[oidx] = 1
    keep = max(int(round((1.0 - drop_ratio) * n)), 1)
    kidx = rng.choice(n, size=keep, replace=False)
    pts, label, type_label = pts[kidx], label[kidx], type_label[kidx]
    if keep < n:
        rep = rng.choice(keep, size=n - keep, replace=True)
        pts = np.vstack([pts, pts[rep]])
        label = np.concatenate([label, label[rep]])
        type_label = np.concatenate([type_label, type_label[rep]])
        type_label[keep:] = 2
    return pts, label, type_label


NOISE_FN = {"gaussian": add_gaussian_noise, "outlier": add_outlier_noise,
            "density": add_density_noise, "mixed": add_mixed_noise}


# =========================================================================== #
# 4. Metrics + loss (identical to bsrnet/metrics.py + losses.py)
# =========================================================================== #
def _min_dist_to(p1, p2, chunk=2048):
    p1 = p1.contiguous()
    mins = torch.full((p1.shape[0],), float("inf"), device=p1.device, dtype=p1.dtype)
    for s in range(0, p1.shape[0], chunk):
        d = torch.cdist(p1[s:s + chunk], p2)
        mins[s:s + chunk] = d.min(dim=1).values
    return mins


def chamfer_distance(p1, p2, chunk=2048):
    return _min_dist_to(p1, p2, chunk).mean() + _min_dist_to(p2, p1, chunk).mean()


@torch.no_grad()
def nearest_neighbor_indices_t(p1, p2, chunk=2048):
    idx = torch.empty(p1.shape[0], dtype=torch.long, device=p1.device)
    for s in range(0, p1.shape[0], chunk):
        idx[s:s + chunk] = torch.cdist(p1[s:s + chunk], p2).argmin(dim=1)
    return idx


class BSRNLoss(nn.Module):
    def __init__(self, lam_n=0.1, lam_s=0.1, lam_b=0.01, lam_cls=0.1,
                 lam_o=1.0, lam_type=0.5, chunk=2048, loss_points=0):
        super().__init__()
        self.lam_n = lam_n; self.lam_s = lam_s; self.lam_b = lam_b
        self.lam_cls = lam_cls; self.lam_o = lam_o; self.lam_type = lam_type
        self.chunk = chunk; self.loss_points = int(loss_points)

    def forward(self, pred, clean, clean_normals, geom, noise_label=None, noise_type=None):
        out = pred["out"]
        normal_out = pred["normal_out"]
        delta_p = pred["delta_p"]
        if self.loss_points and out.shape[1] > self.loss_points:
            idx = torch.randperm(out.shape[1], device=out.device)[:self.loss_points]
            out = out[:, idx]; normal_out = normal_out[:, idx]; delta_p = delta_p[:, idx]
            clean = clean[:, idx]; clean_normals = clean_normals[:, idx]; geom = geom[:, idx]
            logit_surface = pred["logit_surface"][:, idx]
            logit_noise = pred["logit_noise"][:, idx]
            noise_type_logit = pred["noise_type_logit"][:, idx]
            if noise_label is not None: noise_label = noise_label[:, idx]
            if noise_type is not None: noise_type = noise_type[:, idx]
        else:
            logit_surface = pred["logit_surface"]
            logit_noise = pred["logit_noise"]
            noise_type_logit = pred["noise_type_logit"]
        B, N, _ = out.shape
        if noise_label is not None:
            surf = (noise_label < 0.5).float()
        else:
            surf = torch.ones(B, N, device=out.device)
        surf_sum = surf.sum() + 1e-8

        l_cd = sum(chamfer_distance(out[b][surf[b] > 0.5], clean[b][surf[b] > 0.5], self.chunk)
                   for b in range(B) if (surf[b] > 0.5).sum() >= 2) / B

        ref_idx = torch.stack([nearest_neighbor_indices_t(out[b], clean[b], self.chunk)
                               for b in range(B)])
        ref_normals = torch.gather(clean_normals, 1, ref_idx.unsqueeze(-1).expand(-1, -1, 3))
        ref_points = torch.gather(clean, 1, ref_idx.unsqueeze(-1).expand(-1, -1, 3))

        n_out = F.normalize(normal_out, dim=-1)
        n_ref = F.normalize(ref_normals, dim=-1)
        cos = (n_out * n_ref).sum(dim=-1).abs()
        l_n = ((1.0 - cos) * surf).sum() / surf_sum

        plane_dist = ((out - ref_points) * n_ref).sum(dim=-1).abs()
        planarity = geom[:, :, 3]
        w_s = planarity / (planarity.mean() + 1e-8)
        l_s = (w_s * plane_dist * surf).sum() / surf_sum

        curvature = geom[:, :, 5]
        w_b = curvature / (curvature.mean() + 1e-8)
        l_b = (w_b * delta_p.norm(dim=-1) * surf).sum() / surf_sum

        l_o = F.binary_cross_entropy_with_logits(logit_noise, noise_label) if noise_label is not None else torch.zeros((), device=out.device)
        l_cls = F.binary_cross_entropy_with_logits(logit_surface, 1.0 - noise_label) if noise_label is not None else torch.zeros((), device=out.device)
        l_type = F.cross_entropy(noise_type_logit.reshape(-1, 3), noise_type.reshape(-1)) if noise_type is not None else torch.zeros((), device=out.device)

        total = l_cd + self.lam_n * l_n + self.lam_s * l_s + self.lam_b * l_b \
            + self.lam_o * l_o + self.lam_cls * l_cls + self.lam_type * l_type
        comps = {"total": total.detach(), "chamfer": l_cd.detach(), "normal": l_n.detach(),
                 "surface": l_s.detach(), "boundary": l_b.detach(), "outlier": l_o.detach(),
                 "classify": l_cls.detach(), "type": l_type.detach()}
        return total, comps


# =========================================================================== #
# 5. Data (S3DIS + a single clean cloud for fine-tuning)
# =========================================================================== #
def random_subsample(points, n):
    points = np.asarray(points)
    if n >= len(points):
        t = np.tile(points, (int(np.ceil(n / len(points))),)) if points.ndim == 1 \
            else np.tile(points, (int(np.ceil(n / len(points))), 1))
        return t[:n]
    return points[np.random.permutation(len(points))[:n]]


def load_txt_point_cloud(path):
    try:
        data = np.loadtxt(path)
    except (ValueError, UnicodeDecodeError):
        data = np.genfromtxt(path, invalid_raise=False)
        data = data[~np.isnan(data).any(axis=1)]
    if data.ndim == 1:
        data = data[None, :]
    return data


def _make_sample(clean_cloud, num_points, noise_type, noise_params, k, seed):
    """Normalise a clean patch to a unit sphere, degrade it, compute features."""
    rng = np.random.default_rng(seed)
    clean_np = random_subsample(np.asarray(clean_cloud, dtype=np.float32), num_points)
    center = clean_np.mean(axis=0)
    radius = float(np.linalg.norm(clean_np - center, axis=1).max()) + 1e-8
    clean_n = (clean_np - center) / radius

    noisy_n, noise_label, type_label = NOISE_FN[noise_type](
        clean_n, seed=int(rng.integers(0, 2**31)), **noise_params)
    noisy_n = random_subsample(noisy_n, num_points).astype(np.float32)
    noise_label = random_subsample(noise_label, num_points).astype(np.float32)
    type_label = random_subsample(type_label, num_points).astype(np.int64)

    feats = pack_geometric_features(noisy_n, k=k).astype(np.float32)
    clean_normals = estimate_normals(clean_n, k=k).astype(np.float32)
    return (torch.from_numpy(noisy_n), torch.from_numpy(feats),
            torch.from_numpy(noise_label), torch.from_numpy(type_label),
            torch.from_numpy(clean_n), torch.from_numpy(clean_normals))


class S3DISDenoiseDataset(torch.utils.data.Dataset):
    """S3DIS room patches.  --root points at Stanford3dDataset_v1.2_Aligned_Version."""

    def __init__(self, root, split="train", num_points=8192, noise_type="mixed",
                 noise_params=None, k=16, seed=0, patches_per_room=1, preload=False):
        self.root = Path(root)
        self.num_points = num_points
        self.noise_type = noise_type
        self.noise_params = dict(noise_params or {})
        self.k = k
        self.patches_per_room = max(1, int(patches_per_room))
        self._rng = np.random.default_rng(seed)
        areas = {"train": [1, 2, 3, 4, 6], "val": [5]}[split]
        rooms = []
        for a in areas:
            for txt in sorted(Path(root).glob(f"Area_{a}/*/*.txt")):
                if "Annotations" not in txt.parts:
                    rooms.append(txt)
        self.rooms = rooms
        self._cache = {}
        self._preloaded = {}
        if preload:
            for p in self.rooms:
                self._preloaded[p] = load_txt_point_cloud(str(p))[:, :3].astype(np.float32)

    def _load(self, p):
        if p in self._preloaded:
            return self._preloaded[p]
        if p not in self._cache:
            self._cache[p] = load_txt_point_cloud(str(p))[:, :3].astype(np.float32)
        return self._cache[p]

    def __len__(self):
        return len(self.rooms) * self.patches_per_room

    def __getitem__(self, i):
        room = self._load(self.rooms[i % len(self.rooms)])
        noisy, feats, nl, tl, clean, cn = _make_sample(
            room, self.num_points, self.noise_type, self.noise_params, self.k,
            int(self._rng.integers(0, 2**31)))
        return {"noisy": noisy, "feats": feats, "noise_label": nl, "noise_type": tl,
                "clean": clean, "clean_normals": cn}


class RealDenoiseDataset(torch.utils.data.Dataset):
    """Fine-tune on a single clean cloud (npy/las)."""

    def __init__(self, clean_cloud, num_points=8192, noise_type="mixed",
                 noise_params=None, k=16, num_patches=1000, seed=0):
        self.clean = np.asarray(clean_cloud, dtype=np.float32)
        self.num_points = num_points
        self.noise_type = noise_type
        self.noise_params = dict(noise_params or {})
        self.k = k
        self.num_patches = num_patches
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return self.num_patches

    def __getitem__(self, i):
        noisy, feats, nl, tl, clean, cn = _make_sample(
            self.clean, self.num_points, self.noise_type, self.noise_params, self.k,
            int(self._rng.integers(0, 2**31)))
        return {"noisy": noisy, "feats": feats, "noise_label": nl, "noise_type": tl,
                "clean": clean, "clean_normals": cn}


# =========================================================================== #
# 6. Training loop
# =========================================================================== #
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_clean_cloud(path):
    p = str(path)
    if p.endswith(".npy"):
        return np.load(p).astype(np.float32)
    if p.endswith((".las", ".laz")):
        import laspy
        with laspy.open(path) as f:
            parts = [np.stack([np.asarray(c.x), np.asarray(c.y), np.asarray(c.z)], axis=1)
                     for c in f.chunk_iterator(2_000_000)]
        return np.vstack(parts).astype(np.float32)
    return load_txt_point_cloud(p)[:, :3].astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="Train BSR-Net (self-contained)")
    ap.add_argument("--root", default=None, help="S3DIS root dir (train on S3DIS)")
    ap.add_argument("--clean-cloud", default=None, help="clean .npy/.las for fine-tuning")
    ap.add_argument("--noise", default="mixed")
    ap.add_argument("--num-points", type=int, default=8192)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--patches-per-room", type=int, default=2)
    ap.add_argument("--num-patches", type=int, default=1000)
    ap.add_argument("--loss-points", type=int, default=4096)
    ap.add_argument("--preload", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="runs/bsrnet_train")
    args = ap.parse_args()

    dev = device()
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    noise_params = {"gaussian": {"sigma": 0.01}, "outlier": {"ratio": 0.10},
                    "density": {"ratio": 0.30},
                    "mixed": {"sigma": 0.01, "outlier_ratio": 0.10, "drop_ratio": 0.20}}[args.noise]

    if args.clean_cloud is not None:
        cloud = load_clean_cloud(args.clean_cloud)
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(cloud))
        split = int(len(cloud) * 0.8)
        train_ds = RealDenoiseDataset(cloud[idx[:split]], args.num_points, args.noise,
                                      noise_params, args.k, args.num_patches, seed=args.seed)
        val_ds = RealDenoiseDataset(cloud[idx[split:]], args.num_points, args.noise,
                                    noise_params, args.k, max(1, args.num_patches // 10), seed=args.seed + 1)
    elif args.root:
        train_ds = S3DISDenoiseDataset(args.root, "train", args.num_points, args.noise,
                                       noise_params, args.k, args.seed, args.patches_per_room,
                                       args.preload)
        val_ds = S3DISDenoiseDataset(args.root, "val", args.num_points, args.noise,
                                     noise_params, args.k, args.seed + 1, 1)
    else:
        raise SystemExit("need --root (S3DIS) or --clean-cloud (fine-tune)")

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=1, shuffle=False)

    model = BSRNet().to(dev)
    loss_fn = BSRNLoss(lam_b=0.01, lam_o=1.0, lam_type=0.5,
                       chunk=2048, loss_points=args.loss_points)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[BSR-Net] {n_params:,} params | device={dev} | noise={args.noise} | "
          f"train={len(train_ds)} val={len(val_ds)}")

    best_cd = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for batch in pbar:
            noisy = batch["noisy"].to(dev); feats = batch["feats"].to(dev)
            clean = batch["clean"].to(dev); cn = batch["clean_normals"].to(dev)
            nl = batch["noise_label"].to(dev); nt = batch["noise_type"].to(dev)
            opt.zero_grad()
            pred = model(noisy, feats)
            loss, comps = loss_fn(pred, clean, cn, feats, nl, nt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            pbar.set_postfix({k: f"{v.item():.4f}" for k, v in comps.items() if v.numel() == 1})
        sched.step()

        if epoch % 2 == 0:
            model.eval()
            val_cd = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    pred = model(batch["noisy"].to(dev), batch["feats"].to(dev))
                    keep = pred["p_noise"][0] < 0.5
                    out = pred["out"][0][keep] if keep.sum() >= 3 else pred["out"][0]
                    val_cd += chamfer_distance(out, batch["clean"][0].to(dev)).item()
            val_cd /= max(len(val_loader), 1)
            print(f"  [val] epoch {epoch}: chamfer={val_cd:.6f}")
            if val_cd < best_cd:
                best_cd = val_cd
                torch.save(model.state_dict(), out_dir / "best.pt")
                print(f"  [val] new best -> {out_dir / 'best.pt'}")

        torch.save(model.state_dict(), out_dir / f"epoch_{epoch}.pt")

    torch.save(model.state_dict(), out_dir / "last.pt")
    print(f"[done] best val chamfer={best_cd:.6f}")


if __name__ == "__main__":
    main()
