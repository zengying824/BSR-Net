"""Pointfilter (TVCG 2021) inference, self-contained.

Reproduces the official pointfilternet model and the patch-based PCA-aligned
denoising pipeline (test.py + Pointfilter_DataLoader.py), without the compiled
Chamfer op (which the original uses only for evaluation).

Usage:
    pf = PointFilter(".../pointfilter-master/Summary/pre_train_model/model_full_ae.pth")
    clean = pf.denoise(noisy_xyz)   # (N,3) -> (N,3)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA


# --- model (identical to official Pointfilter_Network_Architecture.py) ---
class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.conv4 = nn.Conv1d(256, 512, 1)
        self.conv5 = nn.Conv1d(512, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(1024)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        return torch.max(x, dim=-1)[0]


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 3)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        return torch.tanh(self.fc3(x))


class _PointFilterNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _Encoder()
        self.decoder = _Decoder()

    def forward(self, x):
        return self.decoder(self.encoder(x))


# --- PCA alignment (array-based rewrite of Pointfilter_Utils) ---
def _rotation_matrix(a, c, s):
    return np.array([
        [a[0] * a[0] * (1 - c) + c, a[0] * a[1] * (1 - c) - s * a[2], a[0] * a[2] * (1 - c) + s * a[1]],
        [a[0] * a[1] * (1 - c) + s * a[2], a[1] * a[1] * (1 - c) + c, a[1] * a[2] * (1 - c) - s * a[0]],
        [a[0] * a[2] * (1 - c) - s * a[1], a[1] * a[2] * (1 - c) + s * a[0], a[2] * a[2] * (1 - c) + c],
    ])


def _rot_between(sour, dest, vert=None):
    if np.linalg.norm(np.cross(sour, dest)) == 0 or abs(np.dot(sour, dest)) >= 1.0:
        if np.dot(sour, dest) < 0:
            axis = vert / np.linalg.norm(vert)
            a = np.cos(np.pi / 2); b, c, d = -axis * np.sin(np.pi / 2)
            return np.array([
                [a * a + b * b - c * c - d * d, 2 * (b * c + a * d), 2 * (b * d - a * c)],
                [2 * (b * c - a * d), a * a + c * c - b * b - d * d, 2 * (c * d + a * b)],
                [2 * (b * d + a * c), 2 * (c * d - a * b), a * a + d * d - b * b - c * c],
            ])
        return np.identity(3)
    alpha = np.arccos(np.dot(sour, dest))
    a = np.cross(sour, dest) / np.linalg.norm(np.cross(sour, dest))
    c, s = np.cos(alpha), np.sin(alpha)
    return _rotation_matrix(a, c, s)


def _pca_alignment(pts):
    pca = PCA(n_components=3).fit(pts)
    dirs = pca.components_  # (3,3) rows = principal dirs
    dirs /= np.linalg.norm(dirs, 2, axis=0)
    r1 = _rot_between(dirs[2], np.array([0, 0, 1]), dirs[1])
    dirs = (r1 @ dirs.T).T
    r2 = _rot_between(dirs[1], np.array([1, 0, 0]), dirs[2])
    aligned = (r2 @ r1 @ pts.T).T
    inv = np.linalg.inv(r2 @ r1)
    return aligned, inv


class PointFilter:
    def __init__(self, ckpt_path: str, device: str | None = None, patch_radius: float = 0.05,
                 points_per_patch: int = 500, batch_size: int = 512, seed: int = 0):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.patch_radius = patch_radius
        self.points_per_patch = points_per_patch
        self.batch_size = batch_size
        self.rng = np.random.RandomState(seed)
        self.model = _PointFilterNet().to(self.device).eval()
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["state_dict"])

    def denoise(self, xyz: np.ndarray) -> np.ndarray:
        pts = np.asarray(xyz, dtype=np.float32)
        n = len(pts)
        bbdiag = float(np.linalg.norm(pts.max(0) - pts.min(0), 2))
        radius = bbdiag * self.patch_radius
        tree = cKDTree(pts)

        out = np.empty_like(pts)
        for start in range(0, n, self.batch_size):
            idxs = np.arange(start, min(start + self.batch_size, n))
            patches = []
            invs = []
            valid = []
            for i in idxs:
                nb = tree.query_ball_point(pts[i], radius)
                if len(nb) < 3:
                    valid.append(False); patches.append(None); invs.append(None)
                    continue
                patch = pts[nb] - pts[i]
                patch, inv = _pca_alignment(patch)
                patch = patch / radius
                if len(patch) > self.points_per_patch:
                    s = self.rng.choice(len(patch), self.points_per_patch, replace=False)
                else:
                    s = self.rng.choice(len(patch), self.points_per_patch, replace=True)
                patches.append(patch[s])
                invs.append(inv)
                valid.append(True)

            batch = np.stack([p for p in patches if p is not None])
            with torch.no_grad():
                x = torch.from_numpy(batch.astype(np.float32)).transpose(1, 2).to(self.device)
                disp = self.model(x).unsqueeze(2)  # (B, 3, 1) in aligned space
                inv_t = torch.from_numpy(np.stack([v for v in invs if v is not None]).astype(np.float32)).to(self.device)
                disp = torch.bmm(inv_t, disp).squeeze(2).cpu().numpy()  # (B, 3) rotated

            k = 0
            for j, i in enumerate(idxs):
                if valid[j]:
                    out[i] = disp[k] * radius + pts[i]
                    k += 1
                else:
                    out[i] = pts[i]
        return out
