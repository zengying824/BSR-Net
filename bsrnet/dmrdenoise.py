"""DMRDenoise (ACM MM 2020) inference, self-contained.

Reuses the official model code (``models/net.py``) but bypasses the PyTorch
Lightning wrapper and the compiled EMD CUDA op (EMD is only used by the training
loss, never at inference).  Loads the official pretrained ``*.ckpt`` directly.

The denoising pipeline (normalize -> KMeans patches -> kNN-expand -> forward ->
denormalize) mirrors the official ``denoise.py``.

Usage:
    dmr = DMRDenoise(".../dmrdenoise-master", "pretrained/supervised/epoch=153.ckpt")
    clean = dmr.denoise(noisy_xyz)   # (N,3) -> (N,3)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.neighbors import kneighbors_graph


def _load_net(repo_root: str, ckpt_path: str, device: str):
    sys.path.insert(0, str(Path(repo_root).resolve()))
    from models.net import DenoiseNet  # imports ops.emd (stubbed) transitively

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ck["hparams"]
    knn = [int(x) for x in hp["knn"].split(",")]
    net = DenoiseNet(
        loss_rec=hp.get("loss_rec", "emd"),
        loss_ds=hp.get("loss_ds", "cd"),
        activation=hp.get("activation", "relu"),
        dynamic_graph=not hp.get("static_graph", False),
        conv_knns=knn,
        conv_channels=32,
        conv_layer_out_dim=24,
        gpool_use_mlp=hp.get("gpool_mlp", False),
    )
    sd = {k[6:] if k.startswith("model.") else k: v for k, v in ck["state_dict"].items()}
    net.load_state_dict(sd)
    net.to(device)
    net.eval()
    return net


def _normalize(v):
    center = v.mean(axis=0, keepdims=True)
    v = v - center
    scale = (1.0 / np.abs(v).max()) * 0.999999
    return v * scale, center, scale


class DMRDenoise:
    def __init__(self, repo_root: str, ckpt_path: str, device: str | None = None,
                 patch_size: int = 1000, expand_knn: int = 16, random_state: int = 0):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.patch_size = patch_size
        self.expand_knn = expand_knn
        self.random_state = random_state
        self.net = _load_net(repo_root, ckpt_path, self.device)

    def denoise(self, xyz: np.ndarray) -> np.ndarray:
        pc = np.asarray(xyz, dtype=np.float32)
        pc, center, scale = _normalize(pc)
        n_clusters = math.ceil(pc.shape[0] / self.patch_size)
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state).fit(pc)
        knn_graph = kneighbors_graph(pc, n_neighbors=self.expand_knn, mode="distance",
                                     include_self=False)
        knn_rows = knn_graph.tolil().rows  # list of lists of int indices

        denoised_parts = []
        with torch.no_grad():
            for i in range(n_clusters):
                pts_idx = np.where(kmeans.labels_ == i)[0]
                expand_idx = np.unique(np.concatenate([knn_rows[j] for j in pts_idx])).astype(np.int64)
                patch = torch.from_numpy(pc[expand_idx].astype(np.float32))[None].to(self.device)
                pred = self.net(patch).detach().cpu().reshape(-1, 3).numpy()
                denoised_parts.append(pred)
        denoised = np.concatenate(denoised_parts, axis=0)
        return (denoised / scale) + center
