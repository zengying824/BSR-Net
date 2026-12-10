"""ScoreDenoise (ICCV 2021) inference, self-contained.

Reproduces the official model architecture (FeatureExtraction + ScoreNet +
DenoiseNet) and the patch-based Langevin denoising, but replaces the two native
dependencies of the official repo:
  * ``pytorch3d.ops.knn_points`` -> ``sklearn.neighbors.KDTree``
  * ``torch_cluster.fps``         -> a pure-numpy farthest-point sampling

so it runs under the current PyTorch (2.11) without compiling anything.  Loads
the official pretrained ``pretrained/ckpt.pt``.

Usage:
    sd = ScoreDenoise(".../score-denoise-main/pretrained/ckpt.pt")
    clean = sd.denoise(noisy_xyz)   # (N, 3) -> (N, 3)
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import Module, ModuleList


# --------------------------------------------------------------------------- #
# pure-numpy replacements for the native ops
# --------------------------------------------------------------------------- #
def _knn_idx_nn(query, ref, K):
    """Batched GPU brute-force kNN. query (B,N,D), ref (B,M,D) -> idx (B,N,K),
    nn (B,N,K,D).  D is 3 for spatial kNN (patch / Langevin) and the feature dim
    for the dynamic edge-conv graph.
    """
    B, N, D = query.shape
    M = ref.shape[1]
    q2 = (query ** 2).sum(-1)             # (B, N)
    r2 = (ref ** 2).sum(-1)               # (B, M)
    dist = q2.unsqueeze(2) + r2.unsqueeze(1) - 2 * torch.bmm(query, ref.transpose(1, 2))
    _, idx = torch.topk(dist, K, dim=-1, largest=False)   # (B, N, K)
    nn = torch.gather(ref.unsqueeze(1).expand(B, N, M, D), 2,
                      idx.unsqueeze(-1).expand(B, N, K, D))
    return idx, nn


def _fps_numpy(pts: np.ndarray, num_pnts: int) -> np.ndarray:
    """Farthest-point sampling (starts at index 0, matching random_start=False)."""
    n = len(pts)
    num_pnts = min(num_pnts, n)
    idx = np.zeros(num_pnts, dtype=np.int64)
    dist = np.full(n, np.inf)
    for i in range(1, num_pnts):
        d = ((pts - pts[idx[i - 1]]) ** 2).sum(axis=1)
        dist = np.minimum(dist, d)
        idx[i] = int(np.argmax(dist))
    return idx


def farthest_point_sampling(pcls, num_pnts):
    """Batched FPS. pcls (B,N,3) -> (sampled (B,K,3), list of index tensors)."""
    B, N, _ = pcls.shape
    dev = pcls.device
    pts_np = pcls.detach().cpu().numpy()
    sampled, indices = [], []
    for b in range(B):
        i = _fps_numpy(pts_np[b], num_pnts)
        it = torch.from_numpy(i).to(dev)
        sampled.append(pcls[b:b + 1, it, :])
        indices.append(it)
    return torch.cat(sampled, dim=0), indices


# --------------------------------------------------------------------------- #
# model (architecture identical to the official repo)
# --------------------------------------------------------------------------- #
class FCLayer(Module):
    def __init__(self, in_features, out_features, bias=True, activation=None):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.activation = {
            None: nn.Identity(), "relu": nn.ReLU(), "elu": nn.ELU(alpha=1.0),
            "lrelu": nn.LeakyReLU(0.1),
        }[activation]

    def forward(self, x):
        return self.activation(self.linear(x))


class Aggregator(Module):
    def __init__(self, oper):
        super().__init__()
        assert oper in ("mean", "sum", "max")
        self.oper = oper

    def forward(self, x, dim=2):
        if self.oper == "mean":
            return x.mean(dim=dim)
        if self.oper == "sum":
            return x.sum(dim=dim)
        return x.max(dim=dim)[0]


def knn_group(x, idx):
    B, N, F = x.size()
    _, M, k = idx.size()
    x = x.unsqueeze(1).expand(B, M, N, F)
    idx = idx.unsqueeze(3).expand(B, M, k, F)
    return torch.gather(x, dim=2, index=idx)


class DenseEdgeConv(Module):
    def __init__(self, in_channels, num_fc_layers, growth_rate, knn=16, aggr="max",
                 activation="relu", relative_feat_only=False):
        super().__init__()
        self.in_channels = in_channels
        self.knn = knn
        self.num_fc_layers = num_fc_layers
        self.growth_rate = growth_rate
        self.relative_feat_only = relative_feat_only
        self.layer_first = FCLayer(
            3 * in_channels if not relative_feat_only else in_channels,
            growth_rate, activation=activation)
        self.layer_last = FCLayer(
            in_channels + (num_fc_layers - 1) * growth_rate, growth_rate, activation=None)
        self.layers = ModuleList([
            FCLayer(in_channels + i * growth_rate, growth_rate, activation=activation)
            for i in range(1, num_fc_layers - 1)])
        self.aggr = Aggregator(aggr)

    @property
    def out_channels(self):
        return self.in_channels + self.num_fc_layers * self.growth_rate

    def get_edge_feature(self, x, knn_idx):
        knn_feat = knn_group(x, knn_idx)
        x_tiled = x.unsqueeze(-2).expand_as(knn_feat)
        if self.relative_feat_only:
            return knn_feat - x_tiled
        return torch.cat([x_tiled, knn_feat, knn_feat - x_tiled], dim=3)

    def forward(self, x, pos):
        knn_idx, _ = _knn_idx_nn(pos, pos, self.knn + 1)
        knn_idx = knn_idx[:, :, 1:]  # drop self (offset=1) -> self.knn neighbours
        edge_feat = self.get_edge_feature(x, knn_idx)
        y = torch.cat([
            self.layer_first(edge_feat),
            x.unsqueeze(-2).repeat(1, 1, self.knn, 1),
        ], dim=-1)
        for layer in self.layers:
            y = torch.cat([layer(y), y], dim=-1)
        y = torch.cat([self.layer_last(y), y], dim=-1)
        return self.aggr(y, dim=-2)


class FeatureExtraction(Module):
    def __init__(self, in_channels=3, dynamic_graph=True, conv_channels=24,
                 num_convs=4, conv_num_fc_layers=3, conv_growth_rate=12,
                 conv_knn=16, conv_aggr="max", activation="relu"):
        super().__init__()
        self.in_channels = in_channels
        self.dynamic_graph = dynamic_graph
        self.num_convs = num_convs
        self.transforms = ModuleList()
        self.convs = ModuleList()
        for i in range(num_convs):
            if i == 0:
                trans = FCLayer(in_channels, conv_channels, activation=None)
                conv = DenseEdgeConv(conv_channels, conv_num_fc_layers, conv_growth_rate,
                                     knn=conv_knn, aggr=conv_aggr, activation=activation,
                                     relative_feat_only=True)
            else:
                trans = FCLayer(in_channels, conv_channels, activation=activation)
                conv = DenseEdgeConv(conv_channels, conv_num_fc_layers, conv_growth_rate,
                                     knn=conv_knn, aggr=conv_aggr, activation=activation,
                                     relative_feat_only=False)
            self.transforms.append(trans)
            self.convs.append(conv)
            in_channels = conv.out_channels

    @property
    def out_channels(self):
        return self.convs[-1].out_channels

    def forward(self, x):
        for i in range(self.num_convs):
            x = self.transforms[i](x)
            x = self.convs[i](x, x)
        return x


class ResnetBlockConv1d(nn.Module):
    def __init__(self, c_dim, size_in, size_h=None, size_out=None):
        super().__init__()
        size_h = size_h or size_in
        size_out = size_out or size_in
        self.size_in = size_in
        self.size_h = size_h
        self.size_out = size_out
        self.bn_0 = nn.BatchNorm1d(size_in)
        self.bn_1 = nn.BatchNorm1d(size_h)
        self.fc_0 = nn.Conv1d(size_in, size_h, 1)
        self.fc_1 = nn.Conv1d(size_h, size_out, 1)
        self.fc_c = nn.Conv1d(c_dim, size_out, 1)
        self.actvn = nn.ReLU()
        self.shortcut = None if size_in == size_out else nn.Conv1d(size_in, size_out, 1, bias=False)
        nn.init.zeros_(self.fc_1.weight)

    def forward(self, x, c):
        net = self.fc_0(self.actvn(self.bn_0(x)))
        dx = self.fc_1(self.actvn(self.bn_1(net)))
        x_s = x if self.shortcut is None else self.shortcut(x)
        return x_s + dx + self.fc_c(c)


class ScoreNet(nn.Module):
    def __init__(self, z_dim, dim, out_dim, hidden_size, num_blocks):
        super().__init__()
        self.z_dim = z_dim
        self.dim = dim
        self.out_dim = out_dim
        self.hidden_size = hidden_size
        self.num_blocks = num_blocks
        c_dim = z_dim + dim
        self.conv_p = nn.Conv1d(c_dim, hidden_size, 1)
        self.blocks = nn.ModuleList([ResnetBlockConv1d(c_dim, hidden_size) for _ in range(num_blocks)])
        self.bn_out = nn.BatchNorm1d(hidden_size)
        self.conv_out = nn.Conv1d(hidden_size, out_dim, 1)
        self.actvn_out = nn.ReLU()

    def forward(self, x, c):
        p = x.transpose(1, 2)
        _, _, num_points = p.size()
        c_expand = c.unsqueeze(2).expand(-1, -1, num_points)
        c_xyz = torch.cat([p, c_expand], dim=1)
        net = self.conv_p(c_xyz)
        for block in self.blocks:
            net = block(net, c_xyz)
        return self.conv_out(self.actvn_out(self.bn_out(net))).transpose(1, 2)


class DenoiseNet(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.frame_knn = args.frame_knn
        self.num_train_points = args.num_train_points
        self.num_clean_nbs = args.num_clean_nbs
        self.dsm_sigma = args.dsm_sigma
        self.feature_net = FeatureExtraction()
        self.score_net = ScoreNet(
            z_dim=self.feature_net.out_channels, dim=3, out_dim=3,
            hidden_size=args.score_net_hidden_dim, num_blocks=args.score_net_num_blocks)

    def denoise_langevin_dynamics(self, pcl_noisy, step_size, denoise_knn=4,
                                  step_decay=0.95, num_steps=30):
        B, N, d = pcl_noisy.size()
        with torch.no_grad():
            self.feature_net.eval()
            feat = self.feature_net(pcl_noisy)
            F = feat.size(-1)
            pcl_next = pcl_noisy.clone()
            for step in range(num_steps):
                nn_idx, frames = _knn_idx_nn(pcl_noisy, pcl_next, denoise_knn)
                frames_centered = frames - pcl_noisy.unsqueeze(2)
                nn_idx = nn_idx.view(B, -1)
                self.score_net.eval()
                grad_pred = self.score_net(
                    x=frames_centered.reshape(-1, denoise_knn, d),
                    c=feat.reshape(-1, F)).reshape(B, -1, d)
                acc_grads = torch.zeros_like(pcl_noisy)
                acc_grads.scatter_add_(dim=1, index=nn_idx.unsqueeze(-1).expand_as(grad_pred),
                                       src=grad_pred)
                s = step_size * (step_decay ** step)
                pcl_next = pcl_next + s * acc_grads
        return pcl_next, [pcl_noisy]


def patch_based_denoise(model, pcl_noisy, ld_step_size=0.2, ld_num_steps=30,
                        patch_size=1000, seed_k=3, denoise_knn=4, step_decay=0.95):
    N, d = pcl_noisy.size()
    pcl_noisy = pcl_noisy.unsqueeze(0)
    seed_pnts, _ = farthest_point_sampling(pcl_noisy, int(seed_k * N / patch_size))
    _, patches = _knn_idx_nn(seed_pnts, pcl_noisy, patch_size)
    patches = patches[0]
    with torch.no_grad():
        model.eval()
        patches_denoised, _ = model.denoise_langevin_dynamics(
            patches, step_size=ld_step_size, denoise_knn=denoise_knn,
            step_decay=step_decay, num_steps=ld_num_steps)
    pcl_denoised, _ = farthest_point_sampling(patches_denoised.view(1, -1, d), N)
    return pcl_denoised[0]


class ScoreDenoise:
    def __init__(self, ckpt_path: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.args = ck["args"]
        self.model = DenoiseNet(self.args).to(self.device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.ld_step_size = float(getattr(self.args, "ld_step_size", 0.2))

    def denoise(self, xyz: np.ndarray) -> np.ndarray:
        """xyz (N,3) float32 -> denoised (N,3) float32 (same coordinate frame)."""
        pcl = torch.from_numpy(np.asarray(xyz, dtype=np.float32)).to(self.device)
        p_max = pcl.max(dim=0, keepdim=True)[0]
        p_min = pcl.min(dim=0, keepdim=True)[0]
        center = (p_max + p_min) / 2
        pcl_c = pcl - center
        scale = (pcl_c ** 2).sum(dim=1, keepdim=True).sqrt().max(dim=0, keepdim=True)[0]
        pcl_n = pcl_c / scale
        denoised = patch_based_denoise(self.model, pcl_n, ld_step_size=self.ld_step_size)
        return (denoised * scale + center).cpu().numpy()
