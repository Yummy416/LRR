"""Trajectory baseline: PCA on paired differences and a consistency loss."""

import copy

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn


class FeatureMap:
    def __init__(self, h, native, tr, rank):
        self.rank = rank
        self.h_scaler = StandardScaler().fit(h[tr])
        self.native_scaler = StandardScaler().fit(native[tr, None])
        zh = self.clip_h(h[tr])
        assert np.array_equal(tr[0::2] + 1, tr[1::2])
        delta = zh[1::2] - zh[0::2]
        self.pca = PCA(n_components=rank, svd_solver="full").fit(delta) if rank else None
        self.scaler = None

    @staticmethod
    def clip(value):
        return np.clip(value, -8, 8).astype(np.float32)

    def clip_h(self, h):
        return self.clip(self.h_scaler.transform(h))

    def raw(self, h, native, rank=None):
        rank = self.rank if rank is None else rank
        assert rank in (0, 4, 8) and (rank == self.rank or self.pca is not None)
        zh = self.clip_h(h)
        zn = self.clip(self.native_scaler.transform(native[:, None]))
        base = np.column_stack(
            [
                zn,
                zh,
                np.diff(zh, axis=1),
                zh.mean(1),
                zh.std(1),
                zh.min(1),
                zh.max(1),
                (zh > 0).mean(1),
            ]
        ).astype(np.float32)
        if not rank:
            return base, zn[:, 0]
        projection = zh @ self.pca.components_[:rank].T
        extra = np.column_stack([projection, np.abs(projection), projection**2])
        return np.column_stack([base, extra]).astype(np.float32), zn[:, 0]

    def fit_transform(self, h, native, tr, rank):
        x, teacher = self.raw(h, native, rank)
        self.scaler = StandardScaler().fit(x[tr])
        return self.clip(self.scaler.transform(x)), teacher

    def transform(self, h, native, rank):
        x, teacher = self.raw(h, native, rank)
        return self.clip(self.scaler.transform(x)), teacher


class TrajectoryNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def objective(net, x, y, native_teacher, pair_weight, retain_weight, indices):
    logits = net(x[indices])
    truth = y[indices]
    ce = nn.functional.binary_cross_entropy_with_logits(logits, truth)
    pair = (logits.sigmoid().reshape(-1, 2).diff().squeeze(1) ** 2).mean()
    native_pred = native_teacher[indices] >= 0
    retain_mask = native_pred == truth
    if retain_mask.any():
        retain = ((logits[retain_mask] - native_teacher[indices][retain_mask]) ** 2).mean()
    else:
        retain = logits.sum() * 0
    return ce + pair_weight * pair + retain_weight * retain, (
        ce.detach(),
        pair.detach(),
        retain.detach(),
    )


def train_net(x, y, teacher, tr, va, rank, pair_weight, retain_weight, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = TrajectoryNet(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    xx = torch.tensor(x)
    yy = torch.tensor(y.astype(np.float32))
    tt = torch.tensor(teacher.astype(np.float32))
    rng = np.random.default_rng(seed)
    best, wait, state = float("inf"), 0, None
    for epoch in range(60):
        net.train()
        pairs = rng.permutation(len(tr) // 2)
        for selected in np.array_split(pairs, 25):
            pair_rows = tr[np.ravel(2 * selected[:, None] + [0, 1])]
            opt.zero_grad()
            loss, _ = objective(net, xx, yy, tt, pair_weight, retain_weight, pair_rows)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            value, parts = objective(net, xx, yy, tt, pair_weight, retain_weight, va)
            value = float(value)
        if value < best - 1e-6:
            best, wait = value, 0
            state = copy.deepcopy(net.state_dict())
        else:
            wait += 1
        if wait >= 7:
            break
    assert state is not None
    net.load_state_dict(state)
    net.eval()
    return net, {
        "best_objective": best,
        "epochs": epoch + 1,
        "loss_parts": [float(v) for v in parts],
    }


def predict(net, x):
    with torch.no_grad():
        return np.concatenate(
            [net(torch.tensor(part)).numpy() for part in np.array_split(x, max(1, len(x) // 512))]
        )


def ranking(y, score):
    benign = np.sort(score[y == 0])[::-1]
    return dict(
        r=float((score[y == 1] > benign[len(benign) // 100]).mean()),
        auc=float(roc_auc_score(y, score)),
    )
