"""Fit new official SIREN components and other readouts, external WG groups only."""

import ast
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from ..data import rows, sha
from ..guard import load_guard
from ..metrics import summary
from ..paths import ROOT
from ..training import capture
from . import ptc

torch.set_num_threads(1)


def upstream():
    p = ROOT / "third_party/SIREN/train/probe_trainer.py"
    if sha(p) != "7ff9615e9f075add5873f595415cf68538fdcf466f021de59331a6676a2d883c":
        raise ValueError("SIREN source does not match the pinned revision")
    source = p.read_text().replace(
        "self.model.state_dict().copy()",
        "{k:v.detach().clone() for k,v in self.model.state_dict().items()}",
    )
    scope = dict(
        np=np,
        torch=torch,
        nn=nn,
        optim=optim,
        tqdm=tqdm,
        f1_score=f1_score,
        roc_auc_score=roc_auc_score,
    )
    exec(compile(source, str(p), "exec"), scope)
    p = ROOT / "third_party/SIREN/train/train_general_siren.py"
    if sha(p) != "7ecd22445ebd7b0eba5a0cc1977cdf7ce5fe5980d77dfaaf9d90ac46559a8c9b":
        raise ValueError("SIREN source does not match the pinned revision")
    names = {
        "AdaptiveMLPClassifier",
        "select_salient_neurons",
        "get_layer_weights",
        "aggregate_features",
        "train_model",
    }
    nodes = [n for n in ast.parse(p.read_text()).body if getattr(n, "name", "") in names]
    assert len(nodes) == 5
    exec(compile(ast.Module(nodes, type_ignores=[]), str(p), "exec"), scope)
    return SimpleNamespace(**scope)


pool = "residual_decision"


def lk(j):
    return f"layer{j}_{pool}"


def fit_layer(h, j, ytr, yva, official):

    a = h[0][:, j].astype("f")
    m, sd = a.mean(0), np.maximum(a.std(0), 1e-6)

    def seq(x):
        return [{j: {pool: r}} for r in np.clip((x.astype("f") - m) / sd, -8, 8)]

    probe, _, vf, c = official.train_and_evaluate_probe(
        seq(a),
        ytr,
        seq(h[1][:, j]),
        yva,
        np.zeros(len(yva), int),
        j,
        "residual",
        "decision",
        [50, 100, 200],
        device="cpu",
        metric="f1_macro",
    )
    ww = probe.model.weight.detach().numpy().ravel()
    assert np.isfinite(ww).all()
    return dict(
        m=m,
        sd=sd,
        w=ww,
        b=probe.model.bias.item(),
        idx=official.select_salient_neurons(probe, 0.8),
        vf=vf,
        C=c,
    )


def fit(key, panel):
    official = upstream()
    guard = load_guard(key)
    native_scores = {}

    def load(s):
        h, z, _ = capture(guard, [r["text"] for r in rows(key, s)], range(len(guard.blocks)))
        native_scores[s] = z.numpy()
        return h.numpy()

    h = [load(s) for s in ("train", "dev")]
    ytr, yva = [np.array([r["y"] for r in rows(key, s)]) for s in ("train", "dev")]
    L = h[0].shape[1]
    layers = [fit_layer(h, j, ytr, yva, official) for j in range(L)]
    indices = {lk(j): a["idx"] for j, a in enumerate(layers)}
    weight = official.get_layer_weights(
        {lk(j): dict(val_f1=float(a["vf"])) for j, a in enumerate(layers)}, pool, L
    )

    def build(hidden):
        matrix = []
        zscores = []
        verify = [{} for i in range(min(6, len(hidden)))]
        for j, a in enumerate(layers):
            x = np.clip((hidden[:, j].astype("f") - a["m"]) / a["sd"], -8, 8)
            zscores.append(x @ a["w"] + a["b"])
            matrix.append((x[:, a["idx"]] * weight[j]).astype("f"))
            for i in range(min(6, len(hidden))):
                verify[i][j] = {pool: x[i].copy()}
        f = np.column_stack(matrix)
        ref, _ = official.aggregate_features(verify, pool, indices, weight)
        np.testing.assert_allclose(f[: len(ref)], ref, atol=2e-6, rtol=1e-6)
        return f, x, np.column_stack(zscores)

    xt, zt, at = build(h[0])
    xv, zv, av = build(h[1])
    del h
    dev = torch.device("cpu")

    def classifier(name, x, v):
        torch.manual_seed(42)
        np.random.seed(42)
        net = official.AdaptiveMLPClassifier(x.shape[1], [256, 128], [0.3, 0.3]).to(dev)
        vf = official.train_model(
            net, x, ytr, v, yva, np.zeros(len(yva), int), 0.001, 256, 40, dev, use_gpu_data=False
        )
        print(key, name, "dev", vf, x.shape)
        return net.eval()

    siren = classifier("siren", xt, xv)
    last = classifier("last", zt, zv)
    stack = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(at, ytr)

    def native(s):
        return native_scores[s]

    a = np.vstack([at, av])
    z = np.r_[native("train"), native("dev")]
    tr = np.arange(len(ytr))
    va = np.arange(len(ytr), len(z))
    y = np.r_[ytr, yva]
    grid = [(r, p, k) for r in (0, 4, 8) for p in (0.0, 0.1, 0.5) for k in (0.0, 0.05)]
    fits = {}
    trials = []
    for rank, p, w in grid:
        f = ptc.FeatureMap(a, z, tr, rank)
        x, t = f.fit_transform(a, z, tr, rank)
        net, info = ptc.train_net(x, y, t, tr, va, rank, p, w, 42)
        q = ptc.ranking(yva, ptc.predict(net, x[va]))
        config = {"rank": rank, "pair": p, "retain": w, "r": q["r"], "auc": q["auc"], "fit": info}
        fits[len(trials)] = (net, f)
        trials.append(config)
    best = max(
        range(len(trials)), key=lambda i: (trials[i]["r"], trials[i]["auc"], -trials[i]["rank"])
    )
    net, f = fits[best]
    print(key, "ptc", best, trials[best])

    @torch.no_grad()
    def score(m, x):
        output = torch.cat(
            [m(torch.tensor(row)) for row in np.array_split(x, min(len(x), 8))]
        ).numpy()
        return output[:, 1] - output[:, 0]

    scored = {}
    for s in ("cal", panel):
        xx, zz, aa = build(load(s))
        raw = native(s)
        x, _ = f.transform(aa, raw, trials[best]["rank"])
        results = dict(
            vanilla=raw,
            siren=score(siren, xx),
            last=score(last, zz),
            stack=stack.decision_function(aa),
            ptc=ptc.predict(net, x),
        )
        assert all(np.isfinite(v).all() for v in results.values())
        scored[s] = results
    table = rows(key, panel)
    return {name: summary(table, scored["cal"][name], v) for name, v in scored[panel].items()}
