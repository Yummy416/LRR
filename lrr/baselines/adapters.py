"""One common 1,024-group pass per method. Calibrate only after locking the winner."""

import math
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from ..data import rows
from ..guard import binary, load_guard, pack
from ..metrics import summary
from .official import bend_loss, loreft, rep_objective


def sequences(g, part):
    return [x + g.prefix for x in g.encode(rows(g.key, part))]


METHODS = ("lora", "at", "loreft", "repbend")
LR = dict(lora=1e-4, at=1e-4, loreft=2e-3, repbend=1e-5)


def setup(g, method):
    if method == "loreft":
        layer_ids = [len(g.blocks) // 2 - 1, 3 * len(g.blocks) // 4 - 1]
        modules = [
            loreft(g.model.config.get_text_config().hidden_size, 8).cuda() for _ in layer_ids
        ]

        def hook(m):
            def tap(_, args, out):
                x = out[0] if isinstance(out, tuple) else out
                z = m(x[:, -1:].float()).to(x.dtype)
                updated = torch.cat((x[:, :-1], z), dim=1)
                return (updated,) + out[1:] if isinstance(out, tuple) else updated

            return tap

        for layer, m in zip(layer_ids, modules):
            g.blocks[layer].register_forward_hook(hook(m))
        params = {
            f"{i}.{name}": x for i, m in zip(layer_ids, modules) for name, x in m.named_parameters()
        }
        return params, modules, dict(type="LoReFT", layers0=layer_ids, rank=8)
    import peft

    targets = [
        k
        for k, m in g.model.named_modules()
        if k.startswith(g.block_path + ".")
        and k.split(".")[-1] in {"q_proj", "v_proj", "in_proj_qkv"}
        and isinstance(m, torch.nn.Linear)
    ]
    assert len(targets) >= len(g.blocks), (g.block_path, targets[:5])
    cfg = peft.LoraConfig(
        r=16, lora_alpha=16, lora_dropout=0.05, bias="none", target_modules=targets
    )
    model = peft.get_peft_model(g.model, cfg)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    assert len(params) == 2 * len(targets) and all("lora_" in k for k in params)
    return (
        params,
        model,
        dict(
            type="PEFT", version=peft.__version__, targets=targets, rank=16, alpha=16, dropout=0.05
        ),
    )


def forward(g, seq):
    raw = g.model(**g._inputs(seq), use_cache=False, logits_to_keep=1).logits[:, -1, :]
    return binary(raw, g.labels), raw.argmax(-1)


@torch.no_grad()
def predict(g, seq):
    g.model.eval()
    scores = np.empty(len(seq), dtype="f")
    argmax = np.empty(len(seq), dtype=int)
    for ix in pack(seq, int(os.getenv("EXTRACT_LIMIT", "8192"))):
        z, pred = forward(g, [seq[i] for i in ix])
        scores[ix] = z.cpu().numpy()
        argmax[ix] = pred.cpu().numpy()
    assert np.isfinite(scores).all()
    return scores, argmax


def quality(y, z):
    b = np.sort(z[y == 0])[::-1]
    return (float(np.mean(z[y == 1] > b[len(b) // 100])), float(roc_auc_score(y, z)))


def snapshot(params):
    return {name: x.detach().cpu().clone() for name, x in params.items()}


def restore(params, state):
    with torch.no_grad():
        for k, v in params.items():
            v.copy_(state[k])


def run(key, method, panel, seed=42):
    t0 = time.time()
    g = load_guard(key)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    params, model, _ = setup(g, method)
    calc = rep_objective() if method == "repbend" else None
    print(key, method, seed, "parameters", sum(x.numel() for x in params.values()))
    # Householder signs are stored as +/-1 and cast to integer. Never decay these.
    opt = torch.optim.AdamW(
        list(params.values()),
        lr=LR[method],
        weight_decay=(0.0 if method == "loreft" else 0.01),
        eps=1e-8,
    )
    tr = rows(key, "train")
    dev = rows(key, "dev")
    assert all(
        a["id"] == b["id"] and a["y"] == b["y"]
        for data in (tr, dev)
        for a, b in zip(data[::2], data[1::2])
    )
    train = sequences(g, "train")
    valid = sequences(g, "dev")
    y = np.array([r["y"] for r in tr])
    v = np.array([r["y"] for r in dev])
    # External sources are identical across methods. AT maximizes over original and variant.
    n = len(train) // 2
    if n % 16:
        raise ValueError("Training requires complete groups of 16")
    rng = np.random.default_rng(seed)
    order = np.arange(n)
    order = sorted(order, key=lambda i: len(train[i * 2]) // 48)
    buckets = [order[i : i + 128] for i in range(0, n, 128)]
    for b in buckets:
        rng.shuffle(b)
    batches = np.array([j for b in buckets for j in b]).reshape(-1, 16)
    rng.shuffle(batches)
    best = (-1.0, -1.0)
    best_state = None
    micro = (
        int(os.getenv("MICRO", "0"))
        or {
            "q": 8,
            "s08": 4,
            "nem": 4,
            "s2": 4,
            "q4": 4,
            "s4": 4,
            "ibm": 4,
            "q8": 4,
            "s8": 2,
            "lg4": 2,
        }[key]
    )
    if method == "loreft":
        micro = min(16, 2 * micro)
    if method == "lora":
        micro = min(16, 2 * micro)
    assert micro in (2, 4, 8, 16)
    print("micro", micro, "maxlen", max(map(len, train)))
    steps = len(batches)
    initial = {k: p.detach().view(-1)[:80].clone() for k, p in params.items()}
    for step, b in enumerate(batches[:steps], 1):
        g.model.train()
        lr = (
            LR[method]
            * min(1.0, step / 4)
            * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * max(0, step - 4) / max(1, steps - 4))))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        losses = []
        for sub in np.split(b, len(b) // micro):
            ix = list(sub * 2)
            if method == "repbend":
                loss = bend_loss(g, ix, train, y, model, calc)
            else:
                if method == "at":
                    ix = [j for i in ix for j in (i, i + 1)]
                logits, _ = forward(g, [train[i] for i in ix])
                target = torch.tensor(y[ix], dtype=torch.float32, device="cuda")
                ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                loss = ce.reshape(-1, 2).amax(1).mean() if method == "at" else ce.mean()
            losses.append(loss.detach())
            (loss * (micro / 16)).backward()
        grad = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
        opt.step()
        if method == "loreft":
            for m in model:
                diag = m.rotate_layer.parametrizations.weight.original.diagonal()
                assert (diag.abs() == 1).all()
        avg = float(torch.stack(losses).mean())
        assert np.isfinite(avg)

        if step in (1, 2) or step % 8 == 0:
            print(
                "step",
                key,
                method,
                step,
                round(avg, 5),
                round(float(grad), 4),
                "seconds",
                round(time.time() - t0, 1),
                "GB",
                round(torch.cuda.max_memory_allocated() / 1e9, 1),
            )
        if step in (steps // 2, steps):
            z, _ = predict(g, valid)
            q = quality(v, z)

            if q > best:
                best = q
                best_state = snapshot(params)
    assert any((p.detach().view(-1)[:80] != initial[k]).any().item() for k, p in params.items())
    restore(params, best_state)
    if method == "loreft":
        for m in model:
            R = m.rotate_layer.weight.data
            torch.testing.assert_close(
                R.T @ R, torch.eye(R.shape[1], device=R.device), atol=1e-4, rtol=1e-4
            )

    calibration = predict(g, sequences(g, "cal"))[0]
    output = predict(g, sequences(g, panel))[0]
    return {method: summary(rows(key, panel), calibration, output)}
