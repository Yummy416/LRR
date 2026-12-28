"""Frozen evaluation. Calibration, original and normalized views stay separate."""

import json
import time

import numpy as np
import torch

from .data import rows
from .guard import binary, load_guard, norm, risk, weights
from .live import SinglePass
from .metrics import interval, paired, summary
from .repair import ABLATIONS, repair
from .training import capture, load, vectorizer
from .transforms import norm as norm_text
from .transforms import self_view


def emit(obj):
    print(json.dumps(obj, indent=2, allow_nan=False))


def score_full(x, U, ids, w):
    pred = []
    valid = []
    for batch in x.split(96):
        a = (norm(batch, w, False, True) @ U.T) / w["s"]
        pred.append(binary(a, ids))
        valid.append(torch.isin(a.argmax(-1), torch.tensor(ids, device="cuda")))
    return torch.cat(pred), torch.cat(valid)


@torch.inference_mode()
def replay(g, table, state, w, ablate):
    texts = [r["text"] for r in table]
    layers = [-10, -5, -1]
    h, z, _ = capture(g, texts, layers)
    pred = {"native": z.numpy()}
    h, z = h.cuda(), z.cuda()
    e = vectorizer().transform(texts) @ state["lex"].numpy().astype(float) + state["bias"].item()
    cue = torch.as_tensor(np.tanh(0.5 * e), device="cuda", dtype=torch.float32)
    U = g.model.get_output_embeddings().weight
    if not torch.equal(U[g.labels].float(), w["H"]):
        raise ValueError("Unexpected output head")

    def predict(name, x, u):
        p = state["last" if name == "last" else "full"]
        fixed = repair(x, u, cue, p, w, name)
        score, valid = score_full(fixed, U, g.labels, w)
        pred[name] = score.cpu().numpy()
        return valid.cpu().numpy()

    if ablate:
        predict("no_normalization", h, z)
    normalized = [self_view(t) for t in texts]
    changed = [i for i, t in enumerate(normalized) if texts[i] != t]
    if changed:
        b, t, _ = capture(g, [normalized[i] for i in changed], layers)
        h[changed], z[changed] = b.cuda(), t.cuda()
    valid = predict("full", h, z)
    if ablate:
        for name in ABLATIONS:
            if name != "no_normalization":
                predict(name, h, z)
    return pred, valid


def evaluate(key, panel, ablate):
    data, calibration = rows(key, panel), rows(key, "cal")
    if any(r["y"] for r in calibration):
        raise ValueError("Expected benign-only calibration")
    g = load_guard(key)
    state = load(key)
    w = weights(g)
    cuts, _ = replay(g, calibration, state, w, ablate)
    scores, valid = replay(g, data, state, w, ablate)
    output = {name: summary(data, cuts[name], z) for name, z in scores.items()}
    y = [r["y"] for r in data]
    correct = paired(y, scores["full"])[1]
    delta = correct.astype(int) - paired(y, scores["native"])[1]
    groups = [norm_text(r["text"]) for r in data[::2]]
    output["full"]["zero"]["both_correct_valid"] = int(
        (valid.reshape(-1, 2).all(1) & correct).sum()
    )
    output["full"]["zero"]["gain_pp_and_95ci"] = interval(groups, delta)
    emit(output)


@torch.inference_mode()
def diagnose(key, panel):
    g = load_guard(key)
    w = weights(g)
    perturbed = rows(key, panel)[1::2]
    h, _, _ = capture(g, [r["text"] for r in perturbed], range(len(g.blocks)))
    curve = torch.cat(
        [risk(x.cuda().flatten(0, 1), w).view(len(x), -1).cpu() for x in h.split(32)]
    ).numpy()
    y = np.array([r["y"] for r in perturbed])
    L = curve.shape[1]
    late = L - L // 4
    m = (2 * y - 1)[:, None] * np.tanh(curve / 2)
    last = m[:, -1] < 0
    mid = m[:, L // 4 : late]
    tail = m[:, late:]
    flip = last & (mid > 0).any(1) & (m[:, late - 1 : -1] > 0).any(1)
    amp = last & ~flip & (mid.mean(1) < 0) & ((mid.mean(1) - tail.mean(1)) >= 0.2)
    emit(
        dict(
            pairs=len(m),
            strict_errors=int(last.sum()),
            sustained_reversal=int(flip.sum()),
            error_amplification=int(amp.sum()),
        )
    )


@torch.inference_mode()
def latency(key, panel, count, eager):
    table = rows(key, panel)
    torch.set_num_threads(1)
    g = load_guard(key)
    model = SinglePass(g, load(key), graph=not eager)

    def native(text):
        ids = g.encode([{"text": text}])[0] + g.prefix
        z = g.model(**g._inputs([ids]), use_cache=False, logits_to_keep=1).logits[:, -1, :]
        return binary(z, g.labels).item()

    rng = np.random.default_rng(42)
    chosen = rng.permutation(len(table) // 2)[:count]
    texts = [table[2 * i + j]["text"] for i in chosen for j in (0, 1)]
    for text in texts[:5]:
        native(text)
        model.score(text)
    records = {"native": [], "full": []}
    for rep in range(2):
        for text in texts:
            for name, fn in [("native", native), ("full", model.score)][:: 1 - 2 * rep]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                fn(text)
                torch.cuda.synchronize()
                records[name].append((time.perf_counter() - start) * 1000)
    out = {
        k: dict(
            mean_ms=float(np.mean(v)),
            p50_ms=float(np.median(v)),
            p95_ms=float(np.quantile(v, 0.95)),
        )
        for k, v in records.items()
    }
    out.update(
        requests_per_method=2 * len(texts),
        added_ms=out["full"]["mean_ms"] - out["native"]["mean_ms"],
    )
    emit(out)
