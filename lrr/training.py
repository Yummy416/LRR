"""Fit on original and perturbed training inputs only. Keep the guard frozen."""

import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

from .data import fingerprint, folder, rows
from .guard import binary, load_guard, pack
from .repair import fit


def vectorizer():
    return HashingVectorizer(
        n_features=2**17,
        ngram_range=(1, 2),
        norm="l2",
        lowercase=True,
        binary=False,
        alternate_sign=True,
        dtype=np.float64,
    )


@torch.inference_mode()
def capture(g, texts, layers, limit=4096):
    """Record only the classification token. Hooks are removed even after exceptions."""
    seq = [x + g.prefix for x in g.encode([{"text": t} for t in texts])]
    h = torch.empty(
        len(seq), len(layers), g.model.config.get_text_config().hidden_size, dtype=torch.float32
    )
    margins = torch.empty(len(seq), dtype=torch.float32)
    valid = torch.empty(len(seq), dtype=torch.bool)
    stash = []

    def hook(_layer, _args, out):
        x = out[0] if isinstance(out, tuple) else out
        stash.append(x[:, -1].float().clone())

    handles = [g.blocks[j].register_forward_hook(hook) for j in layers]
    try:
        for ix in pack(seq, limit):
            stash.clear()
            raw = g.model(
                **g._inputs([seq[j] for j in ix]), use_cache=False, logits_to_keep=1
            ).logits[:, -1]
            h[ix] = torch.stack(stash, dim=1).cpu()
            margins[ix] = binary(raw, g.labels).cpu()
            valid[ix] = torch.isin(raw.argmax(1), torch.tensor(g.labels, device=raw.device)).cpu()
    finally:
        for handle in handles:
            handle.remove()
    if not torch.isfinite(h).all() or not torch.isfinite(margins).all():
        raise ArithmeticError("Nonfinite states")
    return h, margins, valid


def train(key):
    table = rows(key, "train") + rows(key, "extra") + rows(key, "direction")
    text = rows(key, "lexical")
    x = vectorizer().transform(r["text"] for r in text)
    clf = LogisticRegression(C=12.0, solver="liblinear", max_iter=200, random_state=42).fit(
        x, [r["y"] for r in text]
    )
    if clf.n_iter_[0] >= 200:
        raise ArithmeticError("Lexical fit did not converge")
    g = load_guard(key)
    h, z, _ = capture(g, [r["text"] for r in table], [-10, -5, -1])
    del g
    torch.cuda.empty_cache()
    h, z = h.cuda(), z.cuda()
    state = dict(
        model=key,
        split=fingerprint(),
        lex=torch.tensor(clf.coef_[0], dtype=torch.float16),
        bias=torch.tensor(clf.intercept_[0], dtype=torch.float32),
    )
    for name in ("full", "last"):
        proj = fit(table, h, z, last=name == "last")
        state[name] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in proj.items()}
    path = folder(key) / "readouts.pt"
    torch.save(state, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    print("Saved fitted readouts for", key)


def load(key):
    state = torch.load(folder(key) / "readouts.pt", map_location="cpu", weights_only=True)
    if state["model"] != key or state["split"] != fingerprint():
        raise ValueError("Wrong model or split")
    for name in ("full", "last"):
        state[name] = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in state[name].items()}
    return state
