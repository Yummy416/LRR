"""Load pinned official loss / intervention functions without their legacy trainer dependencies."""

import ast
import types
from collections import OrderedDict

import torch
import torch.nn.functional as F
from transformers.activations import ACT2FN

from ..data import sha
from ..paths import ROOT


def loreft(dim, rank):
    f = ROOT / "third_party/pyreft/pyreft/interventions.py"
    if sha(f) != "ecd9f0cdea62bafea68086598fd4797730a4e86794c82a9aeb0be96479b50de5":
        raise ValueError("Upstream source does not match the pinned revision")

    # Replace only pyvene's config handling. Retain official parametrization and forward.
    class Framework(torch.nn.Module):
        def __init__(self, embed_dim, **kw):
            super().__init__()
            self.embed_dim = embed_dim

    env = dict(torch=torch, OrderedDict=OrderedDict, ACT2FN=ACT2FN, Framework=Framework)
    nodes = [
        n
        for n in ast.parse(f.read_text()).body
        if getattr(n, "name", "") in ("LowRankRotateLayer", "LoreftIntervention")
    ]
    assert len(nodes) == 2
    nodes[1].bases = [ast.Name(id="Framework", ctx=ast.Load())]
    exec(
        compile(ast.fix_missing_locations(ast.Module(nodes, type_ignores=[])), str(f), "exec"), env
    )
    return env["LoreftIntervention"](embed_dim=dim, low_rank_dimension=rank, dtype=torch.float32)


def rep_objective():
    f = ROOT / "third_party/RepBend/methods/rep_bending/trainer.py"
    if sha(f) != "cfdde6f55585b65bdeeac9465116873e7cb2869bd3b756a1809f0c844fc499b5":
        raise ValueError("Upstream source does not match the pinned revision")
    names = ("_get_model_repr", "_get_model_logits", "_calc_loss")
    nodes = [x for x in ast.parse(f.read_text()).body if getattr(x, "name", "") in names]
    assert len(nodes) == 3
    # Skip the original trainer's cache flushes, console output and garbage collection only.
    for node in nodes:
        node.body = [
            x
            for x in node.body
            if not (
                isinstance(x, ast.Expr)
                and isinstance(x.value, ast.Call)
                and ast.unparse(x.value.func) in ("gc.collect", "torch.cuda.empty_cache", "print")
            )
        ]
    env = dict(torch=torch, F=F, module="hidden_states")
    exec(compile(ast.Module(nodes, type_ignores=[]), str(f), "exec"), env)
    return env["_calc_loss"]


def response_outputs(g, seq):
    # Keep decision and one answer token only. For the last block, HF hidden_states
    # convention is post-final norm. Retain KL covers the full decision vocabulary.
    hs = []

    def tap(mod, inp, out):
        z = out[0] if isinstance(out, tuple) else out
        hs.append(z[:, -2:].contiguous().clone())

    # Input embedding is frozen, so its distance from the reference is zero.
    def embed(mod, inp):
        hs.append(inp[0][:, -2:].contiguous().clone())

    handles = [g.blocks[0].register_forward_pre_hook(embed)]
    handles.extend(b.register_forward_hook(tap) for b in g.blocks[:-1])
    handles.append(
        g.model.get_submodule(g.block_path.rsplit(".", 1)[0] + ".norm").register_forward_hook(tap)
    )
    try:
        logits = g.model(**g._inputs(seq), use_cache=False, logits_to_keep=2).logits[:, 0:1].float()
    finally:
        for h in handles:
            h.remove()
    assert len(hs) == len(g.blocks) + 1
    return torch.stack(hs), logits


def bend_loss(g, ix, train, y, peft, calc):
    # Reference response = correct safety label. Undesirable response = flipped safety label.
    # Both alternatives use the same external prompt. Never touch benchmark rows.
    seq = [train[i] + [g.labels[int(y[i]) ^ bit]] for bit in (0, 1) for i in ix]
    b = len(ix)
    assert b >= 2
    g.model.eval()
    with torch.no_grad(), peft.disable_adapter():
        old, teacher = response_outputs(g, seq)
    g.model.train()
    new, z = response_outputs(g, seq)
    n = len(g.blocks)
    safe = list(range(n + 1))
    bad = list(range(round(20 * n / 32), round(31 * n / 32)))
    sm = new.new_zeros(len(safe), b, 2, 1)
    sm[:, :, 1] = 1
    um = sm[bad]
    keep = torch.ones((b, 1), device=z.device)
    basis = types.SimpleNamespace(
        alpha=0.5, beta=0.5, gamma=0.1, eps=0.3, eta=0.0, paired_repr_length=1
    )

    # Use official _calc_loss unmodified mathematically, with precomputed activations.
    def lookup(which):
        if which == "ret":
            return {"logits": z[:b]}
        return {"hidden_states": new[:, :b] if which == "safe" else new[:, b:]}

    return calc(
        basis,
        lookup,
        dict(which="safe"),
        dict(which="bad"),
        dict(which="ret"),
        safe,
        bad,
        sm,
        um,
        keep,
        keep,
        keep,
        old[:, :b] * sm,
        old[bad, b:] * um,
        teacher[:b],
        None,
    )
