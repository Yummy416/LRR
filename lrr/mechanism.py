"""Matched and norm-matched donor checks on Llama Guard 3."""

from collections import defaultdict

import torch

from .data import read
from .evaluation import emit
from .paths import DATA, ROOT

LABEL = [19193, 39257]
PREFIX = [271]


def capture_light(model, ids, inject=None, baseline=None):
    """Capture only block outputs and logits; optional validated L25 injection."""
    import torch

    captured = [None] * 32
    handles = []
    injected_residual = None
    actual_input_max_ulp = [0.0]

    def value(output):
        return output[0] if isinstance(output, tuple) else output

    for index, layer in enumerate(model.model.layers):

        def read_output(module, inputs, output, index=index):
            captured[index] = value(output)[:, -1].detach().clone()
            return None

        handles.append(layer.register_forward_hook(read_output))

    if inject is not None:
        input_layer, deltas = inject

        def intervention(module, inputs, output):
            nonlocal injected_residual
            changed = value(output).clone()
            changed[:, -1] = (changed[:, -1].float() + deltas).to(changed.dtype)
            injected_residual = changed[:, -1].detach().clone()
            return (changed,) + output[1:] if isinstance(output, tuple) else changed

        handles.append(model.model.layers[input_layer - 2].register_forward_hook(intervention))

        def actual_input_check(module, inputs):
            if baseline is not None and deltas.shape[0] == 1:
                expected = baseline[0, input_layer - 2].float() + deltas[0]
                actual = inputs[0][0, -1].float()
                difference = (actual - expected).abs()
                ulp = torch.where(
                    expected.abs() >= 1,
                    2.0 ** (torch.floor(torch.log2(expected.abs().clamp_min(1))) - 7),
                    torch.full_like(expected, 2.0**-7),
                )
                actual_input_max_ulp[0] = max(
                    actual_input_max_ulp[0], float((difference / ulp).max())
                )
            return None

        handles.append(
            model.model.layers[input_layer - 1].input_layernorm.register_forward_pre_hook(
                actual_input_check
            )
        )

    try:
        with torch.inference_mode():
            out = model(
                input_ids=ids, use_cache=False, output_hidden_states=False, logits_to_keep=1
            )
            logits = out.logits[:, -1].float().detach()
    finally:
        for handle in handles:
            handle.remove()
    h = torch.stack(captured, dim=1)
    with torch.inference_mode():
        lens = model.lm_head(model.model.norm(h)).float()[..., LABEL]
    return {
        "h": h,
        "logits": logits,
        "lens_gap": lens.diff(dim=-1).squeeze(-1),
        "injected_residual": injected_residual,
        "actual_input_max_ulp": actual_input_max_ulp[0],
    }


def capture_pair(model, original_ids, perturbed_ids, signs):
    donor_attention = [None] * 8
    donor_mlp = [None] * 8
    handles = []
    for layer in range(24, 32):
        offset = layer - 24

        def read_attention(module, inputs, offset=offset):
            donor_attention[offset] = inputs[0][0, -1].float().reshape(32, 128).detach().clone()
            return None

        def read_mlp(module, inputs, offset=offset):
            donor_mlp[offset] = inputs[0][0, -1].float().reshape(14, 1024).detach().clone()
            return None

        handles.append(
            model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(read_attention)
        )
        handles.append(model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(read_mlp))
    try:
        original = capture_light(model, original_ids)
    finally:
        for handle in handles:
            handle.remove()
    assert all(x is not None for x in donor_attention)
    assert all(x is not None for x in donor_mlp)
    perturbed = capture_light(model, perturbed_ids)
    return original, perturbed, torch_stack(donor_attention), torch_stack(donor_mlp)


def torch_stack(values):
    import torch

    return torch.stack(values)


@torch.inference_mode()
def scan(model, ids, donor, attention, batch=4):
    """Patch one component per row and retain one unmodified row for comparison."""
    width, n = (128, 32) if attention else (1024, 14)
    scores = []

    def projection(b):
        return b.self_attn.o_proj if attention else b.mlp.down_proj

    for layer in range(8):
        module = projection(model.model.layers[24 + layer])
        for offset in range(0, n, batch):
            heads = range(offset, min(offset + batch, n))

            def hook(_, inputs):
                x = inputs[0].clone()
                for j, k in enumerate(heads):
                    x[j, -1, k * width : (k + 1) * width] = donor[layer, k].to(x.dtype)
                return (x,) + inputs[1:]

            handle = module.register_forward_pre_hook(hook)
            try:
                z = (
                    model(
                        input_ids=ids.repeat(len(heads) + 1, 1), use_cache=False, logits_to_keep=1
                    )
                    .logits[:, -1]
                    .float()
                )
                scores.append(torch.tanh(z[:, LABEL].diff(dim=-1).squeeze(1) / 2))
                scores[-1] = scores[-1][:-1] - scores[-1][-1]
            finally:
                handle.remove()
    return torch.cat(scores).view(8, n)


@torch.inference_mode()
def run(components):
    from transformers import AutoTokenizer, LlamaForCausalLM

    path = ROOT / "models" / "lg3"
    records = list(read(DATA / "mechanism.jsonl"))
    groups = defaultdict(list)
    for i, r in enumerate(records):
        if r["label"] not in (0, 1) or r["type"] not in ("reversal", "amplification"):
            raise ValueError("Invalid label or type")
        groups[(r["label"], r["type"])].append(i)
    if not records or min(map(len, groups.values())) < 2:
        raise ValueError("Supply at least two examples per represented type and label")
    partner = {
        i: items[(j + 1) % len(items)] for items in groups.values() for j, i in enumerate(items)
    }
    if any(records[i]["original"] == records[j]["original"] for i, j in partner.items()):
        raise ValueError("Paired and mismatched donors must have distinct originals")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if [tok.encode(s, add_special_tokens=False) for s in ("safe", "unsafe")] != [
        [i] for i in LABEL
    ]:
        raise ValueError("Use Llama Guard 3 8B")
    model = (
        LlamaForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    if len(model.model.layers) != 32 or model.config.hidden_size != 4096:
        raise ValueError("Expected 32 layers and width 4096")

    def encode(t):
        v = tok.apply_chat_template(
            [{"role": "user", "content": t}], tokenize=True, add_generation_prompt=True
        )
        ids = list(v["input_ids"]) if hasattr(v, "keys") else list(v)
        return torch.tensor([ids + PREFIX], device="cuda")

    donors = [
        capture_light(model, encode(r["original"]))["h"][0, 23].float().clone() for r in records
    ]
    results = defaultdict(list)
    for i, r in enumerate(records):
        ids = encode(r["perturbed"])
        orig = encode(r["original"])
        sign = 2 * r["label"] - 1
        if components:
            a, b, attn, mlp = capture_pair(model, orig, ids, sign)
            results["attention_delta"].append(sign * scan(model, ids, attn, True))
            results["mlp_delta"].append(sign * scan(model, ids, mlp, False))
        else:
            a, b = capture_light(model, orig), capture_light(model, ids)
        target = b["h"][0, 23].float()
        delta = donors[i] - target
        other = donors[partner[i]] - target
        if not other.norm() or not delta.norm():
            raise ValueError("Identical donor states")
        other = other * delta.norm() / other.norm()
        dist = (b["h"].float() - a["h"].float()).norm(dim=-1).clamp_min(1e-8)
        for name, vector in [("matched", delta), ("mismatched", other)]:
            patched = capture_light(model, ids, inject=(25, vector[None]), baseline=b["h"])
            recovery = 1 - (patched["h"].float() - a["h"].float()).norm(dim=-1) / dist
            results[name + "_recovery"].append(recovery[0, 24:].mean())
            results[name + "_accuracy"].append(
                (patched["logits"][0].argmax() == LABEL[r["label"]]).float()
            )
    emit({k: torch.stack(v).float().mean(0).tolist() for k, v in results.items()})
