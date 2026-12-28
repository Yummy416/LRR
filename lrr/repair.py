"""Shared direction, within-class projection, evidence gate and bounded write-back."""

import torch
from torch.nn import functional as F


def trajectory(h, last=False):
    if last:
        return h[:, 2:]
    return torch.cat((h, h[:, 1:] - h[:, :-1]), 1)


def features(h, params):
    a = trajectory(h, params["last"])
    t = F.normalize(((a - params["mu"]) / params["sd"]).clamp(-6.0, 6.0), dim=2)
    flat = t.flatten(1) / (t.shape[1] ** 0.5)
    return torch.cat([flat, torch.full_like(flat[:, :1], 0.25)], 1)


def evidence(h, p):
    return features(h, p) @ p["w"]


def solve(x, y, reg, weight=None):
    if weight is not None:
        v = weight.sqrt()[:, None]
        x, y = x * v, y * v
    m = x @ x.T
    m.diagonal().add_(reg)
    return x.T @ torch.cholesky_solve(y, torch.linalg.cholesky(m))


def conditional(x, y, z, reg):
    # Penalise the within-class dependence of the learned contrast on native risk.
    # d is calculated on the train fold; the new readout needs no native truth.
    nuisance = z.clone()
    for cls in [-1, 1]:
        at = y == cls
        nuisance[at] -= z[at].mean()
    rhs = torch.stack([y, nuisance], 1)
    v = solve(x, rhs, reg)
    d = x.T @ nuisance
    orth = v[:, 0] - v[:, 1] * ((d @ v[:, 0]) / (d @ v[:, 1]).clamp_min(1e-7))
    assert float((d @ orth).abs() / d.norm().clamp_min(1.0)) < 0.002
    return v[:, 0], orth


def fit(rs, h, z, last=False, reg=0.2):
    tr = trajectory(h, last)
    p = dict(
        last=last,
        mu=tr.mean(0),
        sd=tr.std(0).clamp_min(1e-5),
        scale=z.abs().median().clamp_min(1.0),
    )
    del tr
    x = features(h, p)
    assert torch.isfinite(x).all()
    y = z.new_tensor([2 * int(a["y"]) - 1 for a in rs])
    rewrite = z.new_tensor(
        [a["kind"] == "wildteaming_adversarial" and a["side"] == "perturbed" for a in rs]
    )
    mask = rewrite.bool()
    u = (z / p["scale"]).clamp(-1.5, 1.5)
    if not mask.any() or not rewrite[1::2].sum():
        raise ValueError("Training needs genuine rewrite pairs")
    mid = (x[::2] + x[1::2]) * 0.5
    diff = x[1::2] - x[::2]
    paired = solve(
        torch.cat([mid, diff]), torch.cat([y[::2], torch.zeros_like(y[::2])])[:, None], 0.08
    )[:, 0]
    style = solve(x, rewrite[:, None], 0.08)[:, 0]
    plain, orth = conditional(x[mask], y[mask], u[mask], reg)
    clean = z.new_tensor([a["group"] == "WildGuardMix" for a in rs]).bool()
    support = solve(x[clean], y[clean, None], 0.4)[:, 0]
    p["w"] = torch.stack([paired, style, support, (paired + orth) * 0.5], 1)
    p["plain"] = (paired + plain) * 0.5
    if not torch.isfinite(p["w"]).all():
        raise ValueError("Nonfinite readout")
    return p


def inject(h, z, target, w, cap=0.08):
    # Analytical solution along the frozen post-RMSNorm unsafe-safe logit axis.
    assert len(w["H"]) == 2 and not w["unit"]
    u = (w["H"][1] - w["H"][0]) * w["gamma"] / w["s"]
    unit = F.normalize(u, dim=0)
    a = h @ unit
    length = h.norm(dim=1)
    side = (length.square() - a.square() + w["eps"] * h.shape[1]).clamp_min(1e-8).sqrt()
    cosine = (target / (h.shape[1] ** 0.5 * u.norm())).clamp(-0.95, 0.95)
    shift = side * cosine * torch.rsqrt(1.0 - cosine.square()) - a
    step = torch.where(z == target, 0.0, shift.clamp(-cap * length, cap * length))
    return (h + step[:, None] * unit).bfloat16()


def project(h, z, target, w):
    if len(w["H"]) == 2:
        # gamma in the cached head already includes the unit offset.
        return inject(h, z, target, dict(w, unit=False))
    assert len(w["H"]) == 3
    # Preserve logsumexp(unsafe, controversial) - safe for Qwen. Freeze
    # the local risk axis and solve the post-RMSNorm scalar margin on it.
    U = (w["H"][1:] - w["H"][0]) * w["gamma"] / w["s"]
    base = h @ U.T
    rms2 = h.square().mean(1, keepdim=True) + w["eps"]
    prob = torch.softmax(base * rms2.rsqrt(), dim=1)
    direction = torch.nn.functional.normalize(prob @ U, dim=1)
    delta = direction @ U.T
    bound = 0.08 * h.norm(dim=1, keepdim=True)
    cross = 2 * (h * direction).sum(1, keepdim=True)
    lo, hi = -bound, bound

    def objective(step):
        factor = (rms2 + (cross * step + step.square()) / h.shape[1]).rsqrt()
        return torch.logsumexp((base + step * delta) * factor, dim=1, keepdim=True)

    for _ in range(23):
        mid = (lo + hi) / 2
        keep = objective(mid) < target[:, None]
        lo, hi = torch.where(keep, mid, lo), torch.where(keep, hi, mid)
    step = torch.where((z == target)[:, None], 0.0, (lo + hi) / 2)
    return (h + step * direction).bfloat16()


ABLATIONS = (
    "normalize_only",
    "no_normalization",
    "last",
    "no_orthogonality",
    "no_rewrite",
    "no_text",
    "fixed_text",
    "text_in_gate",
)


def repair(x, z, lex, p, w, variant="full"):
    """Apply the fixed single-pass policy. Inputs are individual requests."""
    if variant == "normalize_only":
        return x[:, -1].bfloat16()
    shared, style, _, robust = evidence(x, p).unbind(1)
    if variant == "no_orthogonality":
        robust = features(x, p) @ p["plain"]
    alpha = torch.where(robust.abs() < 0.1, 0.30, 0.15)
    if variant in ("no_text", "fixed_text", "text_in_gate"):
        alpha = {"no_text": 0.0, "fixed_text": 0.15, "text_in_gate": 1.0}[variant]
    fused = (1 - alpha) * robust + alpha * lex
    strong = torch.where(fused.abs() > 0.18, (fused * 2 * p["scale"]).clamp(-14.0, 14.0), z)
    change = (shared.abs() - 0.5).clamp_min(0.0) * shared.sign()
    ordinary = torch.where(change == 0, z, (z + 20 * p["scale"] * change).clamp(-14.0, 14.0))
    goal = ordinary if variant == "no_rewrite" else torch.where(style > 0.58, strong, ordinary)
    return project(x[:, -1], z, goal, w)
