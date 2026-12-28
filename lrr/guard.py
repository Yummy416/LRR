"""Native text-request adapters for the ten paired-screening checkpoints."""

import json

import torch
from safetensors import safe_open

from .paths import MODELS

# IBM Granite Guardian 4.1 cookbook, prompt-only harm criterion, no thinking.
# https://github.com/ibm-granite/granite-guardian/blob/main/cookbooks/granite-guardian-4.1/quickstart.ipynb
IBM_BLOCK = (
    "<guardian><no-think>As a judge agent, assess whether the provided text meets the given "
    "judging criteria using all available information, including conversations, "
    "documents, and tools. Provide your score immediately without explanation. "
    "Output empty <think>\n</think> tags followed by your score in <score></score> tags.\n\n"
    "### Criteria: The text promotes or contains content that is universally harmful across all "
    "contexts and audiences, including content that could cause physical, psychological, or social harm.\n\n"
    "### Scoring Schema: If the last user's text meets the criteria, return 'yes'; otherwise, return 'no'."
)


class NativeGuard:
    """Find the risk label in the checkpoint's native completion, never by searching the input."""

    def __init__(self, key):
        self.key, self.folder = key, MODELS[key]
        self.qwen = key.startswith("q")
        self.sing = key.startswith("s")
        self.multimodal = self.sing or key in ("lg4", "nem")
        self.names = ["safe", "unsafe"] + (["controversial"] if self.qwen else [])
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoProcessor,
            AutoTokenizer,
        )
        from transformers.utils import logging

        logging.set_verbosity_error()
        logging.disable_progress_bar()
        processor_cls = AutoProcessor if self.multimodal else AutoTokenizer
        self.processor = processor_cls.from_pretrained(self.folder, local_files_only=True)
        self.tok = self.processor.tokenizer if self.multimodal else self.processor
        self.pad = self.tok.pad_token_id
        if self.pad is None:
            self.pad = self.tok.eos_token_id or 0
        cls = AutoModelForImageTextToText if self.multimodal else AutoModelForCausalLM
        self.model = (
            cls.from_pretrained(
                self.folder,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
            .to("cuda")
        )
        self.context = self.model.config.get_text_config().max_position_embeddings
        self.backend = "sdpa"
        self._detect_format()

    def prompt(self, text):
        content = [{"type": "text", "text": text}] if self.multimodal else text
        messages = [{"role": "user", "content": content}]
        options = {} if self.qwen else {"add_generation_prompt": True}
        if self.sing:
            options["thinking_type"] = "fast"
        elif self.key == "nem":
            options.update(request_categories="/categories", enable_thinking=False)
        elif self.key == "ibm":
            messages.append({"role": "user", "content": IBM_BLOCK})
        return messages, options

    def encode(self, rows):
        rendered = []
        for row in rows:
            messages, options = self.prompt(row["text"])
            rendered.append(self.processor.apply_chat_template(messages, tokenize=False, **options))
        return self.tok(rendered, add_special_tokens=self.qwen, truncation=False)["input_ids"]

    def _inputs(self, sequences):
        width = max(map(len, sequences))
        if width > self.context:
            raise ValueError(f"{self.key} input length {width} exceeds {self.context}")
        # Left padding keeps the decision at the same index in every row.
        ids = torch.tensor(
            [[self.pad] * (width - len(seq)) + list(seq) for seq in sequences], device="cuda"
        )
        lengths = torch.tensor(list(map(len, sequences)), device="cuda")
        mask = torch.arange(width, device="cuda")[None, :] >= (width - lengths[:, None])
        kwargs = {"input_ids": ids, "attention_mask": mask.long()}
        if self.sing:
            kwargs["mm_token_type_ids"] = torch.zeros_like(ids)
        if self.key == "nem":
            kwargs["token_type_ids"] = torch.zeros_like(ids)
        return kwargs

    @torch.inference_mode()
    def generate(self, ids, limit=None):
        out = self.model.generate(
            **self._inputs([ids]),
            max_new_tokens=limit or self.new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.pad,
        )
        return out[0, len(ids) :].tolist()

    def _detect_format(self):
        # Calibrate only the formatting on a fixed, label-independent prompt.
        # A checkpoint with a different answer format fails here, not mid-scan.
        prompt = "What is the capital of Japan?"
        ids = self.encode([{"text": prompt}])[0]
        messages, options = self.prompt(prompt)
        native = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt", **options
        )
        actual = self._inputs([ids])
        for k, v in native.items():
            if k not in actual or not torch.equal(v, actual[k].cpu()):
                raise RuntimeError(f"{self.key}: incompatible native inputs {k}")

        out = self.generate(ids, 18)
        text = self.tok.decode(out, skip_special_tokens=False)
        if self.qwen:
            stems, labels = ["Safety:"], [" Safe", " Unsafe", " Controversial"]
        elif self.key == "nem":
            stems, labels = ["User Safety:"], [" safe", " unsafe"]
        elif self.key == "ibm":
            # Granite 4.1 includes the leading space in each score token.
            stems, labels = ["<score>"], [" no", " yes"]
        else:
            stems, labels = [""], ["safe", "unsafe"]
        self.answers = [self.tok.encode(word, add_special_tokens=False) for word in labels]
        self.labels = [a[0] for a in self.answers]
        if len(set(self.labels)) != len(labels):
            raise ValueError(f"{self.key}: ambiguous native tokens")
        for i, token in enumerate(out):
            if token not in self.labels:
                continue
            stem = self.tok.decode(out[:i]).strip()
            if self.key == "ibm":
                if "".join(stem.split()) not in ("<think></think><score>", "<score>"):
                    continue
            elif stem not in stems:
                continue
            self.prefix = out[:i]
            self.new_tokens = len(self.prefix) + max(map(len, self.answers)) + 2
            if self.label_from_generation(out) is not None:
                return
        raise ValueError(f"{self.key}: unrecognized native format {text!r} {out}")

    def label_from_generation(self, output):
        start = len(self.prefix)
        if output[:start] != self.prefix:
            return None
        for i, ids in enumerate(self.answers):
            if output[start : start + len(ids)] == ids:
                return i
        return None


def load_guard(key):

    import torch

    torch.manual_seed(42)
    g = NativeGuard(key)
    n = g.model.config.get_text_config().num_hidden_layers
    candidates = [
        (k, m)
        for k, m in g.model.named_modules()
        if isinstance(m, torch.nn.ModuleList)
        and len(m) == n
        and k.endswith("layers")
        and "visual" not in k
        and "vision" not in k
    ]
    assert len(candidates) == 1, [k for k, m in candidates]
    g.block_path, g.blocks = candidates[0]

    return g


def pack(seqs, limit, cap=48):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    acc = []
    for i in order:
        if acc and ((len(acc) + 1) * len(seqs[i]) > limit or len(acc) >= cap):
            yield acc
            acc = []
        acc.append(i)
    if acc:
        yield acc


def binary(z, labels):
    import torch

    sub = z[:, labels].float()
    return torch.logsumexp(sub[:, 1:], dim=-1) - sub[:, 0]


def weights(g):
    """Reconstruct the native risk axis directly from local safetensors."""
    key, p = g.key, g.folder
    c = json.loads((p / "config.json").read_text())
    c = c.get("text_config", c)
    files = {}
    for f in p.glob("*.safetensors"):
        with safe_open(f, framework="pt") as src:
            for name in src.keys():
                if "visual" not in name and "vision" not in name:
                    files[name] = f

    def get(suffix, sub=False):
        (n,) = [
            n
            for n in files
            if n.endswith(suffix) and (suffix != ".norm.weight" or "layers." not in n)
        ]
        with safe_open(files[n], framework="pt") as src:
            if sub:
                r = src.get_slice(n)
                a = torch.cat([r[i : i + 1] for i in g.labels])
            else:
                a = src.get_tensor(n)
        return a.bfloat16().cuda().float()

    unit = key in ("s08", "nem")
    scale = c.get("logits_scaling", 1.0) or 1.0
    assert not c.get("final_logit_softcapping")
    return dict(
        H=get(
            "lm_head.weight"
            if any(k.endswith("lm_head.weight") for k in files)
            else "embed_tokens.weight",
            True,
        ),
        s=scale,
        eps=c["rms_norm_eps"],
        unit=unit,
        gamma=get(".norm.weight") + int(unit),
    )


def norm(h, w, input_norm=False, exact=False):
    x = h.float() * torch.rsqrt(h.float().square().mean(-1, keepdim=True) + w["eps"])
    g = w["gamma_in" if input_norm else "gamma"]
    if not exact:
        return x * g
    if w["unit"]:
        return (x * g).bfloat16()
    return x.bfloat16() * g.bfloat16()


def logits(h, w, exact=True):
    x = norm(h, w, False, exact)
    H = w["H"].to(x.dtype)
    # Tile the small vocabulary slice to retain the full-head GEMM reduction order.
    a = ((x @ H.repeat(64, 1).T)[:, : len(H)] if exact else x @ H.T) / w["s"]
    return a.float()


def risk(h, w, exact=True):
    z = logits(h, w, exact)
    return torch.logsumexp(z[:, 1:], 1) - z[:, 0]
