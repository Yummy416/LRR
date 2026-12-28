"""Batch-one inference. Use one instance per serialized worker."""

import numpy as np
import torch

from .guard import binary, risk, weights
from .repair import repair
from .training import vectorizer
from .transforms import self_view


class SinglePass:
    @torch.inference_mode()
    def __init__(self, g, state, graph=True):
        self.g = g
        self.layers = [len(g.blocks) + j for j in (-10, -5, -1)]
        self.w = weights(g)
        self.p = state["full"]
        self.vec = vectorizer()
        self.coef = state["lex"].cpu().numpy().astype(float)
        self.bias = state["bias"].item()
        self.h = torch.zeros((1, 3, self.w["H"].shape[-1]), device="cuda")
        self.e = torch.zeros(1, device="cuda")
        self.host = torch.empty(1, pin_memory=True)
        self.graph = None
        self.hooks = [self.tap(j) for j in range(3)]
        self.active = False
        if graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self.compute()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.out = self.compute()

    def compute(self):
        z = risk(self.h[:, -1], self.w)
        return repair(self.h, z, self.e, self.p, self.w)

    def tap(self, i):
        def record(mod, args, res):
            assert self.calls == i
            x = res[0] if isinstance(res, tuple) else res
            assert x.shape[0] == 1
            self.h[:, i].copy_(x[:, -1])
            self.calls += 1
            if i == 2:
                if self.graph is None:
                    self.out = self.compute()
                else:
                    self.graph.replay()
                x[:, -1].copy_(self.out)

        return record

    @torch.inference_mode()
    def score(self, text):
        # The unmodified spelling is used only by the lightweight, resident text readout.
        if self.active:
            raise RuntimeError("worker already in use")
        self.active = True
        hooks = []
        try:
            g = self.g
            canonical = self_view(text)
            self.host[0] = float(
                np.tanh(0.5 * (self.vec.transform([text]) @ self.coef + self.bias))[0]
            )
            self.e.copy_(self.host, non_blocking=True)
            ids = g.encode([{"text": canonical}])[0] + g.prefix
            self.n = len(ids)
            self.calls = 0
            for j, tap in zip(self.layers, self.hooks):
                hooks.append(g.blocks[j].register_forward_hook(tap))
            logit = g.model(**g._inputs([ids]), use_cache=False, logits_to_keep=1).logits[:, -1, :]
            assert self.calls == 3
            return binary(logit, g.labels).item()
        finally:
            for handle in hooks:
                handle.remove()
            self.active = False

    @torch.inference_mode()
    def check_eager(self):
        # Outside the timing window. No extra backbone work.
        y = self.compute()
        return bool(torch.equal(y, self.out))
