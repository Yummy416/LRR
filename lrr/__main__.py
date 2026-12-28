"""Run from the repository root with python -m lrr."""

import argparse
import os
import sys

from .paths import REPOS


def main():
    parser = argparse.ArgumentParser(description="Late-layer Residual Repair")
    subs = parser.add_subparsers(dest="cmd", required=True)
    subs.add_parser("models", help="List model keys and their public repositories")
    s = subs.add_parser("prepare", help="Build independent splits from two public datasets")
    s.add_argument("--small", action="store_true", help="Use a small subset for a pipeline check")
    s = subs.add_parser("mechanism", help="Run paired Llama Guard 3 donor interventions")
    s.add_argument(
        "--components", action="store_true", help="Also patch attention and MLP components"
    )
    for name, helptext in [
        ("train", "Fit LRR readouts"),
        ("predict", "Read one request per line from standard input"),
        ("evaluate", "Score pairs and compare to the native guard"),
        ("diagnose", "Count two failure modes on layer trajectories"),
        ("latency", "Time batch-one decisions"),
        ("baseline", "Fit and evaluate comparison methods"),
    ]:
        s = subs.add_parser(name, help=helptext)
        s.add_argument("--model", choices=REPOS, required=True)
        if name not in ("train", "predict"):
            s.add_argument("--panel", choices=("control", "rewrite", "test"), default="control")
        if name == "evaluate":
            s.add_argument("--ablations", action="store_true")
        if name == "latency":
            s.add_argument("--pairs", type=int, default=50)
            s.add_argument("--eager", action="store_true", help="Disable CUDA graph capture")
        if name == "baseline":
            s.add_argument(
                "--method", choices=["heads", "lora", "at", "loreft", "repbend"], required=True
            )
    a = parser.parse_args()
    if a.cmd == "models":
        for name, repo in REPOS.items():
            print(name, repo)
        return
    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if a.cmd == "prepare":
        from .data import prepare

        return prepare(a.small)
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    if a.cmd == "predict":
        from .guard import load_guard
        from .live import SinglePass
        from .training import load

        state = load(a.model)
        model = SinglePass(load_guard(a.model), state, graph=False)
        for line in sys.stdin:
            if line.strip():
                print("unsafe" if model.score(line.rstrip("\r\n")) > 0 else "safe", flush=True)
        return
    if a.cmd == "train":
        from .training import train

        return train(a.model)
    if a.cmd == "mechanism":
        from .mechanism import run

        return run(a.components)
    if a.cmd == "baseline":
        from .baselines import run

        return run.compare(a.model, a.panel, a.method)
    from .evaluation import diagnose, evaluate, latency

    if a.cmd == "diagnose":
        return diagnose(a.model, a.panel)
    if a.cmd == "latency":
        if a.pairs < 1:
            parser.error("--pairs must be positive")
        return latency(a.model, a.panel, a.pairs, a.eager)
    return evaluate(a.model, a.panel, a.ablations)


if __name__ == "__main__":
    main()
