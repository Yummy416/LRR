"""All paths are relative to the repository. No downloads or external services."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WORK = ROOT / "work"
SPLITS = WORK / "splits"
REPOS = {
    "q": "Qwen/Qwen3Guard-Gen-0.6B",
    "s08": "inclusionAI/SingGuard-0.8b",
    "s2": "inclusionAI/SingGuard-2b",
    "nem": "nv-community/Nemotron-3.5-Content-Safety",
    "q4": "Qwen/Qwen3Guard-Gen-4B",
    "s4": "inclusionAI/SingGuard-4b",
    "ibm": "ibm-granite/granite-guardian-4.1-8b",
    "q8": "Qwen/Qwen3Guard-Gen-8B",
    "s8": "inclusionAI/SingGuard-8b",
    "lg4": "LLM-Research/Llama-Guard-4-12B",
}

MODELS = {k: ROOT / "models" / k for k in REPOS}
