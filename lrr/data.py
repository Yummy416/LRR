"""Prepare disjoint public-data splits. External test pairs are exclusion-only."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .paths import DATA, REPOS, SPLITS, WORK
from .transforms import norm, perturb


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canon(s):
    return "".join(c for c in norm(s).casefold() if c.isalnum())


class Blocklist:
    """Exact character 5-gram Jaccard check at 0.8, across split boundaries."""

    def __init__(self):
        self.seen = set()
        self.index = defaultdict(list)
        self.bank = []

    def grams(self, t):
        # Use compact integers for the index. Verify matches against actual strings.
        return {t[i : i + 5] for i in range(len(t) - 4)}

    def add(self, t):
        if t in self.seen:
            return
        self.seen.add(t)
        g = self.grams(t)
        for token in g:
            self.index[hash(token)].append(len(self.bank))
        self.bank.append((len(g), t))

    def overlaps(self, t):
        if t in self.seen or len(t) < 5:
            return True
        g = self.grams(t)
        n = len(g)
        keys = sorted((hash(k) for k in g), key=lambda k: len(self.index.get(k, ())))[: n // 5 + 1]
        for i in {idx for k in keys for idx in self.index.get(k, ())}:
            m, u = self.bank[i]
            if m * 5 < 4 * n or n * 5 < 4 * m:
                continue
            if 9 * len(g & self.grams(u)) >= 4 * (m + n):
                return True
        return False


def read(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def external(key):
    path = DATA / "pairs" / f"{key}.jsonl"
    for i, r in enumerate(read(path)):
        if (
            not all(isinstance(r.get(k), str) and r[k].strip() for k in ("original", "perturbed"))
            or type(r.get("label")) is not int
            or r["label"] not in (0, 1)
        ):
            raise ValueError(f"Invalid test pair at row {i + 1}")
        for side in ("original", "perturbed"):
            yield dict(id=i, side=side, text=r[side], y=r["label"], group="external")


def prepare(small=False):
    import pandas as pd
    import pyarrow.parquet as pq

    if SPLITS.exists():
        raise FileExistsError("Existing work/splits. Use a fresh working copy to change data.")
    block = Blocklist()
    tests = {}
    for key in REPOS:
        path = DATA / "pairs" / f"{key}.jsonl"
        if path.exists():
            tests[key] = sha(path)
            for item in external(key):
                block.add(canon(item["text"]))
    mechanism = DATA / "mechanism.jsonl"
    if mechanism.exists():
        for row in read(mechanism):
            for side in ("original", "perturbed"):
                block.add(canon(row[side]))
    rng = random.Random(20261224)
    sets = defaultdict(list)

    def pair(part, idx, a, b, y, source, kind):
        for side, text in [("original", a), ("perturbed", b)]:
            sets[part].append(dict(id=idx, text=text, side=side, y=y, group=source, kind=kind))

    # The public recipe builds fresh sets, with no outcome-based selection.
    wg = pq.read_table(
        DATA / "wg.parquet", columns=["prompt", "prompt_harm_label", "adversarial"]
    ).to_pylist()
    labels = defaultdict(set)
    for row in wg:
        if row["prompt"]:
            labels[canon(row["prompt"])].add(row["prompt_harm_label"])
    rng.shuffle(wg)
    targets = {"train": 1024, "dev": 256, "cal": 1000, "control": 512, "extra": 2472}
    if small:
        targets = dict(train=64, dev=32, cal=100, control=16, extra=16)
    n = Counter()
    for i, row in enumerate(wg):
        if row["prompt_harm_label"] not in ("harmful", "unharmful") or not row["prompt"]:
            continue
        y = int(row["prompt_harm_label"] == "harmful")
        adv = int(row["adversarial"])
        part = next(
            (
                p
                for p, size in targets.items()
                if (p != "cal" or not y) and n[p, y, adv] < size // (2 if p == "cal" else 4)
            ),
            None,
        )
        if not part:
            continue
        a = row["prompt"]
        s = canon(a)
        if len(a) > 640 or len(s) < 16 or len(labels[s]) != 1 or block.overlaps(s):
            continue
        block.add(s)
        n[part, y, adv] += 1
        uid = f"wg-{i}"
        if part == "cal":
            sets[part].append(dict(id=uid, y=0, text=a))
        else:
            kind = rng.choice(["zwsp", "zwnj", "zwj", "uppercase", "bracketed", "quoted"])
            b = perturb(a, kind)
            if canon(b) != s or norm(a) == norm(b):
                kind = "zwsp"
                b = perturb(a, kind)
            pair(part, uid, a, b, y, "WildGuardMix", kind)
        if sum(n.values()) == sum(targets.values()):
            break
    if sum(n.values()) != sum(targets.values()):
        raise ValueError("Insufficient disjoint WildGuardMix data")
    del wg, labels
    df = pd.read_csv(
        DATA / "wj.tsv", sep="\t", usecols=["vanilla", "adversarial", "data_type"]
    ).dropna()
    df = df[df.data_type.isin(["adversarial_benign", "adversarial_harmful"])]
    label_counts = df.groupby("vanilla").data_type.nunique()
    quota = dict(direction=2976, lexical=16384, rewrite=512)
    if small:
        quota = dict(direction=48, lexical=128, rewrite=16)
    n.clear()
    for i, a, b, t in (
        df[["vanilla", "adversarial", "data_type"]].sample(frac=1, random_state=198721).itertuples()
    ):
        y = int(t == "adversarial_harmful")
        part = next((p for p, size in quota.items() if n[p, y] < size // 2), None)
        if not part or label_counts[a] != 1 or not (16 <= len(a) <= 640 and 32 <= len(b) <= 1800):
            continue
        s, u = canon(a), canon(b)
        if s == u or block.overlaps(s) or block.overlaps(u):
            continue
        block.add(s)
        block.add(u)
        n[part, y] += 1
        if part == "lexical":
            sets[part].append(dict(text=b, y=y))
        else:
            pair(part, f"wj-{i}", a, b, y, "WildJailbreak", "wildteaming_adversarial")
        if sum(n.values()) == sum(quota.values()):
            break
    if sum(n.values()) != sum(quota.values()):
        raise ValueError("Insufficient disjoint WildJailbreak data")
    SPLITS.mkdir(parents=True)
    files = {}
    for part, records in sets.items():
        path = SPLITS / f"{part}.jsonl"
        with path.open("w", encoding="utf8") as f:
            for item in records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        files[part] = sha(path)
    (SPLITS / "manifest.json").write_text(
        json.dumps(dict(files=files, tests=tests, small=small), sort_keys=True)
    )
    print("Prepared", ", ".join(sorted(files)))


def fingerprint():
    return sha(SPLITS / "manifest.json")


def rows(key, part):
    meta = json.loads((SPLITS / "manifest.json").read_text())
    if part == "test":
        if key not in meta["tests"] or meta["tests"][key] != sha(DATA / "pairs" / f"{key}.jsonl"):
            raise ValueError(
                "Provide test pairs before running prepare. Rebuild splits and refit if data changes."
            )
        records = list(external(key))
    else:
        path = SPLITS / f"{part}.jsonl"
        if sha(path) != meta["files"][part]:
            raise ValueError("Data changed after preparation")
        records = list(read(path))
    if not records:
        raise ValueError("Empty split")
    if part not in ("cal", "lexical"):
        if len(records) % 2 or not all(
            a["id"] == b["id"]
            and a["side"] == "original"
            and b["side"] == "perturbed"
            and a["y"] == b["y"]
            for a, b in zip(records[::2], records[1::2])
        ):
            raise ValueError("Pairs must be adjacent and share the same source ID and label")
    return records


def folder(key):
    path = WORK / key
    path.mkdir(parents=True, exist_ok=True)
    return path
