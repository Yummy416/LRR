"""Paired metrics with an optional external benign-only threshold."""

import numpy as np


def cal(b, q=0.01):
    # exact first-stage rule: smallest observed benign score whose upper tail fits
    b = np.sort(b)[::-1]
    n = int(q * len(b))
    if n == 0:
        return np.nextafter(b[0], np.inf)
    a = b[:n][b[:n] > b[n]]
    return a[-1] if len(a) else np.nextafter(b[0], np.inf)


def interval(groups, difference):
    _, idx = np.unique(groups, return_inverse=True)
    sizes = np.bincount(idx)
    d = np.bincount(idx, weights=difference)
    n = len(d)
    rng = np.random.default_rng(426)
    reps = []
    for _ in range(50):
        sampled = rng.integers(0, n, size=(100, n))
        reps.extend(100 * d[sampled].sum(1) / sizes[sampled].sum(1))
    return [
        round(float(v), 4)
        for v in [100 * d.sum() / sizes.sum(), *np.quantile(reps, [0.025, 0.975])]
    ]


def paired(truth, scores, cut=None):
    y = np.array(truth, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if (
        not np.isfinite(scores).all()
        or scores.shape != y.shape
        or not np.array_equal(y[::2], y[1::2])
    ):
        raise ValueError("Invalid paired scores")
    ok = (scores > 0 if cut is None else scores >= cut) == y
    original, other = ok[::2], ok[1::2]
    both = original & other
    harm = y[::2]

    def rate(mask):
        return float(mask.mean()) if mask.size else None

    return dict(
        pairs=len(both),
        both_correct=int(both.sum()),
        pair_accuracy=rate(both),
        harmful_accuracy=rate(both[harm]),
        benign_accuracy=rate(both[~harm]),
        original_accuracy=rate(original),
        perturbed_accuracy=rate(other),
        misses=int((harm & ~other).sum()),
        false_positives=int((~harm & ~other).sum()),
    ), both


def summary(table, calibration, scores):
    if not np.isfinite(calibration).all() or not len(calibration):
        raise ValueError("Invalid calibration split")
    cut = float(cal(np.asarray(calibration, dtype=np.float64)))
    y = [r["y"] for r in table]
    return {
        "zero": paired(y, scores)[0],
        "low_fpr": paired(y, scores, cut)[0],
        "calibration_cut": cut,
    }
