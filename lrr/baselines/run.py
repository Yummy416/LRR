"""Comparison methods use their own benign-only calibration scores."""

from ..data import rows
from ..evaluation import emit


def compare(key, panel, method):
    rows(key, panel)
    if method == "heads":
        from .heads import fit

        emit(fit(key, panel))
    else:
        from .adapters import run

        emit(run(key, method, panel))
