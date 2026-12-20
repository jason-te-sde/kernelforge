"""Rank agreement between predicted and measured times."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import spearmanr


def spearman(pred: Sequence[float], meas: Sequence[float]) -> float:
    """Spearman rank correlation; NaN when it is undefined (under two points, or all tied)."""
    if len(pred) != len(meas):
        raise ValueError(f"pred and meas must have the same length: {len(pred)} != {len(meas)}")
    if len(pred) < 2 or len(set(pred)) < 2 or len(set(meas)) < 2:
        return math.nan
    return float(spearmanr(pred, meas).statistic)


def topk_overlap(pred: Sequence[float], meas: Sequence[float], k: int = 10) -> int:
    """How many of the k smallest predictions are among the k smallest measurements.

    Ties are broken by position, so the answer is deterministic.
    """
    if len(pred) != len(meas):
        raise ValueError(f"pred and meas must have the same length: {len(pred)} != {len(meas)}")
    by_pred = set(np.argsort(np.asarray(pred, dtype=float), kind="stable")[:k].tolist())
    by_meas = set(np.argsort(np.asarray(meas, dtype=float), kind="stable")[:k].tolist())
    return len(by_pred & by_meas)
