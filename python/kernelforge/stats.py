"""Summary figures of a list of timing samples, shared by the kernel and baseline timings."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Any


def summarize_samples(samples: Sequence[int]) -> dict[str, Any]:
    """Median, quartiles, minimum, coefficient of variation and count of `samples` (ns).

    The coefficient of variation is the sample standard deviation over the mean (0 for a single
    sample); quartiles use the inclusive method.
    """
    if not samples:
        raise ValueError("no samples to summarise")
    ordered = sorted(samples)
    mean = statistics.fmean(samples)
    cv = statistics.stdev(samples) / mean if len(samples) > 1 and mean > 0 else 0.0
    quartiles = (
        statistics.quantiles(ordered, n=4, method="inclusive")
        if len(ordered) > 1
        else [ordered[0]] * 3
    )
    return {
        "median_ns": int(statistics.median(samples)),
        "p25_ns": int(quartiles[0]),
        "p75_ns": int(quartiles[2]),
        "min_ns": ordered[0],
        "cv": cv,
        "repeats": len(samples),
        "samples_ns": list(samples),
    }
