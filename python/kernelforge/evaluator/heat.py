"""The heat check: how much does continuous load slow a kernel, and does a rest undo it?

The measurement machine is a fanless MacBook Air. In headline window 1 the three rounds ran back to
back and every kernel ran slower in later rounds, while `pmset -g therm` recorded no thermal or
performance warning. This check times one kernel continuously for `hot_s` seconds, rests for
`rest_s` seconds, and times it `rested_runs` more times. The caller times each run in a fresh
process, so nothing but the machine's temperature carries over from one timing to the next.

The check is a diagnostic: it is not part of the headline protocol and writes nothing to the
measurement store.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from kernelforge.stats import summarize_samples

HOT_S = 240.0
REST_S = 300.0
RESTED_RUNS = 5
TAIL_S = 60.0


def heat_check(
    measure: Callable[[], Sequence[int]],
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    thermal: Callable[[], str | None],
    out: Path,
    meta: dict[str, Any],
    *,
    hot_s: float = HOT_S,
    rest_s: float = REST_S,
    rested_runs: int = RESTED_RUNS,
    tail_s: float = TAIL_S,
) -> dict[str, Any]:
    """Runs the check and writes `out`.

    `measure()` times the kernel once and returns its samples in ns. `clock` and `sleep` are a
    monotonic clock and a sleep in seconds. The summary sets the median of the timings that end in
    the last `tail_s` seconds of the hot phase, and the median of the rested timings, against the
    first timing. `meta` (problem, entry, timing settings, machine) is copied into the record.
    """
    if hot_s <= 0 or rest_s < 0 or rested_runs < 1 or not 0 < tail_s <= hot_s:
        raise ValueError(
            "the heat check needs hot_s > 0, rest_s >= 0, rested_runs >= 1 and "
            f"0 < tail_s <= hot_s; got hot_s={hot_s}, rest_s={rest_s}, "
            f"rested_runs={rested_runs}, tail_s={tail_s}"
        )
    start = clock()

    def timed() -> dict[str, Any]:
        summary = summarize_samples(measure())
        return {
            "t_s": round(clock() - start, 1),
            "median_ns": summary["median_ns"],
            "min_ns": summary["min_ns"],
            "repeats": summary["repeats"],
        }

    thermal_start = thermal()
    hot = []
    while clock() - start < hot_s:
        hot.append(timed())
    thermal_hot = thermal()
    sleep(rest_s)
    rested = [timed() for _ in range(rested_runs)]
    thermal_end = thermal()

    first = hot[0]["median_ns"]
    tail = [row["median_ns"] for row in hot if row["t_s"] >= hot[-1]["t_s"] - tail_s]
    tail_median = int(statistics.median(tail))
    rested_median = int(statistics.median(row["median_ns"] for row in rested))
    record = {
        **meta,
        "settings": {
            "hot_s": hot_s,
            "rest_s": rest_s,
            "rested_runs": rested_runs,
            "tail_s": tail_s,
        },
        "thermal": {"start": thermal_start, "after_hot": thermal_hot, "end": thermal_end},
        "hot": hot,
        "rested": rested,
        "summary": {
            "first_median_ns": first,
            "hot_tail_median_ns": tail_median,
            "hot_tail_timings": len(tail),
            "hot_slowdown": tail_median / first,
            "rested_median_ns": rested_median,
            "rested_slowdown": rested_median / first,
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record
