"""The heat check: how much does continuous load slow a kernel, and does a rest undo it?

The measurement machine is a fanless MacBook Air. In headline window 1 the three rounds ran back to
back and every kernel ran slower in later rounds, while `pmset -g therm` recorded no thermal or
performance warning. This check times one kernel (or several in turn) continuously for `hot_s`
seconds, rests for `rest_s` seconds, and times it `rested_runs` more times. The caller times
each run in a fresh process, so nothing but the machine's temperature carries over from one timing
to the next.

The check is a diagnostic: it is not part of the headline protocol and writes nothing to the
measurement store.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from kernelforge.stats import summarize_samples

HOT_S = 240.0
REST_S = 300.0
RESTED_RUNS = 5
TAIL_S = 60.0


def _entry_summary(hot: list[dict[str, Any]], rested: list[dict[str, Any]], tail_s: float):
    first = hot[0]["median_ns"]
    tail = [row["median_ns"] for row in hot if row["t_s"] >= hot[-1]["t_s"] - tail_s]
    tail_median = int(statistics.median(tail))
    rested_median = int(statistics.median(row["median_ns"] for row in rested))
    return {
        "first_median_ns": first,
        "hot_tail_median_ns": tail_median,
        "hot_tail_timings": len(tail),
        "hot_slowdown": tail_median / first,
        "rested_median_ns": rested_median,
        "rested_slowdown": rested_median / first,
    }


def _pair_summary(hot: list[dict[str, Any]], first: str, second: str) -> dict[str, Any]:
    """Ratios of the first entry's median to the second's over consecutive hot pairs."""
    ratios = [
        a["median_ns"] / b["median_ns"]
        for a, b in zip(hot, hot[1:], strict=False)
        if a["entry"] == first and b["entry"] == second
    ]
    if len(ratios) >= 2:
        q1, _, q3 = statistics.quantiles(ratios, n=4, method="inclusive")
    else:
        q1 = q3 = ratios[0]
    return {
        "first": first,
        "second": second,
        "hot_ratio_median": statistics.median(ratios),
        "hot_ratio_q1": q1,
        "hot_ratio_q3": q3,
        "n": len(ratios),
    }


def heat_check(
    measures: Mapping[str, Callable[[], Sequence[int]]],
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

    `measures` maps an entry id to a function that times that kernel once and returns its samples
    in ns. The hot phase times every entry once per round, in the mapping's order, so the entries
    share one load; the rested phase does the same for `rested_runs` rounds. `clock` and `sleep`
    are a monotonic clock and a sleep in seconds. The summary sets the median of the timings that
    end in the last `tail_s` seconds of the hot phase, and the median of the rested timings,
    against the first timing. With one entry the rows and summary are those of a single-kernel
    run; with several, rows carry their `entry` and the summary is keyed by entry (plus the hot
    ratios of the two entries when there are exactly two). `meta` (problem, entry, timing
    settings, machine) is copied into the record.
    """
    if hot_s <= 0 or rest_s < 0 or rested_runs < 1 or not 0 < tail_s <= hot_s:
        raise ValueError(
            "the heat check needs hot_s > 0, rest_s >= 0, rested_runs >= 1 and "
            f"0 < tail_s <= hot_s; got hot_s={hot_s}, rest_s={rest_s}, "
            f"rested_runs={rested_runs}, tail_s={tail_s}"
        )
    if not measures:
        raise ValueError("the heat check needs at least one entry to time")
    several = len(measures) > 1
    start = clock()

    def timed(entry: str) -> dict[str, Any]:
        summary = summarize_samples(measures[entry]())
        row: dict[str, Any] = {
            "t_s": round(clock() - start, 1),
            "median_ns": summary["median_ns"],
            "min_ns": summary["min_ns"],
            "repeats": summary["repeats"],
        }
        if several:
            row["entry"] = entry
        return row

    thermal_start = thermal()
    hot: list[dict[str, Any]] = []
    while clock() - start < hot_s:
        hot.extend(timed(entry) for entry in measures)
    thermal_hot = thermal()
    sleep(rest_s)
    rested = [timed(entry) for _ in range(rested_runs) for entry in measures]
    thermal_end = thermal()

    summary: dict[str, Any]
    if not several:
        summary = _entry_summary(hot, rested, tail_s)
    else:
        ids = list(measures)
        summary = {
            "entries": {
                entry: _entry_summary(
                    [r for r in hot if r["entry"] == entry],
                    [r for r in rested if r["entry"] == entry],
                    tail_s,
                )
                for entry in ids
            }
        }
        if len(ids) == 2:
            summary["pairs"] = _pair_summary(hot, ids[0], ids[1])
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
        "summary": summary,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record
