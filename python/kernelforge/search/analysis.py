"""Reads search logs and the measurement store and answers the pre-registered questions.

Only effective `quiet=true` `ok` timings count (rule R11 and the measurement protocol); a trial
whose only timing is noisy has no value until it is measured again in a quiet window. Every
function that reads a log first checks that the log's space hash is the frozen one.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from kernelforge.evaluator.store import MeasurementStore
from kernelforge.model.cost import Coeffs, predict, refit
from kernelforge.model.hardware import Hardware, MicroEfficiency
from kernelforge.model.rank import spearman, topk_overlap
from kernelforge.problems import PRIMARY, Problem, problem_id
from kernelforge.schedule.space import load_frozen
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.runner import RunLog, read_log
from kernelforge.search.state import problem_for_id
from kernelforge.search.verdict import agent_helped

NOT_REACHED = 101  # rule R12
TIERS = (25, 50, 100)
TOLERANCE = 0.05
TOP_K = 10


def _kind_of_log(log: RunLog) -> str:
    return str(log.header["problem_id"]).split("-")[0]


def check_space(log: RunLog, store: MeasurementStore) -> None:
    """Raises ValueError unless the log was run on the frozen space of its kind (spec 5.5)."""
    kind = _kind_of_log(log)
    frozen = load_frozen(kind, store.root)
    if frozen is None:
        raise ValueError(f"{log.path.name}: results/space/{kind}.json does not exist; freeze it")
    if log.header.get("space_hash") != frozen["space_hash"]:
        raise ValueError(
            f"{log.path.name}: the log's space_hash {log.header.get('space_hash')!r} differs "
            f"from the frozen {frozen['space_hash']!r}"
        )


def effective_ns(store: MeasurementStore, pid: str, schedule_hash: str) -> int | None:
    """The effective quiet `ok` median of a schedule, or None.

    When one schedule has records under several keys (the kernels changed between them), the
    fastest effective quiet value is used.
    """
    times = [
        rec.median_ns
        for rec in store.effective_records(pid)
        if rec.key.schedule_hash == schedule_hash
        and rec.status == "ok"
        and rec.quiet is True
        and rec.median_ns is not None
    ]
    return min(times) if times else None


def best_known(store: MeasurementStore, pid: str, logs: Sequence[RunLog]) -> tuple[str, int]:
    """The schedule with the lowest effective quiet time among those the logs tried; ties go to
    the lowest hash."""
    best: tuple[int, str] | None = None
    for log in logs:
        check_space(log, store)
        for trial in log.trials:
            if trial.status != "ok" or trial.schedule_hash is None:
                continue
            ns = effective_ns(store, pid, trial.schedule_hash)
            if ns is not None and (best is None or (ns, trial.schedule_hash) < best):
                best = (ns, trial.schedule_hash)
    if best is None:
        raise ValueError(f"{pid}: no quiet ok measurement among the logged trials")
    return best[1], best[0]


def curve(log: RunLog, store: MeasurementStore) -> list[int | None]:
    """The best effective time so far after each trial (None before the first usable one)."""
    check_space(log, store)
    pid = log.header["problem_id"]
    best: int | None = None
    out: list[int | None] = []
    for trial in log.trials:
        if trial.status == "ok" and trial.schedule_hash is not None:
            ns = effective_ns(store, pid, trial.schedule_hash)
            if ns is not None and (best is None or ns < best):
                best = ns
        out.append(best)
    return out


def trials_to_within(
    log: RunLog, store: MeasurementStore, best_ns: int, tol: float = TOLERANCE
) -> int:
    """The number of trials after which the run's best time is within `tol` of `best_ns`, or the
    sentinel 101 when it never is (rule R12)."""
    for count, value in enumerate(curve(log, store), start=1):
        if value is not None and value <= best_ns * (1.0 + tol):
            return count
    return NOT_REACHED


def tiers(log: RunLog, store: MeasurementStore) -> dict[int, int | None]:
    """The best time after the first 25, 50 and 100 trials (prefixes of the same run)."""
    values = curve(log, store)
    return {t: (values[min(t, len(values)) - 1] if values else None) for t in TIERS}


def _measured(
    log: RunLog, store: MeasurementStore, problem: Problem
) -> list[tuple[Any, float, str]]:
    pid = problem_id(problem)
    rows = []
    for trial in log.trials:
        if trial.status != "ok" or trial.raw is None or trial.schedule_hash is None:
            continue
        ns = effective_ns(store, pid, trial.schedule_hash)
        if ns is not None:
            rows.append((validate_schedule(trial.raw, problem), ns * 1e-9, trial.schedule_hash))
    return rows


def _clean(value: float) -> float | None:
    return None if isinstance(value, float) and math.isnan(value) else value


def run_summary(
    log: RunLog, store: MeasurementStore, hw: Hardware, eff: MicroEfficiency, best_ns: int
) -> dict[str, Any]:
    problem = problem_for_id(log.header["problem_id"])
    rows = _measured(log, store, problem)
    meas = [r[1] for r in rows]
    frozen = [predict(r[0], hw, eff, Coeffs()).seconds for r in rows]
    fitted_coeffs = refit([(r[0], r[1]) for r in rows], hw, eff)
    fitted = [predict(r[0], hw, eff, fitted_coeffs).seconds for r in rows]
    return {
        "method": log.header["method"],
        "seed": log.header["seed"],
        "model": log.header["model"],
        "fixed": log.header["fixed"],
        "trials": len(log.trials),
        "ok_trials": sum(t.status == "ok" for t in log.trials),
        "ttw": trials_to_within(log, store, best_ns),
        "tiers": {str(k): v for k, v in tiers(log, store).items()},
        "curve": curve(log, store),
        "measured_trials": len(rows),
        "spearman_frozen": _clean(spearman(frozen, meas)),
        "spearman_refit": _clean(spearman(fitted, meas)),
        "top10_overlap_frozen": topk_overlap(frozen, meas, TOP_K),
        "top10_overlap_refit": topk_overlap(fitted, meas, TOP_K),
        "refit_coeffs": [fitted_coeffs.compute, fitted_coeffs.bandwidth],
    }


def load_logs(root: Path | str, pid: str) -> list[RunLog]:
    """Every run log of a problem, in file-name order."""
    directory = Path(root) / "results" / "search" / pid
    return [read_log(p) for p in sorted(directory.glob("*.jsonl"))]


def summarize(
    store: MeasurementStore, problem_key: str, hw: Hardware, eff: MicroEfficiency
) -> dict[str, Any]:
    """The report of a problem: per run curves, trials-to-within, tiers, rank agreement."""
    pid = problem_id(PRIMARY[problem_key])
    logs = load_logs(store.root, pid)
    if not logs:
        raise ValueError(f"{pid}: no search logs under results/search/{pid}")
    for log in logs:
        check_space(log, store)
    best_hash, best_ns = best_known(store, pid, logs)
    runs = {log.header["run_id"]: run_summary(log, store, hw, eff, best_ns) for log in logs}
    by_method: dict[str, dict[str, Any]] = {}
    for method in sorted({r["method"] for r in runs.values() if not r["fixed"]}):
        group = [r for r in runs.values() if r["method"] == method and not r["fixed"]]
        by_method[method] = {
            "runs": len(group),
            "ttw": [r["ttw"] for r in group],
            "median_ttw": statistics.median(r["ttw"] for r in group),
        }
    summary: dict[str, Any] = {
        "problem_id": pid,
        "space_hash": logs[0].header["space_hash"],
        "best_known": {"schedule_hash": best_hash, "median_ns": best_ns},
        "runs": runs,
        "by_method": by_method,
    }
    if all(m in by_method for m in ("agent", "random", "cost")):
        verdict = agent_helped(
            by_method["agent"]["ttw"], by_method["random"]["ttw"], by_method["cost"]["ttw"]
        )
        summary["verdict"] = {"helped": verdict.helped, "reasons": verdict.reasons}
    return summary


def write_summary(store: MeasurementStore, problem_key: str, summary: dict[str, Any]) -> Path:
    path = store.root / "results" / "search" / problem_id(PRIMARY[problem_key]) / "summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def remeasure(
    store: MeasurementStore,
    problem_key: str,
    measure: Callable[[Any], Any],
) -> dict[str, Any]:
    """Measures again, with `measure(vs)`, every noisy timing that could still be the best.

    A noisy `ok` record within twice the best known quiet time is queued; with no quiet time yet,
    every noisy `ok` record is. One pass: a record that is noisy again stays queued for the next
    window. Returns how many were measured and how many are still waiting.
    """
    problem = PRIMARY[problem_key]
    pid = problem_id(problem)
    logs = load_logs(store.root, pid)
    for log in logs:
        check_space(log, store)
    try:
        best_ns = best_known(store, pid, logs)[1]
    except ValueError:
        best_ns = 2**62
    queue = store.remeasure_queue(pid, best_ns)
    by_key = {rec.key: rec for rec in store.effective_records(pid)}
    for key in queue:
        measure(validate_schedule(by_key[key].schedule, problem))
    store.refresh(pid)
    remaining = len(store.remeasure_queue(pid, best_ns))
    return {"queued": len(queue), "remaining": remaining}
