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

from kernelforge.evaluator.store import REMEASURE_FACTOR, MeasurementStore
from kernelforge.model.cost import Coeffs, predict, refit
from kernelforge.model.hardware import Hardware, MicroEfficiency
from kernelforge.model.rank import spearman, topk_overlap
from kernelforge.problems import PRIMARY, Problem, problem_id
from kernelforge.schedule.space import load_frozen
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.runner import RunLog, read_log
from kernelforge.search.state import kind_of, problem_for_id
from kernelforge.search.verdict import agent_helped

NOT_REACHED = 101  # rule R12
TIERS = (25, 50, 100)
TOLERANCE = 0.05
TOP_K = 10


def _kind_of_log(log: RunLog) -> str:
    """The schedule kind a log ran: its header's `kind`. A header without one (written before the
    field existed) falls back to the kind of its problem, never to the problem id's prefix, which
    is the operator name and differs from the kind for the unfused attention."""
    kind = log.header.get("kind")
    if kind is not None:
        return str(kind)
    return kind_of(problem_for_id(log.header["problem_id"]))


def log_kind(log: RunLog) -> str:
    """The schedule kind a log ran (see `_kind_of_log`)."""
    return _kind_of_log(log)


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


def _store_best_quiet(store: MeasurementStore, pid: str) -> int | None:
    times = [
        rec.median_ns
        for rec in store.effective_records(pid)
        if rec.quiet is True and rec.status == "ok" and rec.median_ns is not None
    ]
    return min(times) if times else None


def trial_value(
    store: MeasurementStore, pid: str, schedule_hash: str, best_ns: int | None
) -> tuple[int, bool] | None:
    """(time, noisy) of a schedule as the analysis uses it, or None when it has no usable time.

    A quiet effective time is used as it is. Otherwise a noisy `ok` time is used, flagged noisy,
    only when it is more than twice `best_ns`: the load it was taken under cannot move it inside
    5% of the best. A noisy time within twice the best must be measured again first (spec 3.3).
    """
    quiet = effective_ns(store, pid, schedule_hash)
    if quiet is not None:
        return quiet, False
    if best_ns is None:
        return None
    noisy = [
        rec.median_ns
        for rec in store.effective_records(pid)
        if rec.key.schedule_hash == schedule_hash
        and rec.status == "ok"
        and rec.quiet is False
        and rec.median_ns is not None
        and rec.median_ns > REMEASURE_FACTOR * best_ns
    ]
    return (min(noisy), True) if noisy else None


def curve(log: RunLog, store: MeasurementStore, best_ns: int | None = None) -> list[int | None]:
    """The best time so far after each trial (None before the first usable one).

    `best_ns` is the best known time that decides which noisy timings are usable (see
    `trial_value`); it defaults to the best effective quiet time in the store for the problem.
    """
    check_space(log, store)
    pid = log.header["problem_id"]
    if best_ns is None:
        best_ns = _store_best_quiet(store, pid)
    best: int | None = None
    out: list[int | None] = []
    for trial in log.trials:
        if trial.status == "ok" and trial.schedule_hash is not None:
            value = trial_value(store, pid, trial.schedule_hash, best_ns)
            if value is not None and (best is None or value[0] < best):
                best = value[0]
        out.append(best)
    return out


def trials_to_within(
    log: RunLog,
    store: MeasurementStore,
    best_ns: int,
    tol: float = TOLERANCE,
) -> int:
    """The number of trials after which the run's best time is within `tol` of `best_ns`, or the
    sentinel 101 when it never is (rule R12)."""
    for count, value in enumerate(curve(log, store, best_ns), start=1):
        if value is not None and value <= best_ns * (1.0 + tol):
            return count
    return NOT_REACHED


def tiers(
    log: RunLog, store: MeasurementStore, best_ns: int | None = None
) -> dict[int, int | None]:
    """The best time after the first 25, 50 and 100 trials (prefixes of the same run)."""
    values = curve(log, store, best_ns)
    return {t: (values[min(t, len(values)) - 1] if values else None) for t in TIERS}


def _measured(
    log: RunLog, store: MeasurementStore, problem: Problem, best_ns: int | None
) -> list[tuple[Any, float, str]]:
    pid = problem_id(problem)
    rows = []
    for trial in log.trials:
        if trial.status != "ok" or trial.raw is None or trial.schedule_hash is None:
            continue
        value = trial_value(store, pid, trial.schedule_hash, best_ns)
        if value is not None:
            rows.append(
                (validate_schedule(trial.raw, problem), value[0] * 1e-9, trial.schedule_hash)
            )
    return rows


def _clean(value: float) -> float | None:
    return None if isinstance(value, float) and math.isnan(value) else value


def run_summary(
    log: RunLog,
    store: MeasurementStore,
    hw: Hardware,
    eff: MicroEfficiency,
    best_ns: int,
    expert_counts: Sequence[int] | None = None,
) -> dict[str, Any]:
    problem = problem_for_id(log.header["problem_id"])
    pid = log.header["problem_id"]
    rows = _measured(log, store, problem, best_ns)
    noisy_points = sum(
        1
        for trial in log.trials
        if trial.status == "ok"
        and trial.schedule_hash is not None
        and (v := trial_value(store, pid, trial.schedule_hash, best_ns)) is not None
        and v[1]
    )
    meas = [r[1] for r in rows]
    frozen = [predict(r[0], hw, eff, Coeffs(), expert_counts).seconds for r in rows]
    fitted_coeffs = refit([(r[0], r[1]) for r in rows], hw, eff, expert_counts)
    fitted = [predict(r[0], hw, eff, fitted_coeffs, expert_counts).seconds for r in rows]
    extra = {}
    if _kind_of_log(log) != kind_of(problem):  # a baseline kind, e.g. the unfused attention
        extra["kind"] = _kind_of_log(log)
    return {
        **extra,
        "method": log.header["method"],
        "seed": log.header["seed"],
        "model": log.header["model"],
        "fixed": log.header["fixed"],
        "trials": len(log.trials),
        "ok_trials": sum(t.status == "ok" for t in log.trials),
        "ttw": trials_to_within(log, store, best_ns),
        "tiers": {str(k): v for k, v in tiers(log, store, best_ns).items()},
        "curve": curve(log, store, best_ns),
        "measured_trials": len(rows),
        "noisy_beyond_2x_trials": noisy_points,
        "spearman_frozen": _clean(spearman(frozen, meas)),
        "spearman_refit": _clean(spearman(fitted, meas)),
        "top10_overlap_frozen": topk_overlap(frozen, meas, TOP_K),
        "top10_overlap_refit": topk_overlap(fitted, meas, TOP_K),
        "refit_coeffs": [fitted_coeffs.compute, fitted_coeffs.bandwidth],
    }


def load_logs(root: Path | str, pid: str) -> list[RunLog]:
    """Every run log of a problem, in file-name order, except smoke runs (`experiment: false`):
    those only check that the pipeline works and never enter an analysis."""
    directory = Path(root) / "results" / "search" / pid
    logs = [read_log(p) for p in sorted(directory.glob("*.jsonl"))]
    return [log for log in logs if log.header.get("experiment") is not False]


def summarize(
    store: MeasurementStore,
    problem_key: str,
    hw: Hardware,
    eff: MicroEfficiency,
    expert_counts: Sequence[int] | None = None,
) -> dict[str, Any]:
    """The report of a problem: per run curves, trials-to-within, tiers, rank agreement.

    A MoE problem needs `expert_counts`, the routing the model is evaluated on."""
    pid = problem_id(PRIMARY[problem_key])
    logs = load_logs(store.root, pid)
    if not logs:
        raise ValueError(f"{pid}: no search logs under results/search/{pid}")
    for log in logs:
        check_space(log, store)
    best_hash, best_ns = best_known(store, pid, logs)
    runs = {
        log.header["run_id"]: run_summary(log, store, hw, eff, best_ns, expert_counts)
        for log in logs
    }

    # Runs are grouped by (method, kind): a run of another kind than the problem's default (the
    # unfused attention baseline) is its own baseline entry and never enters a fused method's
    # list or the verdict (ruling P41).
    def group_of(members: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "runs": len(members),
            "ttw": [r["ttw"] for r in members],
            "median_ttw": statistics.median(r["ttw"] for r in members),
        }

    by_method: dict[str, dict[str, Any]] = {}
    baselines: dict[str, dict[str, Any]] = {}
    unfixed = [r for r in runs.values() if not r["fixed"]]
    for method in sorted({r["method"] for r in unfixed if "kind" not in r}):
        by_method[method] = group_of(
            [r for r in unfixed if r["method"] == method and "kind" not in r]
        )
    for label in sorted({f"{r['method']}:{r['kind']}" for r in unfixed if "kind" in r}):
        baselines[label] = group_of(
            [r for r in unfixed if "kind" in r and f"{r['method']}:{r['kind']}" == label]
        )
    unresolved = len(store.remeasure_queue(pid, best_ns))
    summary: dict[str, Any] = {
        "problem_id": pid,
        "complete": unresolved == 0,
        "unresolved_noisy_within_2x": unresolved,
        "space_hash": logs[0].header["space_hash"],
        "best_known": {"schedule_hash": best_hash, "median_ns": best_ns},
        "runs": runs,
        "by_method": by_method,
    }
    if baselines:
        summary["baselines"] = baselines
    if all(m in by_method for m in ("agent", "random", "cost")):
        verdict = agent_helped(
            by_method["agent"]["ttw"], by_method["random"]["ttw"], by_method["cost"]["ttw"]
        )
        # A verdict on an incomplete summary may change once the noisy records are measured again.
        summary["verdict"] = {
            "helped": verdict.helped,
            "reasons": verdict.reasons,
            "provisional": unresolved != 0,
        }
    return summary


def write_summary(store: MeasurementStore, problem_key: str, summary: dict[str, Any]) -> Path:
    path = store.root / "results" / "search" / problem_id(PRIMARY[problem_key]) / "summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def remeasure(
    store: MeasurementStore,
    problem_key: str,
    measure: Callable[[Any], Any],
    keep_going: Callable[[], bool] = lambda: True,
    max_passes: int = 50,
) -> dict[str, Any]:
    """Measures again, with `measure(vs)`, every noisy timing that could still be the best.

    A noisy `ok` record within twice the best known quiet time is queued; with no quiet time yet,
    every noisy `ok` record is. The queue is worked through again and again, because a record
    that comes out noisy again stays queued, until it is empty, `keep_going()` is false (the
    measurement window closed) or `max_passes` passes are done. Returns the number of records
    measured, the number still waiting and the passes made.
    """
    problem = PRIMARY[problem_key]
    pid = problem_id(problem)
    logs = load_logs(store.root, pid)
    for log in logs:
        check_space(log, store)
    measured = 0
    passes = 0
    while passes < max_passes:
        store.refresh(pid)
        try:
            best_ns = best_known(store, pid, logs)[1]
        except ValueError:
            best_ns = 2**62
        queue = store.remeasure_queue(pid, best_ns)
        if not queue or (passes > 0 and not keep_going()):
            break
        by_key = {rec.key: rec for rec in store.effective_records(pid)}
        for key in queue:
            measure(validate_schedule(by_key[key].schedule, problem))
        measured += len(queue)
        passes += 1
        if not keep_going():
            break
    store.refresh(pid)
    try:
        best_ns = best_known(store, pid, logs)[1]
    except ValueError:
        best_ns = 2**62
    return {
        "queued": measured,
        "remaining": len(store.remeasure_queue(pid, best_ns)),
        "passes": passes,
    }
