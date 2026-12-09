"""The best-known schedule of every problem, and the list the headline windows re-measure.

The best-known schedule of a primary problem is the one `analysis.best_known` computes from the
search logs of the problem's default schedule kind and the quiet effective times in the store
(`docs/search.md`, "Definitions"). A supplementary problem is not searched: it is measured with
the best schedule of its primary problem, and it has a best only once that measurement exists in
the store as a quiet record. A problem without results is reported as skipped with the reason;
nothing is ever invented.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from kernelforge.evaluator.store import MeasurementStore
from kernelforge.problems import PRIMARY, SUPPLEMENTARY, Problem, problem_id
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search import analysis
from kernelforge.search.runner import RunLog
from kernelforge.search.state import kind_of

SUPPLEMENTARY_PARENT = {
    "attention_causal": "attention",
    "attention_long": "attention",
    "moe_skew": "moe",
}
TOP_PER_METHOD = 5


@dataclass(frozen=True)
class Best:
    problem_key: str
    problem_id: str
    kind: str
    schedule_hash: str
    raw: dict[str, Any]
    median_ns: int
    source: Literal["search", "parent"]


@dataclass(frozen=True)
class Entry:
    """One kernel of the headline list. `roles` says why it is there, the first one first."""

    id: str
    problem_key: str
    kind: str
    schedule_hash: str
    raw: dict[str, Any]
    roles: tuple[str, ...]

    @property
    def problem(self) -> Problem:
        return all_problems()[self.problem_key]


def all_problems() -> dict[str, Problem]:
    return {**PRIMARY, **SUPPLEMENTARY}


def _raw_of(logs: list[RunLog], schedule_hash: str) -> dict[str, Any]:
    for log in logs:
        for trial in log.trials:
            if trial.schedule_hash == schedule_hash and trial.raw is not None:
                return dict(trial.raw)
    raise AssertionError(f"schedule {schedule_hash} is in no logged trial")


def _search_logs(store: MeasurementStore, key: str, kind: str | None = None) -> list[RunLog]:
    problem = PRIMARY[key]
    wanted = kind if kind is not None else kind_of(problem)
    return [
        log
        for log in analysis.load_logs(store.root, problem_id(problem))
        if analysis.log_kind(log) == wanted
    ]


def _best_of(store: MeasurementStore, key: str, logs: list[RunLog], kind: str) -> Best | None:
    pid = problem_id(PRIMARY[key])
    try:
        schedule_hash, ns = analysis.best_known(store, pid, logs)
    except ValueError as error:
        if "no quiet ok measurement" in str(error):
            return None
        raise
    return Best(key, pid, kind, schedule_hash, _raw_of(logs, schedule_hash), ns, "search")


def find_best(
    store: MeasurementStore, root: Path | None = None
) -> tuple[dict[str, Best], dict[str, str]]:
    """The best schedule of every primary and supplementary problem that has one, and the reason
    for each that does not."""
    found: dict[str, Best] = {}
    skipped: dict[str, str] = {}
    for key, problem in PRIMARY.items():
        pid = problem_id(problem)
        logs = _search_logs(store, key)
        if not logs:
            skipped[key] = f"no search logs under results/search/{pid}"
            continue
        result = _best_of(store, key, logs, kind_of(problem))
        if result is None:
            skipped[key] = f"no quiet ok measurement among the logged trials of {pid}"
            continue
        found[key] = result
    for key, problem in SUPPLEMENTARY.items():
        parent = SUPPLEMENTARY_PARENT[key]
        pid = problem_id(problem)
        if parent not in found:
            skipped[key] = f"its parent problem {parent!r} has no best-known schedule yet"
            continue
        vs = validate_schedule(found[parent].raw, problem)
        ns = analysis.effective_ns(store, pid, vs.hash)
        if ns is None:
            skipped[key] = (
                f"no quiet measurement of the best schedule of {parent!r} on {pid} yet "
                "(the headline windows take it)"
            )
            continue
        found[key] = Best(key, pid, found[parent].kind, vs.hash, found[parent].raw, ns, "parent")
    return found, skipped


def _top(
    store: MeasurementStore, pid: str, logs: list[RunLog], count: int
) -> list[tuple[str, dict[str, Any]]]:
    seen: dict[str, int] = {}
    for log in logs:
        for trial in log.trials:
            if trial.status != "ok" or trial.schedule_hash is None:
                continue
            ns = analysis.effective_ns(store, pid, trial.schedule_hash)
            if ns is not None:
                seen[trial.schedule_hash] = ns
    ranked = sorted(seen, key=lambda h: (seen[h], h))[:count]
    return [(h, _raw_of(logs, h)) for h in ranked]


def plan_entries(
    store: MeasurementStore, root: Path | None = None
) -> tuple[list[Entry], dict[str, str]]:
    """The kernels a headline window re-measures, in the fixed order it times them.

    Per primary problem: the best-known schedule, then the top five of each method, then the
    fused and unfused bests of the fusion pairs (GEMM + bias + GELU, and attention). Then the
    parent's best on each supplementary problem. A schedule that has several reasons to be there
    appears once, with all its roles. Also returns the problems left out, with the reason.
    """
    found, skipped = find_best(store, root)
    order: list[tuple[str, str]] = []  # (problem key, schedule hash) in first-seen order
    entries: dict[tuple[str, str], dict[str, Any]] = {}

    def add(key: str, kind: str, schedule_hash: str, raw: dict[str, Any], role: str) -> None:
        slot = entries.get((key, schedule_hash))
        if slot is None:
            slot = {"kind": kind, "raw": raw, "roles": []}
            entries[(key, schedule_hash)] = slot
            order.append((key, schedule_hash))
        if role not in slot["roles"]:
            slot["roles"].append(role)

    for key, problem in PRIMARY.items():
        if key not in found:
            continue
        pid = problem_id(problem)
        kind = kind_of(problem)
        top = found[key]
        add(key, kind, top.schedule_hash, top.raw, "best")
        logs = _search_logs(store, key)
        for method in sorted({log.header["method"] for log in logs}):
            method_logs = [log for log in logs if log.header["method"] == method]
            for schedule_hash, raw in _top(store, pid, method_logs, TOP_PER_METHOD):
                add(key, kind, schedule_hash, raw, f"top5:{method}")
        if key == "gemm_mlp":
            for fused, role in ((True, "fused_best"), (False, "unfused_best")):
                group = [log for log in logs if log.header["fixed"].get("fuse_epilogue") is fused]
                result = _best_of(store, key, group, kind) if group else None
                if result is not None:
                    add(key, kind, result.schedule_hash, result.raw, role)
        if key == "attention":
            add(key, kind, top.schedule_hash, top.raw, "fused_best")
            unfused_logs = _search_logs(store, key, "attention_unfused")
            result = (
                _best_of(store, key, unfused_logs, "attention_unfused") if unfused_logs else None
            )
            if result is not None:
                add(key, "attention_unfused", result.schedule_hash, result.raw, "unfused_best")
    for key in SUPPLEMENTARY:
        parent = found.get(SUPPLEMENTARY_PARENT[key])
        if parent is None:
            continue
        vs = validate_schedule(parent.raw, SUPPLEMENTARY[key])
        add(key, parent.kind, vs.hash, parent.raw, "parent_best")
        skipped.pop(key, None)  # measured by the window, so it is not left out of the plan
    return [
        Entry(
            f"{key}-{schedule_hash[:12]}",
            key,
            entries[(key, schedule_hash)]["kind"],
            schedule_hash,
            entries[(key, schedule_hash)]["raw"],
            tuple(entries[(key, schedule_hash)]["roles"]),
        )
        for key, schedule_hash in order
    ], skipped
