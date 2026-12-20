"""Runs a search method against an evaluator and keeps an append-only JSONL log.

A log is a header line followed by one line per trial. It is written one complete line at a time,
so a killed run leaves a log that the next run continues from. Methods are deterministic given the
trials so far and the seed, so resuming replays the logged trials through the method to bring its
random stream and its state back to where they were.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from kernelforge import paths
from kernelforge.agent.client import TransientApiError
from kernelforge.jsonl import trim_partial_line
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.schedule.space import space_hash
from kernelforge.schedule.validate import ScheduleError, validate_schedule
from kernelforge.search.budget import Budget
from kernelforge.search.state import (
    INVALID_PROPOSAL,
    Method,
    SearchState,
    Trial,
    kind_of,
    kinds_of,
)

# Header fields that identify a run. The others (commit, start time) legitimately differ when a
# run is resumed in a later window.
IDENTITY_FIELDS = (
    "run_id",
    "method",
    "problem_id",
    "kind",
    "seed",
    "model",
    "budget",
    "fixed",
    "space_hash",
    "prompt_hash",
    "experiment",
)


# A run is incomplete when more than this share of its backend calls failed (spec 7.1).
MAX_FAILURE_SHARE = 0.05
_MODEL_ID = re.compile(r"[A-Za-z0-9._-]+")


class EvaluatorLike(Protocol):
    def evaluate(self, vs: Any) -> Any: ...


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    method_name: str
    problem_key: str
    seed: int | None
    model: str | None
    budget: int = 100
    fixed: dict[str, Any] | None = None
    kind: str | None = None  # the schedule kind searched; None is the problem's default


@dataclass(frozen=True)
class RunLog:
    path: Path
    header: dict[str, Any]
    trials: list[Trial]


def make_run_id(
    method: str,
    problem_key: str,
    *,
    seed: int | None = None,
    model: str | None = None,
    round_: int | None = None,
    fixed: Mapping[str, Any] | None = None,
    smoke: bool = False,
    kind: str | None = None,
) -> str:
    """`<method>-<problem_key>-s<seed>` plus `-kind-<kind>` when the run searches a kind other
    than the problem's default (so the logs of two kinds never collide) and `-fix-<k>-<v>` per
    fixed parameter, or `agent-<problem_key>-<model>-r<round>` for an agent run, and
    `agent-<problem_key>-<model>-smoke` for its smoke run (which has no round, so it can never
    collide with an experiment run)."""
    if smoke and method != "agent":
        raise ValueError("only an agent run has a smoke variant")
    if method == "agent":
        if model is None or (round_ is None and not smoke):
            raise ValueError("an agent run id needs a model and a round")
        if not _MODEL_ID.fullmatch(model):
            raise ValueError(
                f"model id {model!r} has characters outside [A-Za-z0-9._-]: it becomes a file name"
            )
        base = f"agent-{problem_key}-{model}-" + ("smoke" if smoke else f"r{round_}")
    else:
        if seed is None:
            raise ValueError(f"a {method} run id needs a seed")
        base = f"{method}-{problem_key}-s{seed}"
    if kind is not None:
        base += f"-kind-{kind}"
    for name in sorted(fixed or {}):
        value = str(fixed[name]).lower()  # type: ignore[index]
        base += f"-fix-{name}-{value}"
    return base


def _repo_commit() -> str:
    try:
        done = subprocess.run(
            ["git", "-C", str(paths.repo_root()), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return done.stdout.strip()


def read_log(path: Path | str) -> RunLog:
    """Parses a log. A trailing line without its newline is a write that was cut short: ignored."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    complete = lines[:-1]  # the last element is "" or an incomplete line
    if not complete:
        raise ValueError(f"{path.name}: the log has no header line")
    header = json.loads(complete[0])
    trials = [Trial.from_json(json.loads(line)) for line in complete[1:] if line.strip()]
    return RunLog(path, header, trials)


def _append(path: Path, record: Mapping[str, Any]) -> None:
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    with open(path, "ab") as out:
        out.write(line.encode("utf-8"))
        out.flush()
        os.fsync(out.fileno())


def mark_log(path: Path, **fields: Any) -> None:
    """Adds fields to a log's header line (for example `discarded` or `incomplete`).

    The marks are not identity fields, so a marked log still resumes. The file is replaced in one
    step, so a kill leaves either the old header or the new one.
    """
    lines = path.read_bytes().split(b"\n")
    header = {**json.loads(lines[0]), **fields}
    lines[0] = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_bytes(b"\n".join(lines))
    os.replace(scratch, path)


def _header(spec: RunSpec, method: Method, pid: str, kind: str) -> dict[str, Any]:
    header = {
        "run_id": spec.run_id,
        "method": spec.method_name,
        "problem_id": pid,
        "kind": kind,
        "seed": spec.seed,
        "model": spec.model,
        "budget": spec.budget,
        "fixed": spec.fixed or {},
        "space_hash": space_hash(kind),
        "prompt_hash": getattr(method, "prompt_hash", None),
        "repo_commit": _repo_commit(),
        "started_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if hasattr(method, "experiment"):  # an agent run says whether it counts (smoke runs do not)
        header["experiment"] = bool(method.experiment)
    return header


def _check_header(existing: Mapping[str, Any], wanted: Mapping[str, Any], path: Path) -> None:
    for name in IDENTITY_FIELDS:
        if existing.get(name) != wanted.get(name):
            raise ValueError(
                f"{path.name}: the log's {name} is {existing.get(name)!r}, this run has "
                f"{wanted.get(name)!r}; refusing to continue a different experiment"
            )


def replay(method: Method, state: SearchState, rng: np.random.Generator, trials: list[Trial]):
    """Feeds logged trials back through `method`, yielding the raw schedule it proposes for each.

    After the last trial the method, the state and the random stream are where they were when the
    log's last line was written.
    """
    for trial in trials:
        yield method.propose(state, rng)
        state.add(trial)


def _evaluate(
    index: int,
    raw: dict[str, Any],
    method: Method,
    state: SearchState,
    evaluator: EvaluatorLike,
) -> Trial:
    meta = dict(getattr(method, "last_meta", {}) or {})
    if INVALID_PROPOSAL in raw:  # the method gave up: log its reason, not a validator's
        return Trial(
            index, raw, "invalid", None, None, None, {**meta, "error": raw[INVALID_PROPOSAL]}
        )
    try:
        vs = validate_schedule(raw, state.problem)
    except ScheduleError as error:
        return Trial(index, raw, "invalid", None, None, None, {**meta, "error": str(error)})
    if vs.hash in state.seen_hashes:
        return Trial(index, raw, "duplicate", vs.hash, None, None, meta)
    result = evaluator.evaluate(vs)
    meta["quiet"] = result.quiet
    meta["truncated"] = result.truncated
    return Trial(index, raw, result.status, vs.hash, result.median_ns, result.record_id, meta)


def run_search(
    spec: RunSpec, method: Method, evaluator: EvaluatorLike, log_dir: Path | str
) -> Path:
    """Runs `method` for the spec's budget, resuming a log that already exists.

    A within-run repeat is logged as `duplicate` and consumes its trial without a measurement. A
    method that raises TransientApiError consumes no trial: the same index is asked again, and the
    failure is counted in that trial's `api_failures`. A failure is one backend call that failed
    after the backend's own retries; calls are the successful asks (`attempts` in each trial's
    meta, re-asks included) plus the failures. A run whose failures exceed 5% of its calls is
    marked `incomplete`, with `api_failures` and `api_calls` in its header. It stops early once
    the share is certain to exceed 5% however the rest goes, assuming at most
    `1 + method.max_reasks` calls per remaining trial.
    PausedOutsideWindow from the evaluator propagates after the last complete trial is logged; a
    later run resumes from there.
    """
    if spec.problem_key not in PRIMARY:
        raise ValueError(f"unknown problem {spec.problem_key!r}: one of {sorted(PRIMARY)}")
    problem = PRIMARY[spec.problem_key]
    pid = problem_id(problem)
    kind = spec.kind if spec.kind is not None else kind_of(problem)
    if kind not in kinds_of(problem):
        raise ValueError(
            f"{spec.run_id}: problem {spec.problem_key!r} is tuned by kinds "
            f"{list(kinds_of(problem))}, not {kind!r}"
        )
    method_kind = getattr(method, "kind", kind)
    if method_kind != kind:
        raise ValueError(
            f"{spec.run_id}: the method searches kind {method_kind!r} but problem "
            f"{spec.problem_key!r} is tuned by kind {kind!r}"
        )
    header = _header(spec, method, pid, kind)
    log_path = Path(log_dir) / f"{spec.run_id}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    state = SearchState(problem)
    rng = np.random.default_rng(spec.seed)
    budget = Budget(spec.budget)

    api_failures = 0
    api_ok_calls = 0
    max_calls_per_trial = 1 + getattr(method, "max_reasks", 0)
    if log_path.exists():
        trim_partial_line(log_path)
        existing = read_log(log_path)
        _check_header(existing.header, header, log_path)
        if existing.header.get("incomplete"):
            return log_path  # too many provider failures: it stays incomplete
        if len(existing.trials) > spec.budget:
            raise ValueError(f"{log_path.name}: the log holds more trials than the budget")
        api_failures = sum(t.meta.get("api_failures", 0) for t in existing.trials)
        api_ok_calls = sum(t.meta.get("attempts", 0) for t in existing.trials)
        for trial, proposed in zip(
            existing.trials, replay(method, state, rng, existing.trials), strict=True
        ):
            if proposed != trial.raw:
                raise ValueError(
                    f"{log_path.name}: trial {trial.index} was not reproduced by replaying "
                    "the method; the log was written by different code or settings"
                )
            budget.consume()
    else:
        _append(log_path, header)

    pending = 0  # provider failures at the trial being proposed
    while budget.used < spec.budget:
        index = len(state.trials)
        try:
            raw = method.propose(state, rng)
        except TransientApiError:
            # A provider failure is not a proposal: the same trial index is asked again.
            pending += 1
            api_failures += 1
            if api_failures > MAX_FAILURE_SHARE * (
                spec.budget * max_calls_per_trial + api_failures
            ):
                mark_log(
                    log_path,
                    incomplete=True,
                    api_failures=api_failures,
                    api_calls=api_ok_calls + api_failures,
                )
                return log_path
            continue
        budget.consume()
        trial = _evaluate(index, raw, method, state, evaluator)
        if pending:
            trial = replace(trial, meta={**trial.meta, "api_failures": pending})
            pending = 0
        api_ok_calls += trial.meta.get("attempts", 0)
        _append(log_path, trial.to_json())
        state.add(trial)
    if api_failures:
        calls = api_ok_calls + api_failures
        counts: dict[str, Any] = {"api_failures": api_failures, "api_calls": calls}
        if api_failures > MAX_FAILURE_SHARE * calls:
            counts["incomplete"] = True
        mark_log(log_path, **counts)
    return log_path


__all__ = [
    "EvaluatorLike",
    "RunLog",
    "RunSpec",
    "make_run_id",
    "mark_log",
    "read_log",
    "replay",
    "run_search",
]
