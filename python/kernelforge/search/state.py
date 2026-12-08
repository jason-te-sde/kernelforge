"""What a search method sees: the problem and the trials so far."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

from kernelforge.problems import (
    PRIMARY,
    SUPPLEMENTARY,
    AttentionProblem,
    GemmProblem,
    MoeProblem,
    Problem,
    problem_id,
)
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import ValidatedSchedule, validate_schedule

TrialStatus = Literal["ok", "invalid", "incorrect", "duplicate", "compile_error", "crash"]

# A method that cannot produce a schedule returns {INVALID_PROPOSAL: <reason>}; the runner logs an
# `invalid` trial carrying that reason.
INVALID_PROPOSAL = "__invalid__"

# Redraws allowed while looking for a schedule not yet seen in this run.
MAX_REDRAWS = 10000


@dataclass(frozen=True)
class Trial:
    index: int
    raw: dict[str, Any] | None
    status: TrialStatus
    schedule_hash: str | None
    median_ns: int | None
    record_id: str | None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Trial:
        return cls(**data)


@dataclass
class SearchState:
    problem: Problem
    trials: list[Trial] = field(default_factory=list)
    seen_hashes: set[str] = field(default_factory=set)

    def add(self, trial: Trial) -> None:
        self.trials.append(trial)
        if trial.schedule_hash is not None:
            self.seen_hashes.add(trial.schedule_hash)


class Method(Protocol):
    name: str

    def propose(self, state: SearchState, rng: np.random.Generator) -> dict[str, Any]: ...


def kinds_of(problem: Problem) -> tuple[str, ...]:
    """The schedule kinds that tune `problem`, the one it is searched with first.

    Attention has two: the fused kernel, and the unfused baseline whose own GEMM schedule is
    searched on the same problem (rule R6).
    """
    if isinstance(problem, GemmProblem):
        return ("gemm",)
    if isinstance(problem, AttentionProblem):
        return ("attention", "attention_unfused")
    if isinstance(problem, MoeProblem):
        return ("moe",)
    raise ValueError(f"no search is defined for {type(problem).__name__} yet")


def kind_of(problem: Problem) -> str:
    """The schedule kind that tunes `problem` by default."""
    return kinds_of(problem)[0]


def problem_for_id(pid: str) -> Problem:
    """The primary or supplementary problem with this id."""
    for problem in (*PRIMARY.values(), *SUPPLEMENTARY.values()):
        if problem_id(problem) == pid:
            return problem
    raise ValueError(f"unknown problem id {pid!r}")


def parse_fixed(kind: str, items: Sequence[str]) -> dict[str, Any]:
    """`name=value` strings as a dict of typed values, each one a member of its value set."""
    from kernelforge.schedule.space import VALUE_SETS

    if kind not in VALUE_SETS:
        raise ValueError(f"unknown schedule kind {kind!r}: expected one of {sorted(VALUE_SETS)}")
    fixed: dict[str, Any] = {}
    for item in items:
        name, separator, text = item.partition("=")
        if not separator:
            raise ValueError(f"--fix expects name=value, got {item!r}")
        if name not in VALUE_SETS[kind]:
            raise ValueError(f"--fix {name}: not a parameter of kind {kind!r}")
        matches = [v for v in VALUE_SETS[kind][name] if str(v).lower() == text.lower()]
        if not matches:
            raise ValueError(
                f"--fix {name}={text}: not in the value set {list(VALUE_SETS[kind][name])}"
            )
        fixed[name] = matches[0]
    return fixed


def unseen_sample(
    kind: str,
    rng: np.random.Generator,
    state: SearchState,
    fixed: Mapping[str, object] | None,
) -> dict[str, Any]:
    """A random schedule whose hash is not in `state.seen_hashes` (sampling without replacement)."""
    for _ in range(MAX_REDRAWS):
        raw = sample_raw(kind, rng, fixed)
        if validate_schedule(raw, state.problem).hash not in state.seen_hashes:
            return raw
    raise ValueError(
        f"no unseen {kind} schedule after {MAX_REDRAWS} draws with fixed={dict(fixed or {})}: "
        "the space is exhausted"
    )


def validated(raw: Mapping[str, object], state: SearchState) -> ValidatedSchedule:
    return validate_schedule(raw, state.problem)
