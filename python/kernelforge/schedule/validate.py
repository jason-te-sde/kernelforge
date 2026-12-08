"""Validation, canonicalisation and hashing of schedules.

`validate_schedule` is the only way to obtain a `ValidatedSchedule`, so code that takes one knows
the schedule is well typed, inside its value sets, within the register budget and canonical.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import InitVar, dataclass

from pydantic import ValidationError

from kernelforge.problems import AttentionProblem, GemmProblem, MoeProblem, Problem
from kernelforge.schedule.types import (
    AttentionSchedule,
    GemmSchedule,
    MoeSchedule,
    Schedule,
    UnfusedAttentionSchedule,
)

# kind -> (model, the problem class it applies to)
KINDS: dict[str, tuple[type[Schedule], type]] = {
    "gemm": (GemmSchedule, GemmProblem),
    "attention": (AttentionSchedule, AttentionProblem),
    "attention_unfused": (UnfusedAttentionSchedule, AttentionProblem),
    "moe": (MoeSchedule, MoeProblem),
}

_TOKEN = object()


class ScheduleError(ValueError):
    """A schedule that cannot be used. Every message names the field at fault."""

    def __init__(self, messages: list[str]):
        super().__init__("; ".join(messages))
        self.messages = messages


@dataclass(frozen=True)
class ValidatedSchedule:
    """A canonical schedule for a problem. Only `validate_schedule` constructs one."""

    schedule: Schedule
    problem: Problem
    hash: str
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("ValidatedSchedule is created only by validate_schedule()")


def register_vectors(mr: int, nr: int) -> int:
    """NEON registers a micro-kernel needs: accumulators, B vectors and A vectors."""
    return mr * nr // 4 + nr // 4 + (mr + 3) // 4


def _canonical_gemm(s: GemmSchedule) -> GemmSchedule:
    changes: dict[str, object] = {}
    if s.prefetch == "off":
        changes["prefetch_distance"] = 1
    if s.threads == 1:
        changes["partition"] = "rows"
    return s.model_copy(update=changes) if changes else s


def canonicalize(s: Schedule, problem: Problem) -> Schedule:
    """Maps schedules that compile to the same kernel onto one representative."""
    if isinstance(s, AttentionSchedule):
        return s.model_copy(update={"partition": "heads"}) if s.threads == 1 else s
    if isinstance(s, MoeSchedule):
        # One task has one list of items: both partitions enumerate it in the same order.
        return s.model_copy(update={"partition": "by_expert"}) if s.threads == 1 else s
    if isinstance(s, UnfusedAttentionSchedule):
        # The products have no epilogue, so the flag is pinned to one value.
        inner = _canonical_gemm(s.gemm).model_copy(update={"fuse_epilogue": True})
        return s.model_copy(update={"gemm": inner})
    canonical = _canonical_gemm(s)
    if isinstance(problem, GemmProblem) and problem.epilogue == "none":
        canonical = canonical.model_copy(update={"fuse_epilogue": False})
    return canonical


def schedule_hash(s: Schedule) -> str:
    """The sha256 hex of the schedule's canonical JSON."""
    text = json.dumps(s.model_dump(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _register_error(field: str, mr: int, nr: int) -> list[str]:
    needed = register_vectors(mr, nr)
    if needed > 32:
        return [f"{field}: the register budget is 32 vectors but mr={mr}, nr={nr} needs {needed}"]
    return []


def _constraint_errors(s: Schedule) -> list[str]:
    if isinstance(s, UnfusedAttentionSchedule):
        return _register_error("gemm.mr, gemm.nr", s.gemm.mr, s.gemm.nr)
    return _register_error("mr, nr", s.mr, s.nr)


def validate_schedule(raw: Mapping[str, object], problem: Problem) -> ValidatedSchedule:
    """Validates `raw` for `problem`; raises ScheduleError listing every problem found."""
    if "kind" not in raw:
        raise ScheduleError(["kind: missing; expected one of " + ", ".join(sorted(KINDS))])
    kind = raw["kind"]
    if not isinstance(kind, str) or kind not in KINDS:
        raise ScheduleError([f"kind: unknown kind {kind!r}; expected one of {sorted(KINDS)}"])
    model, problem_type = KINDS[kind]
    if not isinstance(problem, problem_type):
        raise ScheduleError(
            [f"kind: a {kind!r} schedule does not fit a {type(problem).__name__} problem"]
        )
    try:
        schedule = model.model_validate(dict(raw))
    except ValidationError as error:
        raise ScheduleError(
            [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()]
        ) from None
    errors = _constraint_errors(schedule)
    if errors:
        raise ScheduleError(errors)
    canonical = canonicalize(schedule, problem)
    return ValidatedSchedule(canonical, problem, schedule_hash(canonical), _token=_TOKEN)
