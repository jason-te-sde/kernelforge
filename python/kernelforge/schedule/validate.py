"""Validation, canonicalisation and hashing of schedules.

`validate_schedule` is the only way to obtain a `ValidatedSchedule`, so code that takes one knows
the schedule is well typed, inside its value sets, within the register budget and canonical.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic import ValidationError

from kernelforge.problems import GemmProblem, Problem
from kernelforge.schedule.types import GemmSchedule, Schedule

# kind -> (model, the problem class it applies to)
KINDS: dict[str, tuple[type[Schedule], type]] = {
    "gemm": (GemmSchedule, GemmProblem),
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
    _token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._token is not _TOKEN:
            raise TypeError("ValidatedSchedule is created only by validate_schedule()")


def register_vectors(mr: int, nr: int) -> int:
    """NEON registers a micro-kernel needs: accumulators, B vectors and A vectors."""
    return mr * nr // 4 + nr // 4 + (mr + 3) // 4


def canonicalize(s: Schedule, problem: Problem) -> Schedule:
    """Maps schedules that compile to the same kernel onto one representative."""
    changes: dict[str, object] = {}
    if s.prefetch == "off":
        changes["prefetch_distance"] = 1
    if s.threads == 1:
        changes["partition"] = "rows"
    if isinstance(problem, GemmProblem) and problem.epilogue == "none":
        changes["fuse_epilogue"] = False
    return s.model_copy(update=changes) if changes else s


def schedule_hash(s: Schedule) -> str:
    """The sha256 hex of the schedule's canonical JSON."""
    text = json.dumps(s.model_dump(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _constraint_errors(s: Schedule) -> list[str]:
    errors: list[str] = []
    if isinstance(s, GemmSchedule):
        needed = register_vectors(s.mr, s.nr)
        if needed > 32:
            errors.append(
                f"mr, nr: the register budget is 32 vectors but mr={s.mr}, nr={s.nr} needs {needed}"
            )
    return errors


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
