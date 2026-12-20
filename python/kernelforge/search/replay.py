"""Replays a logged run through a method: the same observations must give the same proposals."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kernelforge.schedule.validate import ScheduleError, validate_schedule
from kernelforge.search.runner import read_log, replay
from kernelforge.search.state import Method, SearchState, kind_of, problem_for_id

INVALID = "invalid"


def replay_proposals(log_path: Path | str, method: Method) -> list[str]:
    """The schedule hash `method` proposes at each logged trial, given the logged observations
    before it. A proposal that fails validation is reported as "invalid"."""
    log = read_log(log_path)
    state = SearchState(problem_for_id(log.header["problem_id"]))
    kind = log.header.get("kind") or kind_of(state.problem)
    if getattr(method, "kind", kind) != kind:
        raise ValueError(
            f"{log.path.name}: the log ran kind {kind!r}, the method searches "
            f"{getattr(method, 'kind', None)!r}"
        )
    rng = np.random.default_rng(log.header["seed"])
    hashes = []
    for raw in replay(method, state, rng, log.trials):
        try:
            hashes.append(validate_schedule(raw, state.problem).hash)
        except ScheduleError:
            hashes.append(INVALID)
    return hashes
