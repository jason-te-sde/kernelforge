"""Cost-model search: rank a pool of random schedules by predicted time, try the best."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from kernelforge.model.cost import Coeffs, predict, refit
from kernelforge.model.hardware import Hardware, MicroEfficiency
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import ScheduleError, validate_schedule
from kernelforge.search.state import SearchState, unseen_sample


class CostModelSearch:
    """Epsilon-greedy over the cost model.

    Each trial draws `u = rng.random()`. Below `epsilon` it returns a random unseen schedule.
    Otherwise it draws `pool_size` raw samples, validates them, drops seen hashes and returns the
    one with the lowest predicted seconds, ties going to the lowest hash. Every `refit_every`
    trials the two coefficients are refit on this run's own ok trials (rule R13), so a run needs
    nothing but its own history and replays exactly.
    """

    name = "cost"

    def __init__(
        self,
        hw: Hardware,
        eff: MicroEfficiency,
        kind: str,
        pool_size: int = 2000,
        epsilon: float = 0.1,
        refit_every: int = 10,
        fixed: Mapping[str, object] | None = None,
        expert_counts: Sequence[int] | None = None,
    ) -> None:
        self.hw = hw
        self.eff = eff
        self.kind = kind
        self.pool_size = pool_size
        self.epsilon = epsilon
        self.refit_every = refit_every
        self.fixed = dict(fixed or {})
        self.expert_counts = expert_counts
        self.coeffs = Coeffs()
        self.last_meta: dict[str, Any] = {}

    def _refit(self, state: SearchState) -> None:
        observations = [
            (validate_schedule(t.raw, state.problem), t.median_ns * 1e-9)
            for t in state.trials
            if t.status == "ok" and t.raw is not None and t.median_ns
        ]
        if self.expert_counts is None:
            self.coeffs = refit(observations, self.hw, self.eff)
        else:
            self.coeffs = refit(observations, self.hw, self.eff, self.expert_counts)

    def propose(self, state: SearchState, rng: np.random.Generator) -> dict[str, Any]:
        n = len(state.trials)
        if n > 0 and n % self.refit_every == 0:
            self._refit(state)
        if rng.random() < self.epsilon:
            self.last_meta = {"source": "random"}
            return unseen_sample(self.kind, rng, state, self.fixed)
        best: tuple[float, str, dict[str, Any]] | None = None
        pooled: set[str] = set()
        for _ in range(self.pool_size):
            raw = sample_raw(self.kind, rng, self.fixed)
            try:
                vs = validate_schedule(raw, state.problem)
            except ScheduleError:
                continue
            if vs.hash in state.seen_hashes or vs.hash in pooled:
                continue
            pooled.add(vs.hash)
            seconds = predict(vs, self.hw, self.eff, self.coeffs, self.expert_counts).seconds
            if best is None or (seconds, vs.hash) < best[:2]:
                best = (seconds, vs.hash, raw)
        if best is None:  # every draw was already seen
            self.last_meta = {"source": "random"}
            return unseen_sample(self.kind, rng, state, self.fixed)
        self.last_meta = {
            "source": "model",
            "predicted_s": best[0],
            "coeffs": [self.coeffs.compute, self.coeffs.bandwidth],
        }
        return best[2]
