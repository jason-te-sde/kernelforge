"""Uniform random search without replacement (rule R8)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from kernelforge.search.state import SearchState, unseen_sample


class RandomSearch:
    name = "random"

    def __init__(self, kind: str, fixed: Mapping[str, object] | None = None) -> None:
        self.kind = kind
        self.fixed = dict(fixed or {})
        self.last_meta: dict[str, Any] = {}

    def propose(self, state: SearchState, rng: np.random.Generator) -> dict[str, Any]:
        return unseen_sample(self.kind, rng, state, self.fixed)
