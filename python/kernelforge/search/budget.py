"""The trial budget of one search run."""

from __future__ import annotations


class BudgetExceeded(RuntimeError):
    """A trial was requested after the budget was spent."""


class Budget:
    """Counts trials. Duplicates and invalid proposals consume a trial like any other."""

    def __init__(self, trials: int = 100) -> None:
        if trials < 1:
            raise ValueError(f"a budget needs at least one trial, got {trials}")
        self.trials = trials
        self.used = 0

    def consume(self) -> None:
        if self.used >= self.trials:
            raise BudgetExceeded(
                f"trial {self.used + 1} exceeds the budget of {self.trials} trials"
            )
        self.used += 1

    @property
    def remaining(self) -> int:
        return self.trials - self.used
