import pytest

from kernelforge.search.budget import Budget, BudgetExceeded


def test_budget_refuses_101st():
    budget = Budget()
    for _ in range(100):
        budget.consume()
    assert budget.used == 100
    with pytest.raises(BudgetExceeded, match="101"):
        budget.consume()
    assert budget.used == 100


def test_budget_needs_a_positive_size():
    with pytest.raises(ValueError):
        Budget(0)
