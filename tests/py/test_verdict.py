import pytest

from kernelforge.search.verdict import agent_helped


def test_verdict_rules():
    helped = agent_helped([10, 20, 101], [50, 60, 70], [40, 45, 90])
    assert helped.helped
    assert all(r.startswith("pass") for r in helped.reasons)
    not_helped = agent_helped([10, 80, 90], [50, 60, 70], [40, 45, 90])
    assert not not_helped.helped
    assert any(r.startswith("fail") and "80" in r for r in not_helped.reasons)


def test_verdict_ties_are_not_help():
    assert not agent_helped([50, 50, 50], [50, 50, 50], [50, 50, 50]).helped


def test_verdict_needs_runs_of_every_method():
    with pytest.raises(ValueError):
        agent_helped([], [1], [1])
