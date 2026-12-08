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


def test_second_clause_binds_when_there_are_fewer_than_three_agent_runs():
    # The medians (55) beat both baselines, but only one of the two runs beats the random median.
    result = agent_helped([10, 100], [60, 61, 62], [70, 71, 72])
    assert result.helped is False
    assert any(r.startswith("fail") and "at least 2" in r for r in result.reasons)
    assert agent_helped([10], [60, 61, 62], [70, 71, 72]).helped is False


def test_with_three_or_more_agent_runs_the_median_clause_implies_the_second():
    # Pinned so nobody "fixes" the rule: for n >= 3 runs, a median below the random median
    # already means at least two runs are below it.
    import itertools

    values = [1, 2, 3, 4, 5, 6]
    for n in (3, 4, 5):
        for agent in itertools.combinations_with_replacement(values, n):
            result = agent_helped(list(agent), [3, 4, 5], [100, 100, 100])
            first = result.reasons[0].startswith("pass")
            assert (not first) or result.helped
