from kernelforge.search.cost_search import CostModelSearch
from kernelforge.search.random_search import RandomSearch
from kernelforge.search.replay import replay_proposals
from kernelforge.search.runner import RunSpec, read_log, run_search
from search_fakes import HW, FakeEvaluator, efficiency


def test_replay_matches_log_for_random(tmp_path):
    spec = RunSpec("random-gemm-s2", "random", "gemm", 2, None, 30)
    path = run_search(spec, RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    logged = [t.schedule_hash for t in read_log(path).trials]
    assert replay_proposals(path, RandomSearch("gemm")) == logged


def test_replay_matches_log_for_cost(tmp_path):
    def method():
        return CostModelSearch(HW, efficiency(), "gemm", pool_size=40)

    spec = RunSpec("cost-gemm-s1", "cost", "gemm", 1, None, 25)
    path = run_search(spec, method(), FakeEvaluator(), tmp_path)
    logged = [t.schedule_hash for t in read_log(path).trials]
    assert replay_proposals(path, method()) == logged


def test_replay_with_another_method_differs(tmp_path):
    spec = RunSpec("random-gemm-s2", "random", "gemm", 2, None, 12)
    path = run_search(spec, RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    logged = [t.schedule_hash for t in read_log(path).trials]
    assert replay_proposals(path, RandomSearch("gemm", fixed={"threads": 8})) != logged


def test_replay_refuses_a_method_of_another_kind(tmp_path):
    import pytest

    spec = RunSpec("random-gemm-s2", "random", "gemm", 2, None, 4)
    path = run_search(spec, RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    other = RandomSearch("gemm")
    other.kind = "attention"
    with pytest.raises(ValueError, match="kind"):
        replay_proposals(path, other)
