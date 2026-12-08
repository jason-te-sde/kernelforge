import numpy as np

from kernelforge.problems import PRIMARY
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.cost_search import CostModelSearch
from kernelforge.search.state import SearchState, Trial
from search_fakes import HW, efficiency, ns_of


def trajectory(seed: int, n: int, **kwargs) -> list[str]:
    method = CostModelSearch(HW, efficiency(), "gemm", pool_size=60, **kwargs)
    state = SearchState(PRIMARY["gemm"])
    rng = np.random.default_rng(seed)
    hashes = []
    for i in range(n):
        raw = method.propose(state, rng)
        h = validate_schedule(raw, state.problem).hash
        hashes.append(h)
        state.add(Trial(i, raw, "ok", h, ns_of(h), None))
    return hashes


def test_cost_search_reproducible_with_fake_evaluator():
    first = trajectory(seed=1, n=25)
    assert first == trajectory(seed=1, n=25)
    assert len(set(first)) == 25  # never proposes a seen schedule


def test_cost_search_with_epsilon_zero_picks_the_lowest_prediction():
    method = CostModelSearch(HW, efficiency(), "gemm", pool_size=40, epsilon=0.0)
    state = SearchState(PRIMARY["gemm"])
    rng = np.random.default_rng(5)
    raw = method.propose(state, rng)
    assert method.last_meta["source"] == "model"
    # Re-draw the same pool and check that nothing in it predicts lower.
    from kernelforge.model.cost import predict
    from kernelforge.schedule.space import sample_raw

    rng = np.random.default_rng(5)
    rng.random()
    pool = [validate_schedule(sample_raw("gemm", rng), state.problem) for _ in range(40)]
    best = min(predict(v, HW, efficiency()).seconds for v in pool)
    assert method.last_meta["predicted_s"] == best
    assert validate_schedule(raw, state.problem).hash in {v.hash for v in pool}


def test_cost_search_refits_on_its_own_trials_every_ten():
    method = CostModelSearch(HW, efficiency(), "gemm", pool_size=30, refit_every=10)
    state = SearchState(PRIMARY["gemm"])
    rng = np.random.default_rng(2)
    for i in range(11):
        raw = method.propose(state, rng)
        h = validate_schedule(raw, state.problem).hash
        if i == 0:
            assert method.coeffs.compute == 1.0 and method.coeffs.bandwidth == 1.0
        state.add(Trial(i, raw, "ok", h, ns_of(h), None))
    assert (method.coeffs.compute, method.coeffs.bandwidth) != (1.0, 1.0)
