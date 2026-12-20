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


def test_cost_search_pool_drops_seen_schedules_when_draws_collide():
    import pytest

    from test_random_search import TINY

    method = CostModelSearch(HW, efficiency(), "gemm", pool_size=50, epsilon=0.0, fixed=TINY)
    state = SearchState(PRIMARY["gemm"])
    rng = np.random.default_rng(0)
    seen = []
    for i in range(4):
        raw = method.propose(state, rng)
        h = validate_schedule(raw, state.problem).hash
        assert h not in seen
        seen.append(h)
        state.add(Trial(i, raw, "ok", h, ns_of(h), None))
    with pytest.raises(ValueError, match="exhausted"):
        method.propose(state, rng)


def sources(epsilon: float, n: int = 30) -> list[str]:
    method = CostModelSearch(HW, efficiency(), "gemm", pool_size=20, epsilon=epsilon)
    state = SearchState(PRIMARY["gemm"])
    rng = np.random.default_rng(4)
    out = []
    for i in range(n):
        raw = method.propose(state, rng)
        out.append(method.last_meta["source"])
        h = validate_schedule(raw, state.problem).hash
        state.add(Trial(i, raw, "ok", h, ns_of(h), None))
    return out


def test_epsilon_one_is_always_random_and_epsilon_zero_never():
    assert set(sources(1.0)) == {"random"}
    assert "random" not in sources(0.0)
    mixed = sources(0.5, n=60)
    assert 10 < mixed.count("random") < 50


def test_refit_happens_exactly_at_trials_10_20_30(monkeypatch):
    from kernelforge.search import cost_search

    observed = []
    real = cost_search.refit

    def spy(observations, hw, eff):
        observed.append(len(observations))
        return real(observations, hw, eff)

    monkeypatch.setattr(cost_search, "refit", spy)
    method = CostModelSearch(HW, efficiency(), "gemm", pool_size=20, refit_every=10)
    state = SearchState(PRIMARY["gemm"])
    rng = np.random.default_rng(6)
    at_trial = []
    for i in range(35):
        before = len(observed)
        raw = method.propose(state, rng)
        if len(observed) > before:
            at_trial.append(i)
        h = validate_schedule(raw, state.problem).hash
        state.add(Trial(i, raw, "ok", h, ns_of(h), None))
    assert at_trial == [10, 20, 30]
    assert observed == [10, 20, 30]  # each refit sees exactly the trials so far


def test_coefficients_stay_default_before_the_first_refit():
    method = CostModelSearch(HW, efficiency(), "gemm", pool_size=20, refit_every=10)
    state = SearchState(PRIMARY["gemm"])
    rng = np.random.default_rng(6)
    for i in range(10):
        raw = method.propose(state, rng)
        assert (method.coeffs.compute, method.coeffs.bandwidth) == (1.0, 1.0)
        h = validate_schedule(raw, state.problem).hash
        state.add(Trial(i, raw, "ok", h, ns_of(h), None))
