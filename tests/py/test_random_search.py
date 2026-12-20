import numpy as np

from kernelforge.problems import PRIMARY
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.random_search import RandomSearch
from kernelforge.search.state import SearchState, Trial


def drive(method, seed: int, n: int, problem_key: str = "gemm") -> list[str]:
    state = SearchState(PRIMARY[problem_key])
    rng = np.random.default_rng(seed)
    hashes = []
    for i in range(n):
        raw = method.propose(state, rng)
        h = validate_schedule(raw, state.problem).hash
        hashes.append(h)
        state.add(Trial(i, raw, "ok", h, 1000, None))
    return hashes


def test_random_search_no_repeats_and_reproducible():
    first = drive(RandomSearch("gemm"), seed=3, n=100)
    assert len(set(first)) == 100
    assert first == drive(RandomSearch("gemm"), seed=3, n=100)
    assert first != drive(RandomSearch("gemm"), seed=4, n=100)


def test_random_search_respects_fixed_parameters():
    method = RandomSearch("gemm", fixed={"threads": 4, "pack_a": False})
    state = SearchState(PRIMARY["gemm"])
    rng = np.random.default_rng(0)
    for _ in range(20):
        raw = method.propose(state, rng)
        assert raw["threads"] == 4 and raw["pack_a"] is False


# Everything fixed except pack_a and pack_b: a space of exactly four schedules, so every draw
# after the first few collides with a schedule already tried.
TINY = {
    "mr": 8,
    "nr": 8,
    "kc": 256,
    "mc": 128,
    "nc": 512,
    "outer_order": "jc_pc_ic",
    "inner_order": "jr_ir",
    "k_unroll": 4,
    "prefetch": "off",
    "prefetch_distance": 1,
    "threads": 1,
    "partition": "rows",
    "fuse_epilogue": False,
}


def test_random_search_never_repeats_when_draws_collide_and_reports_exhaustion():
    import pytest

    method = RandomSearch("gemm", fixed=TINY)
    state = SearchState(PRIMARY["gemm"])
    rng = np.random.default_rng(0)
    seen = []
    for i in range(4):
        raw = method.propose(state, rng)
        h = validate_schedule(raw, state.problem).hash
        assert h not in seen
        seen.append(h)
        state.add(Trial(i, raw, "ok", h, 1000, None))
    with pytest.raises(ValueError, match="exhausted"):
        method.propose(state, rng)
