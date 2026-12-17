"""The PyTorch baselines follow the timing protocol and record what they ran on.

The shapes are tiny and the time floor is off: these tests check the structure of the record, not
a speed.
"""

import pytest
import torch

from kernelforge.baseline import torch_bench, torch_moe
from kernelforge.baseline.torch_bench import bench_torch
from kernelforge.problems import (
    PRIMARY,
    SUPPLEMENTARY,
    AttentionProblem,
    GemmProblem,
    MoeProblem,
    problem_id,
)

FAST = {"min_seconds": 0.0, "min_repeats": 10}


def test_torch_bench_records_config():
    problem = GemmProblem(16, 16, 16, "none")
    result = bench_torch(problem, 2, **FAST)
    assert result["problem_id"] == problem_id(problem)
    assert result["threads"] == 2
    assert result["torch_version"] == torch.__version__
    assert result["torch_config"] == torch_bench.scrubbed_config()
    assert "Build settings" in result["torch_config"]
    assert result["protocol"] == {
        "warmup": 3,
        "min_repeats": 10,
        "min_seconds": 0.0,
        "max_repeats": 200,
        "clock": "time.perf_counter_ns",
        "inference_mode": True,
    }
    timing = result["variants"]["mm"]
    assert timing["repeats"] >= 10
    assert len(timing["samples_ns"]) == timing["repeats"]
    assert timing["min_ns"] <= timing["p25_ns"] <= timing["median_ns"] <= timing["p75_ns"]
    assert timing["cv"] >= 0.0


def test_torch_bench_leaves_the_thread_count_as_it_found_it():
    before = torch.get_num_threads()
    bench_torch(GemmProblem(8, 8, 8, "none"), 1, **FAST)
    assert torch.get_num_threads() == before


def test_torch_bench_time_floor_applies():
    result = bench_torch(GemmProblem(8, 8, 8, "none"), 1, min_seconds=0.05, min_repeats=10)
    timing = result["variants"]["mm"]
    assert sum(timing["samples_ns"]) >= 0.05 * 1e9 or timing["repeats"] == 200


def test_gemm_with_an_epilogue_times_bias_and_gelu():
    result = bench_torch(GemmProblem(16, 16, 16, "bias_gelu"), 1, **FAST)
    assert set(result["variants"]) == {"addmm_gelu"}


def test_attention_runs_sdpa_and_the_naive_version():
    for causal in (False, True):
        result = bench_torch(AttentionProblem(2, 16, 8, causal), 1, **FAST)
        assert set(result["variants"]) == {"sdpa", "naive"}


def test_moe_runs_the_reference_implementation():
    result = bench_torch(MoeProblem(16, 8, 12, 4, 2, "none"), 1, **FAST)
    assert set(result["variants"]) == {"moe_forward"}
    assert result["labels"]["moe_forward"].startswith("hand-written")


def test_naive_attention_matches_sdpa():
    q, k, v = (torch.randn(1, 2, 16, 8) for _ in range(3))
    for causal in (False, True):
        naive = torch_bench.naive_attention(q, k, v, causal)
        reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
        torch.testing.assert_close(naive, reference, rtol=1e-4, atol=1e-5)


def test_bad_thread_count_is_rejected():
    with pytest.raises(ValueError, match="threads"):
        bench_torch(GemmProblem(8, 8, 8, "none"), 0, **FAST)


def _share_with_expert_0(problem: MoeProblem) -> float:
    generator = torch.Generator().manual_seed(torch_bench.SEED)
    x, w_gate, gate_bias = torch_bench.moe_gate_inputs(problem, generator)
    idx, _ = torch_moe.route(x, w_gate, gate_bias, problem.top_k)
    return float((idx == 0).any(dim=1).float().mean())


def test_the_moe_baseline_routes_like_the_kernel_inputs():
    # Rule R4: W_gate ~ N(0,1)/sqrt(d). With it the 0.75 bias sends close to half of the tokens
    # to expert 0, as on the kernel's inputs (docs/benchmarks.md: 27.3% unskewed, 51.2% skewed).
    # The baseline draws its own inputs, so the shares are near those, not equal: 20.8% and
    # 44.8%. A W_gate three times too wide gave 27.3% on the skewed problem.
    assert 0.15 < _share_with_expert_0(PRIMARY["moe"]) < 0.35
    assert 0.40 < _share_with_expert_0(SUPPLEMENTARY["moe_skew"]) < 0.60
