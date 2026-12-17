"""PyTorch CPU baselines, timed with the same protocol as the kernels (spec section 10).

GEMM is `torch.mm` (`torch.addmm` plus the tanh GELU when the problem has an epilogue). Attention
is `scaled_dot_product_attention` and, for reference, a naive matmul + softmax + matmul. MoE is the
hand-written PyTorch layer in `torch_moe`: PyTorch CPU has no fused MoE operator, so it is not an
optimised library operator, and the label says so.

The record carries `torch.__version__` and `torch.__config__.show()`, whose BLAS backend decides
how to read a GEMM number (on macOS it is usually Accelerate, which can use the matrix
coprocessor that NEON kernels cannot reach).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from kernelforge import paths
from kernelforge.baseline import torch_moe
from kernelforge.codegen.compile import scrub_paths
from kernelforge.problems import (
    AttentionProblem,
    GemmProblem,
    MoeProblem,
    Problem,
    problem_id,
)
from kernelforge.stats import summarize_samples

WARMUP = 3
MIN_REPEATS = 10
MIN_SECONDS = 0.5
MAX_REPEATS = 200
SEED = 1
# The gate bias of the skewed MoE problem (docs/benchmarks.md): half of the tokens use expert 0.
SKEW_BIAS = 0.75

LABELS = {
    "mm": "torch.mm",
    "addmm_gelu": "torch.addmm + GELU (tanh)",
    "sdpa": "torch.nn.functional.scaled_dot_product_attention",
    "naive": "naive matmul + softmax + matmul",
    "moe_forward": "hand-written PyTorch MoE layer (per-expert loop; not an optimised library "
    "operator)",
}


def scrubbed_config() -> str:
    """`torch.__config__.show()` with every absolute local path replaced by a placeholder."""
    return scrub_paths(torch.__config__.show(), repo=paths.repo_root(), home=Path.home())


def time_callable(
    fn: Callable[[], object],
    *,
    warmup: int = WARMUP,
    min_repeats: int = MIN_REPEATS,
    min_seconds: float = MIN_SECONDS,
    max_repeats: int = MAX_REPEATS,
) -> dict[str, Any]:
    """Warms `fn` up, then times it until `min_repeats` calls and `min_seconds` of timed work
    are done (at most `max_repeats`). Times are in ns, from the monotonic `perf_counter_ns`."""
    for _ in range(warmup):
        fn()
    samples: list[int] = []
    total = 0
    while len(samples) < max_repeats and (len(samples) < min_repeats or total < min_seconds * 1e9):
        start = time.perf_counter_ns()
        fn()
        elapsed = time.perf_counter_ns() - start
        samples.append(elapsed)
        total += elapsed
    return summarize_samples(samples)


def naive_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
) -> torch.Tensor:
    """softmax(q k^T / sqrt(d)) v with the score matrix materialised, as the unfused kernels do."""
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if causal:
        length = q.shape[-2]
        mask = torch.ones(length, length, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def _randn(shape: tuple[int, ...], generator: torch.Generator, scale: float = 1.0) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, dtype=torch.float32) * scale


def moe_gate_inputs(
    problem: MoeProblem, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """X, W_gate and the gate bias of a MoE problem, drawn first from `generator` (rule R4)."""
    x = _randn((problem.tokens, problem.d_model), generator)
    w_gate = _randn((problem.d_model, problem.experts), generator, 1.0 / math.sqrt(problem.d_model))
    gate_bias = torch.zeros(problem.experts)
    if problem.skew == "half_to_one":
        gate_bias[0] = SKEW_BIAS
    return x, w_gate, gate_bias


def _workloads(problem: Problem, seed: int) -> dict[str, Callable[[], object]]:
    generator = torch.Generator().manual_seed(seed)
    if isinstance(problem, GemmProblem):
        a = _randn((problem.m, problem.k), generator)
        b = _randn((problem.k, problem.n), generator, 1.0 / math.sqrt(problem.k))
        if problem.epilogue == "none":
            return {"mm": lambda: torch.mm(a, b)}
        bias = _randn((problem.n,), generator)
        return {"addmm_gelu": lambda: F.gelu(torch.addmm(bias, a, b), approximate="tanh")}
    if isinstance(problem, AttentionProblem):
        shape = (1, problem.heads, problem.seq_len, problem.head_dim)
        q, k, v = (_randn(shape, generator) for _ in range(3))
        return {
            "sdpa": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=problem.causal),
            "naive": lambda: naive_attention(q, k, v, problem.causal),
        }
    if isinstance(problem, MoeProblem):
        x, w_gate, gate_bias = moe_gate_inputs(problem, generator)
        w1 = _randn(
            (problem.experts, problem.d_model, problem.d_ff),
            generator,
            1 / math.sqrt(problem.d_model),
        )
        w2 = _randn(
            (problem.experts, problem.d_ff, problem.d_model), generator, 1 / math.sqrt(problem.d_ff)
        )
        return {
            "moe_forward": lambda: torch_moe.moe_forward(
                x, w_gate, gate_bias, w1, w2, problem.top_k
            )
        }
    raise TypeError(f"not a problem: {problem!r}")


def bench_torch(
    problem: Problem,
    threads: int,
    *,
    min_repeats: int = MIN_REPEATS,
    min_seconds: float = MIN_SECONDS,
    max_repeats: int = MAX_REPEATS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Times the PyTorch implementations of `problem` on `threads` threads.

    The protocol is the kernels': `torch.set_num_threads`, `torch.inference_mode()`, three warm-up
    calls, at least `min_repeats` timed calls and `min_seconds` of timed work, from
    `time.perf_counter_ns`. The thread count is put back afterwards.
    """
    if threads < 1:
        raise ValueError(f"threads must be at least 1, got {threads}")
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with torch.inference_mode():
            workloads = _workloads(problem, seed)
            variants = {
                name: time_callable(
                    fn,
                    min_repeats=min_repeats,
                    min_seconds=min_seconds,
                    max_repeats=max_repeats,
                )
                for name, fn in workloads.items()
            }
    finally:
        torch.set_num_threads(previous)
    config = scrubbed_config()
    return {
        "problem_id": problem_id(problem),
        "threads": threads,
        "torch_version": torch.__version__,
        "torch_config": config,
        "protocol": {
            "warmup": WARMUP,
            "min_repeats": min_repeats,
            "min_seconds": min_seconds,
            "max_repeats": max_repeats,
            "clock": "time.perf_counter_ns",
            "inference_mode": True,
        },
        "labels": {name: LABELS[name] for name in variants},
        "variants": variants,
    }
