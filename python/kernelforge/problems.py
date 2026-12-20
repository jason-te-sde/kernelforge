"""The problems kernelforge tunes: GEMM, attention and mixture-of-experts shapes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class GemmProblem:
    """C = epilogue(A B) with A m x k and B k x n, fp32, row-major."""

    m: int
    n: int
    k: int
    epilogue: Literal["none", "bias", "bias_gelu"]


@dataclass(frozen=True)
class AttentionProblem:
    """Forward attention, batch 1: heads x seq_len x head_dim."""

    heads: int
    seq_len: int
    head_dim: int
    causal: bool


@dataclass(frozen=True)
class MoeProblem:
    """A Mixtral-style mixture-of-experts layer."""

    tokens: int
    d_model: int
    d_ff: int
    experts: int
    top_k: int
    skew: Literal["none", "half_to_one"]


Problem = GemmProblem | AttentionProblem | MoeProblem


def problem_id(p: Problem) -> str:
    """A stable, file-name-safe id, e.g. `gemm-2048x2048x2048-none` (m x n x k)."""
    if isinstance(p, GemmProblem):
        return f"gemm-{p.m}x{p.n}x{p.k}-{p.epilogue}"
    if isinstance(p, AttentionProblem):
        mask = "causal" if p.causal else "noncausal"
        return f"attention-h{p.heads}-l{p.seq_len}-d{p.head_dim}-{mask}"
    if isinstance(p, MoeProblem):
        return f"moe-t{p.tokens}-d{p.d_model}-f{p.d_ff}-e{p.experts}-k{p.top_k}-{p.skew}"
    raise TypeError(f"not a problem: {p!r}")


def to_json(p: Problem) -> dict[str, object]:
    """The problem as kf-bench reads it: the ABI field names, plus `op` (and `skew` for MoE)."""
    if isinstance(p, GemmProblem):
        return {"op": "gemm", "m": p.m, "n": p.n, "k": p.k, "epilogue": p.epilogue}
    if isinstance(p, AttentionProblem):
        return {
            "op": "attention",
            "heads": p.heads,
            "seq_len": p.seq_len,
            "head_dim": p.head_dim,
            "causal": p.causal,
        }
    if isinstance(p, MoeProblem):
        return {
            "op": "moe",
            "tokens": p.tokens,
            "d_model": p.d_model,
            "d_ff": p.d_ff,
            "experts": p.experts,
            "top_k": p.top_k,
            "skew": p.skew,
        }
    raise TypeError(f"not a problem: {p!r}")


PRIMARY: dict[str, Problem] = {
    "gemm": GemmProblem(2048, 2048, 2048, "none"),
    "gemm_mlp": GemmProblem(512, 4096, 1024, "bias_gelu"),
    "attention": AttentionProblem(8, 2048, 64, False),
    "moe": MoeProblem(1024, 1024, 2048, 8, 2, "none"),
}

SUPPLEMENTARY: dict[str, Problem] = {
    "attention_causal": AttentionProblem(8, 2048, 64, True),
    "attention_long": AttentionProblem(8, 4096, 64, False),
    "moe_skew": MoeProblem(1024, 1024, 2048, 8, 2, "half_to_one"),
}


def validation_shapes(p: Problem) -> tuple[Problem, ...]:
    """Small shapes that keep everything of `p` except its sizes.

    They exercise partial tiles, a one-element problem and K up to 300 (below the largest kc,
    512). For MoE every d and d_ff is off the register tile and the last d_ff is above the
    smallest nc, so partial tiles, the scalar tails and experts that span several n blocks are
    all reached.
    """
    if isinstance(p, GemmProblem):
        return tuple(
            replace(p, m=m, n=n, k=k) for m, n, k in ((1, 1, 1), (7, 13, 5), (129, 67, 300))
        )
    if isinstance(p, AttentionProblem):
        return tuple(
            replace(p, heads=h, seq_len=length) for h, length in ((1, 1), (2, 17), (3, 130))
        )
    if isinstance(p, MoeProblem):
        return tuple(
            replace(p, tokens=t, d_model=d, d_ff=f)
            for t, d, f in ((1, 13, 19), (7, 18, 41), (129, 67, 300))
        )
    raise TypeError(f"not a problem: {p!r}")
