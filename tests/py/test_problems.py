"""Problem descriptions: ids, JSON and the validation shapes."""

import pytest

from kernelforge.problems import (
    PRIMARY,
    SUPPLEMENTARY,
    AttentionProblem,
    GemmProblem,
    MoeProblem,
    problem_id,
    to_json,
    validation_shapes,
)


def test_problem_ids():
    assert problem_id(PRIMARY["gemm"]) == "gemm-2048x2048x2048-none"
    assert problem_id(PRIMARY["gemm_mlp"]) == "gemm-512x4096x1024-bias_gelu"
    assert problem_id(PRIMARY["attention"]) == "attention-h8-l2048-d64-noncausal"
    assert problem_id(PRIMARY["moe"]) == "moe-t1024-d1024-f2048-e8-k2-none"
    assert problem_id(SUPPLEMENTARY["attention_causal"]).endswith("-causal")
    assert problem_id(SUPPLEMENTARY["moe_skew"]).endswith("-half_to_one")


def test_to_json_uses_abi_field_names():
    assert to_json(GemmProblem(3, 5, 7, "bias")) == {
        "op": "gemm",
        "m": 3,
        "n": 5,
        "k": 7,
        "epilogue": "bias",
    }
    attention = to_json(AttentionProblem(8, 16, 64, True))
    assert attention["op"] == "attention" and attention["seq_len"] == 16
    assert attention["causal"] is True
    moe = to_json(MoeProblem(4, 8, 16, 8, 2, "half_to_one"))
    assert moe["op"] == "moe" and moe["skew"] == "half_to_one" and moe["top_k"] == 2


def test_validation_shapes_keep_epilogue_and_causal():
    shapes = validation_shapes(GemmProblem(2048, 2048, 2048, "bias_gelu"))
    assert [(p.m, p.n, p.k) for p in shapes] == [(1, 1, 1), (7, 13, 5), (129, 67, 300)]
    assert all(p.epilogue == "bias_gelu" for p in shapes)

    shapes = validation_shapes(AttentionProblem(8, 2048, 64, True))
    assert [(p.heads, p.seq_len) for p in shapes] == [(1, 1), (2, 17), (3, 130)]
    assert all(p.causal and p.head_dim == 64 for p in shapes)

    shapes = validation_shapes(MoeProblem(1024, 1024, 2048, 8, 2, "half_to_one"))
    assert [(p.tokens, p.d_model, p.d_ff) for p in shapes] == [
        (1, 13, 19),
        (7, 18, 41),
        (129, 67, 300),
    ]
    # Irregular, as spec 8.3 asks: a single token, d and d_ff that are not multiples of 4 in
    # at least two shapes, and a d_ff above the smallest nc (256), so an expert spans
    # several n blocks.
    assert sum(1 for p in shapes if p.d_model % 4 and p.d_ff % 4) >= 2
    assert shapes[0].tokens == 1 and shapes[-1].d_ff > 256
    assert all(p.experts == 8 and p.top_k == 2 and p.skew == "half_to_one" for p in shapes)


def test_problems_are_frozen():
    with pytest.raises(AttributeError):
        PRIMARY["gemm"].m = 1  # type: ignore[misc]
