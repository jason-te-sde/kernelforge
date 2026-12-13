"""The pybind11 module over the best kernels, the torch custom ops, and the Transformer block.

The native module is built by `cmake -DKF_BUILD_TORCH_EXT=ON` (docs/torch-ops.md). A checkout
without it skips these tests, unless $KF_REQUIRE_NATIVE is set (CI sets it): a job that exists to
build the extension must fail, not pass with nothing run.
"""

from __future__ import annotations

import json
import math
import os
from contextlib import nullcontext
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kernelforge import paths
from kernelforge.baseline.torch_bench import naive_attention
from kernelforge.baseline.torch_moe import moe_forward, route
from kernelforge.cli import build_parser
from kernelforge.evaluator.load import LoadSnapshot, QuietThresholds


def native_or_skip():
    try:
        from kernelforge import _native
    except ImportError as error:
        if os.environ.get("KF_REQUIRE_NATIVE"):
            pytest.fail(f"kernelforge._native is not built: {error}")
        pytest.skip(f"kernelforge._native is not built: {error}")
    return _native


@pytest.fixture(scope="module")
def native():
    return native_or_skip()


@pytest.fixture(scope="module")
def ops(native):
    from kernelforge.torch_ops import ops

    return ops


TOLERANCES = json.loads((paths.repo_root() / "results" / "tolerances.json").read_text())


def randn(*shape: int, scale: float = 1.0, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=torch.float32) * scale


def gemm_bound(a: torch.Tensor, b: torch.Tensor, ref: torch.Tensor, gelu: bool) -> torch.Tensor:
    """The per-element fp32 error bound of src/runtime/validate.h, in double."""
    k = a.shape[1]
    u = 2.0**-24
    gamma = k * u / (1.0 - k * u)
    absprod = a.double().abs() @ b.double().abs()
    if gelu:
        return 1.2 * 2.0 * gamma * absprod + 4e-6 * (1.0 + ref.abs())
    return 2.0 * gamma * absprod + 1e-7 * (1.0 + ref.abs())


def gemm_inputs(m: int, n: int, k: int):
    return (
        randn(m, k, seed=1),
        randn(k, n, scale=1.0 / math.sqrt(k), seed=2),
        randn(n, seed=3),
    )


GEMM_SHAPES = [(1, 1, 1), (7, 13, 5), (129, 67, 300), (96, 70, 130)]


@pytest.mark.parametrize("m, n, k", GEMM_SHAPES)
def test_gemm_bias_gelu_op_matches_torch_within_the_gemm_bound(ops, m, n, k):
    a, b, bias = gemm_inputs(m, n, k)
    got = torch.ops.kernelforge.gemm_bias_gelu(a, b, bias)
    ref = torch.nn.functional.gelu(a.double() @ b.double() + bias.double(), approximate="tanh")
    assert got.dtype == torch.float32 and got.shape == (m, n)
    assert bool((((got.double() - ref).abs()) <= gemm_bound(a, b, ref, gelu=True)).all())


@pytest.mark.parametrize("m, n, k", GEMM_SHAPES)
def test_gemm_bias_op_matches_torch_within_the_gemm_bound(ops, m, n, k):
    a, b, bias = gemm_inputs(m, n, k)
    got = torch.ops.kernelforge.gemm_bias(a, b, bias)
    ref = a.double() @ b.double() + bias.double()
    assert bool((((got.double() - ref).abs()) <= gemm_bound(a, b, ref, gelu=False)).all())


@pytest.mark.parametrize("heads, length", [(1, 1), (2, 17), (3, 130)])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_op_matches_torch_within_tau(ops, heads, length, causal):
    q, k, v = (randn(heads, length, 64, seed=s) for s in (4, 5, 6))
    got = torch.ops.kernelforge.attention(q, k, v, causal)
    ref = naive_attention(q.double(), k.double(), v.double(), causal)
    assert got.shape == (heads, length, 64)
    assert float((got.double() - ref).abs().max()) <= TOLERANCES["attention_tau"]


def moe_inputs(tokens: int, d_model: int, d_ff: int, experts: int = 8):
    return (
        randn(tokens, d_model, seed=7),
        randn(d_model, experts, scale=1.0 / math.sqrt(d_model), seed=8),
        randn(experts, seed=9),
        randn(experts, d_model, d_ff, scale=1.0 / math.sqrt(d_model), seed=10),
        randn(experts, d_ff, d_model, scale=1.0 / math.sqrt(d_ff), seed=11),
    )


MOE_SHAPES = [(1, 13, 19), (7, 18, 41), (129, 67, 300)]


@pytest.mark.parametrize("tokens, d_model, d_ff", MOE_SHAPES)
def test_moe_op_matches_torch_within_tau(ops, tokens, d_model, d_ff):
    x, w_gate, gate_bias, w1, w2 = moe_inputs(tokens, d_model, d_ff)
    got = torch.ops.kernelforge.moe(x, w_gate, gate_bias, w1, w2, 2)
    ref = moe_forward(x.double(), w_gate.double(), gate_bias.double(), w1.double(), w2.double(), 2)
    assert got.shape == (tokens, d_model)
    assert float((got.double() - ref).abs().max()) <= TOLERANCES["moe_tau"]


@pytest.mark.parametrize("tokens, d_model, d_ff", MOE_SHAPES)
def test_native_moe_routes_exactly_as_torch(native, tokens, d_model, d_ff):
    x, w_gate, gate_bias, w1, w2 = moe_inputs(tokens, d_model, d_ff)
    y, idx, weights = native.moe(
        x.numpy(), w_gate.numpy(), gate_bias.numpy(), w1.numpy(), w2.numpy(), 2, 2
    )
    ref_idx, ref_weights = route(x.double(), w_gate.double(), gate_bias.double(), 2)
    assert idx.dtype == np.int32 and idx.shape == (tokens, 2)
    assert np.array_equal(idx, ref_idx.numpy())
    assert float(np.abs(weights - ref_weights.numpy()).max()) <= TOLERANCES["moe_w_tau"]
    assert y.shape == (tokens, d_model)


def test_native_runs_the_kernels_exported_to_generated(native):
    from kernelforge.report.export import read_exported

    exported = {
        read_exported(path).schedule_hash
        for path in sorted((paths.repo_root() / "generated").glob("*.cc"))
    }
    loaded = native.kernels()
    assert {entry["op"] for entry in loaded} == {"gemm", "attention", "moe"}
    assert {entry["schedule_hash"] for entry in loaded} == exported


def test_native_gemm_gives_the_same_bits_on_any_thread_count(native):
    a, b, bias = gemm_inputs(129, 67, 300)
    one = native.gemm(a.numpy(), b.numpy(), bias.numpy(), "bias_gelu", 1)
    several = native.gemm(a.numpy(), b.numpy(), bias.numpy(), "bias_gelu", 3)
    assert np.array_equal(one, several)


def test_native_gemm_without_an_epilogue_takes_no_bias(native):
    a, b, _ = gemm_inputs(7, 13, 5)
    plain = native.gemm(a.numpy(), b.numpy(), None, "none", 1)
    assert float(np.abs(plain - (a.double() @ b.double()).numpy()).max()) < 1e-5
    with pytest.raises(ValueError, match="bias"):
        native.gemm(a.numpy(), b.numpy(), None, "bias", 1)
    with pytest.raises(ValueError, match="epilogue"):
        native.gemm(a.numpy(), b.numpy(), None, "relu", 1)


def test_the_op_reads_its_inputs_without_a_copy(native):
    a, b, bias = gemm_inputs(7, 13, 5)
    assert a.numpy().__array_interface__["data"][0] == a.data_ptr()
    result = native.gemm(a.numpy(), b.numpy(), bias.numpy(), "bias", 1)
    assert result.flags["C_CONTIGUOUS"] and result.dtype == np.float32


def non_contiguous(t: torch.Tensor) -> torch.Tensor:
    wide = torch.zeros(*t.shape[:-1], t.shape[-1] * 2)
    wide[..., ::2] = t
    view = wide[..., ::2]
    assert not view.is_contiguous()
    return view


def test_rejects_non_contiguous(native, ops):
    a, b, bias = gemm_inputs(7, 13, 5)
    with pytest.raises(ValueError, match="contiguous"):
        native.gemm(non_contiguous(a).numpy(), b.numpy(), bias.numpy(), "bias", 1)
    with pytest.raises(ValueError, match="contiguous"):
        torch.ops.kernelforge.gemm_bias_gelu(a, non_contiguous(b), bias)
    q, k, v = (randn(2, 9, 64, seed=s) for s in (1, 2, 3))
    with pytest.raises(ValueError, match="contiguous"):
        torch.ops.kernelforge.attention(non_contiguous(q), k, v, False)
    x, w_gate, gate_bias, w1, w2 = moe_inputs(5, 18, 41)
    with pytest.raises(ValueError, match="contiguous"):
        torch.ops.kernelforge.moe(non_contiguous(x), w_gate, gate_bias, w1, w2, 2)


def test_rejects_other_dtypes_and_mismatched_shapes(native):
    a, b, bias = gemm_inputs(7, 13, 5)
    with pytest.raises(ValueError, match="float32"):
        native.gemm(a.double().numpy(), b.numpy(), bias.numpy(), "bias", 1)
    with pytest.raises(ValueError, match="shape"):
        native.gemm(a.numpy(), b[:4].numpy(), bias.numpy(), "bias", 1)
    with pytest.raises(ValueError, match="bias"):
        native.gemm(a.numpy(), b.numpy(), bias[:3].numpy(), "bias", 1)
    with pytest.raises(ValueError, match="threads"):
        native.gemm(a.numpy(), b.numpy(), bias.numpy(), "bias", 0)
    q = randn(2, 9, 64, seed=1)
    with pytest.raises(ValueError, match="shape"):
        native.attention(q.numpy(), q.numpy(), randn(2, 8, 64, seed=2).numpy(), False, 1)


# --- The block ---------------------------------------------------------------------------------


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_block_outputs_match(ops, moe):
    from kernelforge.torch_ops.block import TransformerBlock

    reference = TransformerBlock(moe=moe, use_kernelforge=False)
    candidate = TransformerBlock(moe=moe, use_kernelforge=True)
    x = randn(2048, 512, seed=12)
    with torch.inference_mode():
        expected = reference(x)
        got = candidate(x)
    assert got.shape == (2048, 512)
    assert float((got - expected).abs().max()) < 1e-3


def test_block_weights_depend_only_on_the_seed(ops):
    from kernelforge.torch_ops.block import TransformerBlock

    first = TransformerBlock(d_model=128, heads=2, d_ff=64, use_kernelforge=False, seed=3)
    second = TransformerBlock(d_model=128, heads=2, d_ff=64, use_kernelforge=True, seed=3)
    other = TransformerBlock(d_model=128, heads=2, d_ff=64, use_kernelforge=True, seed=4)
    assert all(
        torch.equal(p, q) for p, q in zip(first.parameters(), second.parameters(), strict=True)
    )
    assert not torch.equal(first.w_qkv, other.w_qkv)


def test_block_rejects_a_model_width_that_heads_do_not_divide(ops):
    from kernelforge.torch_ops.block import TransformerBlock

    with pytest.raises(ValueError, match="divisible"):
        TransformerBlock(d_model=100, heads=8, use_kernelforge=False)


# --- kf e2e ------------------------------------------------------------------------------------

QUIET = LoadSnapshot(0.1, 0.5, 0, "normal", True, False, "nominal")


def test_e2e_command_defaults():
    args = build_parser().parse_args(["e2e"])
    assert (args.threads, args.repeats) == (8, 30)
    assert args.out is None


def test_run_e2e_records_both_blocks_and_their_difference(ops, tmp_path):
    from kernelforge.torch_ops import e2e

    evaluator = SimpleNamespace(
        thresholds=QuietThresholds(),
        quiet_snapshot=lambda: QUIET,
        sampler=SimpleNamespace(env_probe_suspended=nullcontext),
    )
    out = tmp_path / "block.json"
    written = e2e.run_e2e(
        out,
        evaluator=evaluator,
        threads=2,
        repeats=3,
        dims={"d_model": 128, "heads": 2, "d_ff": 64, "seq_len": 16, "experts": 4},
        machine=lambda: {"chip": "fake"},
    )
    assert written == out
    text = out.read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["threads"] == 2 and record["repeats"] == 3
    assert record["machine"] == {"chip": "fake"}
    assert record["dims"]["seq_len"] == 16
    assert set(record["blocks"]) == {"dense", "moe"}
    for block in record["blocks"].values():
        assert block["max_abs_diff"] < 1e-3
        for variant in ("native", "kernelforge"):
            assert block[variant]["repeats"] == 3
            assert len(block[variant]["samples_ns"]) == 3
            assert block[variant]["quiet"] is True
            assert block[variant]["load"] == asdict(QUIET)
        assert block["speedup"] == pytest.approx(
            block["native"]["median_ns"] / block["kernelforge"]["median_ns"]
        )
    assert "/Users/" not in text
