"""The pybind11 module over the best kernels, the torch custom ops, and the Transformer block.

The native module is built by `cmake -DKF_BUILD_TORCH_EXT=ON` (docs/torch-ops.md). A checkout
without it skips these tests, unless $KF_REQUIRE_NATIVE is set (CI sets it): a job that exists to
build the extension must fail, not pass with nothing run.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import textwrap
import threading
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kernelforge import paths
from kernelforge.baseline.torch_bench import naive_attention
from kernelforge.baseline.torch_moe import moe_forward, route
from kernelforge.cli import build_parser, main
from kernelforge.evaluator.load import LoadSnapshot, QuietThresholds
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.report.export import read_exported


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


def test_ops_hand_their_tensor_memory_to_native_without_a_copy(ops, monkeypatch):
    a, b, bias = gemm_inputs(7, 13, 5)
    seen = []
    real = ops._native.gemm

    def spy(x, y, z, epilogue, threads):
        seen.append([arr.__array_interface__["data"][0] for arr in (x, y, z)])
        return real(x, y, z, epilogue, threads)

    monkeypatch.setattr(ops._native, "gemm", spy)
    result = torch.ops.kernelforge.gemm_bias(a, b, bias)
    assert seen == [[a.data_ptr(), b.data_ptr(), bias.data_ptr()]]
    assert result.dtype == torch.float32 and result.is_contiguous()


def gemm_args():
    a, b, bias = gemm_inputs(7, 13, 5)
    return {"a": a, "b": b, "bias": bias}


def attention_args():
    q, k, v = (randn(2, 9, 64, seed=s) for s in (1, 2, 3))
    return {"q": q, "k": k, "v": v}


def moe_args():
    x, w_gate, gate_bias, w1, w2 = moe_inputs(5, 18, 41)
    return {"x": x, "w_gate": w_gate, "gate_bias": gate_bias, "w1": w1, "w2": w2}


# name -> (arguments, the native call, the torch op call); each call takes the arguments by name.
CALLS = {
    "gemm_bias_gelu": (
        gemm_args,
        lambda n, t: n.gemm(t["a"], t["b"], t["bias"], "bias_gelu", 1),
        lambda t: torch.ops.kernelforge.gemm_bias_gelu(t["a"], t["b"], t["bias"]),
    ),
    "gemm_bias": (
        gemm_args,
        lambda n, t: n.gemm(t["a"], t["b"], t["bias"], "bias", 1),
        lambda t: torch.ops.kernelforge.gemm_bias(t["a"], t["b"], t["bias"]),
    ),
    "attention": (
        attention_args,
        lambda n, t: n.attention(t["q"], t["k"], t["v"], False, 1),
        lambda t: torch.ops.kernelforge.attention(t["q"], t["k"], t["v"], False),
    ),
    "moe": (
        moe_args,
        lambda n, t: n.moe(t["x"], t["w_gate"], t["gate_bias"], t["w1"], t["w2"], 2, 1),
        lambda t: torch.ops.kernelforge.moe(
            t["x"], t["w_gate"], t["gate_bias"], t["w1"], t["w2"], 2
        ),
    ),
}


def f_order(t: torch.Tensor) -> torch.Tensor:
    """The same values with the last two dimensions transposed in memory (a `.T` of a copy)."""
    view = t.transpose(-1, -2).contiguous().transpose(-1, -2)
    assert not view.is_contiguous()
    return view


def row_strided(t: torch.Tensor) -> torch.Tensor:
    """The same values as a slice of a wider tensor (`wide[..., :n]`), or every other element."""
    if t.dim() == 1:
        wide = torch.zeros(2 * t.shape[0])
        wide[::2] = t
        view = wide[::2]
    else:
        wide = torch.zeros(*t.shape[:-1], t.shape[-1] + 3)
        wide[..., : t.shape[-1]] = t
        view = wide[..., : t.shape[-1]]
    assert not view.is_contiguous()
    return view


def rejection_cases():
    for name, (make, _, _) in CALLS.items():
        for argument, tensor in make().items():
            yield pytest.param(name, argument, "row_strided", id=f"{name}-{argument}-row_strided")
            if tensor.dim() > 1:
                yield pytest.param(name, argument, "f_order", id=f"{name}-{argument}-f_order")


@pytest.mark.parametrize("name, argument, kind", list(rejection_cases()))
def test_rejects_non_contiguous(native, ops, name, argument, kind):
    make, call_native, call_op = CALLS[name]
    damage = f_order if kind == "f_order" else row_strided
    args = make()
    args[argument] = damage(args[argument])
    with pytest.raises(ValueError, match="C-contiguous"):
        call_op(args)
    with pytest.raises(ValueError, match="C-contiguous"):
        call_native(native, {key: value.numpy() for key, value in args.items()})


def test_rejects_other_dtypes_and_mismatched_shapes(native):
    a, b, bias = gemm_inputs(7, 13, 5)
    with pytest.raises(ValueError, match="float32"):
        native.gemm(a.double().numpy(), b.numpy(), bias.numpy(), "bias", 1)
    with pytest.raises(ValueError, match="shape"):
        native.gemm(a.numpy(), b[:4].numpy(), bias.numpy(), "bias", 1)
    with pytest.raises(ValueError, match="bias"):
        native.gemm(a.numpy(), b.numpy(), bias[:3].numpy(), "bias", 1)
    q = randn(2, 9, 64, seed=1)
    with pytest.raises(ValueError, match="shape"):
        native.attention(q.numpy(), q.numpy(), randn(2, 8, 64, seed=2).numpy(), False, 1)


def test_rejects_what_is_not_a_float32_numpy_array(native, ops):
    a, b, bias = gemm_inputs(7, 13, 5)
    with pytest.raises(ValueError, match="numpy array"):
        native.gemm(a.tolist(), b.numpy(), bias.numpy(), "bias", 1)
    with pytest.raises(ValueError, match="numpy array"):
        native.gemm(a, b.numpy(), bias.numpy(), "bias", 1)
    with pytest.raises(ValueError, match="float32"):
        torch.ops.kernelforge.gemm_bias(a.bfloat16(), b.bfloat16(), bias.bfloat16())
    with pytest.raises(ValueError, match="float32"):
        torch.ops.kernelforge.gemm_bias(a.double(), b.double(), bias.double())


def test_float32_is_judged_by_its_value_not_its_identity(native):
    a, b, bias = gemm_inputs(7, 13, 5)
    tagged = np.dtype(np.float32, metadata={"origin": "test"})
    marked = a.numpy().astype(tagged)
    assert marked.dtype is not np.dtype(np.float32)
    got = native.gemm(marked, b.numpy(), bias.numpy(), "bias", 1)
    assert np.array_equal(got, native.gemm(a.numpy(), b.numpy(), bias.numpy(), "bias", 1))
    with pytest.raises(ValueError, match="byte order"):
        native.gemm(a.numpy().astype(">f4"), b.numpy(), bias.numpy(), "bias", 1)


def test_rejects_unaligned_arrays(native):
    a, b, bias = gemm_inputs(7, 13, 5)
    raw = np.zeros(7 * 5 * 4 + 1, dtype=np.uint8)
    raw[1:] = a.numpy().view(np.uint8).reshape(-1)
    unaligned = np.frombuffer(raw, dtype=np.float32, count=35, offset=1).reshape(7, 5)
    assert not unaligned.flags["ALIGNED"]
    with pytest.raises(ValueError, match="aligned"):
        native.gemm(unaligned, b.numpy(), bias.numpy(), "bias", 1)


# --- threads -----------------------------------------------------------------------------------


def test_threads_outside_the_documented_range_are_rejected(native, ops):
    from kernelforge.torch_ops import limits

    assert limits.MAX_THREADS == native.MAX_THREADS
    a, b, bias = gemm_inputs(7, 13, 5)
    for bad in (0, -1, native.MAX_THREADS + 1, 5000):
        with pytest.raises(ValueError, match="threads"):
            native.gemm(a.numpy(), b.numpy(), bias.numpy(), "bias", bad)
        with pytest.raises(ValueError, match="threads"):
            ops.set_threads(bad)
    native.gemm(a.numpy(), b.numpy(), bias.numpy(), "bias", native.MAX_THREADS)


def test_distinct_thread_counts_do_not_pile_up_worker_pools(native):
    code = textwrap.dedent(
        """
        import numpy as np
        import psutil
        from kernelforge import _native

        a = np.ones((8, 8), dtype=np.float32)
        base = psutil.Process().num_threads()
        for threads in (2, 3, 4, 5, 6):
            _native.gemm(a, a, None, "none", threads)
        print(psutil.Process().num_threads() - base)
        """
    )
    done = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    # One pool of the last size (5 workers besides the caller), not 1 + 2 + 3 + 4 + 5 of them.
    assert int(done.stdout) <= 5


def test_two_python_threads_can_run_the_same_kernel_at_once(native):
    a, b, bias = gemm_inputs(129, 67, 300)
    expected = native.gemm(a.numpy(), b.numpy(), bias.numpy(), "bias_gelu", 2)
    results, errors = [], []

    def work():
        try:
            for _ in range(20):
                results.append(native.gemm(a.numpy(), b.numpy(), bias.numpy(), "bias_gelu", 2))
        except Exception as error:  # noqa: BLE001  (reported on the main thread)
            errors.append(error)

    workers = [threading.Thread(target=work) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert not errors and len(results) == 40
    assert all(np.array_equal(r, expected) for r in results)


# --- which library serves what -------------------------------------------------------------------


def test_each_op_and_epilogue_is_served_by_its_primary_problem(native):
    expected = {
        ("gemm", "none"): problem_id(PRIMARY["gemm"]),
        ("gemm", "bias"): problem_id(PRIMARY["gemm_mlp"]),
        ("gemm", "bias_gelu"): problem_id(PRIMARY["gemm_mlp"]),
        ("attention", "none"): problem_id(PRIMARY["attention"]),
        ("moe", "none"): problem_id(PRIMARY["moe"]),
    }
    exported = {
        read_exported(path).schedule_hash: problem_id(read_exported(path).problem)
        for path in (paths.repo_root() / "generated").glob("*.cc")
    }
    for (op, epilogue), problem in expected.items():
        served = native.kernel_for(op, epilogue)
        assert served["problem_id"] == problem
        assert served["file"] == f"kf_gen_{problem}.so"
        assert exported[served["schedule_hash"]] == problem
    with pytest.raises(ValueError, match="op"):
        native.kernel_for("softmax", "none")


def run_in_directory(directory, code: str) -> subprocess.CompletedProcess:
    script = f"import sys, json\nsys.path.insert(0, {str(directory)!r})\nimport _native\n{code}"
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)


def copy_build(native, directory, drop=(), extra=()):
    """The module and its kernel libraries in `directory`; `extra` are copies of the first
    library, renamed."""
    source = Path(native.__file__).parent
    libraries = sorted(source.glob("kf_gen_*.so"))
    for path in [Path(native.__file__), *libraries]:
        if not any(name in path.name for name in drop):
            shutil.copy2(path, directory / path.name.replace("_native.", "_native.", 1))
    for name in extra:
        shutil.copy2(libraries[0], directory / f"kf_gen_{name}.so")
    return directory


def test_library_choice_follows_the_problem_id_not_the_file_order(native, tmp_path):
    copy_build(
        native,
        tmp_path,
        extra=[
            "attention-h8-l2048-d64-causal",
            "moe-t1024-d1024-f2048-e8-k2-half_to_one",
            "gemm-100x100x100-bias_gelu",
            "gemm-100x100x100-none",
        ],
    )
    done = run_in_directory(
        tmp_path,
        "print(json.dumps([_native.kernel_for(*a)['problem_id'] for a in "
        "[('attention', 'none'), ('moe', 'none'), ('gemm', 'bias_gelu'), ('gemm', 'none')]]))",
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [
        problem_id(PRIMARY["attention"]),
        problem_id(PRIMARY["moe"]),
        problem_id(PRIMARY["gemm_mlp"]),
        problem_id(PRIMARY["gemm"]),
    ]


def test_a_missing_primary_library_fails_loudly(native, tmp_path):
    copy_build(native, tmp_path, drop=["attention-h8"])
    done = run_in_directory(
        tmp_path,
        "import numpy as np\nq = np.ones((1, 4, 64), dtype=np.float32)\n"
        "try:\n    _native.attention(q, q, q, False, 1)\n"
        "except RuntimeError as error:\n    print(error)\n",
    )
    assert done.returncode == 0, done.stderr
    assert problem_id(PRIMARY["attention"]) in done.stdout


# --- limits ----------------------------------------------------------------------------------


def test_moe_sizes_the_kernel_cannot_take_are_value_errors(native):
    from kernelforge.torch_ops import limits

    assert (limits.MOE_MAX_TOP_K, limits.MOE_MAX_EXPERTS) == (
        native.MOE_MAX_TOP_K,
        native.MOE_MAX_EXPERTS,
    )
    x, w_gate, gate_bias, w1, w2 = (t.numpy() for t in moe_inputs(5, 18, 41))
    with pytest.raises(ValueError, match="top_k"):
        native.moe(x, w_gate, gate_bias, w1, w2, native.MOE_MAX_TOP_K + 1, 1)
    experts = native.MOE_MAX_EXPERTS + 1
    x, w_gate, gate_bias, w1, w2 = (t.numpy() for t in moe_inputs(3, 8, 8, experts))
    with pytest.raises(ValueError, match="experts"):
        native.moe(x, w_gate, gate_bias, w1, w2, 2, 1)


def test_the_block_rejects_moe_sizes_the_kernel_cannot_take():
    from kernelforge.torch_ops.block import TransformerBlock

    with pytest.raises(ValueError, match="top_k"):
        TransformerBlock(moe=True, top_k=5, use_kernelforge=False)
    with pytest.raises(ValueError, match="experts"):
        TransformerBlock(moe=True, experts=65, use_kernelforge=False)


def test_built_kernel_libraries_create_no_threads(native):
    from kernelforge.codegen.compile import check_forbidden_symbols

    libraries = sorted(Path(native.__file__).parent.glob("kf_gen_*.so"))
    assert libraries
    for library in libraries:
        check_forbidden_symbols(library)


# --- The block ---------------------------------------------------------------------------------


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_block_outputs_match(ops, moe):
    from kernelforge.torch_ops.block import TransformerBlock

    reference = TransformerBlock(moe=moe, use_kernelforge=False)
    candidate = TransformerBlock(moe=moe, use_kernelforge=True)
    x = e2e_block_input(2048, 512)
    with torch.inference_mode():
        expected = reference(x)
        got = candidate(x)
    assert got.shape == (2048, 512)
    assert float((got - expected).abs().max()) < 1e-3


def e2e_block_input(seq_len: int, d_model: int) -> torch.Tensor:
    """The input `kf e2e` times, so that this test checks the numbers it will time."""
    from kernelforge.torch_ops import e2e

    return e2e.block_input(seq_len, d_model)


def test_the_kernelforge_block_imports_its_ops_in_a_fresh_process(native):
    code = textwrap.dedent(
        """
        import torch
        from kernelforge.torch_ops.block import TransformerBlock

        block = TransformerBlock(d_model=128, heads=2, d_ff=64, use_kernelforge=True)
        print(tuple(block(torch.randn(16, 128)).shape))
        """
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "(16, 128)"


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


class Quiet(SimpleNamespace):
    """An evaluator that is always quiet and counts its snapshots."""

    def __init__(self):
        super().__init__(
            thresholds=QuietThresholds(),
            sampler=SimpleNamespace(env_probe_suspended=nullcontext),
            snapshots=0,
        )

    def quiet_snapshot(self):
        self.snapshots += 1
        return QUIET


SMALL = {"d_model": 128, "heads": 2, "d_ff": 64, "seq_len": 16, "experts": 4}


def test_run_e2e_records_both_blocks_and_their_difference(ops, tmp_path):
    from kernelforge.torch_ops import e2e

    out = tmp_path / "block.json"
    written = e2e.run_e2e(
        out,
        evaluator=Quiet(),
        threads=2,
        repeats=3,
        dims=SMALL,
        machine=lambda: {"chip": "fake"},
    )
    assert written == out
    text = out.read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["threads"] == 2 and record["repeats"] == 3
    assert record["machine"] == {"chip": "fake"}
    assert record["dims"]["seq_len"] == 16
    assert record["protocol"]["order"] == "interleaved: native, kernelforge, native, ..."
    assert record["torch_intra_op_threads"] == 2
    assert "Build settings" in record["torch_config"]
    assert "ATen parallel backend" in record["torch_parallel_info"]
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


def test_the_record_lists_only_the_kernels_each_block_ran(ops, native, tmp_path):
    from kernelforge.torch_ops import e2e

    out = e2e.run_e2e(tmp_path / "b.json", evaluator=Quiet(), threads=1, repeats=2, dims=SMALL)
    blocks = json.loads(out.read_text(encoding="utf-8"))["blocks"]
    mlp, attention, moe = (problem_id(PRIMARY[k]) for k in ("gemm_mlp", "attention", "moe"))
    assert {k["problem_id"] for k in blocks["dense"]["kernels"]} == {mlp, attention}
    assert {k["problem_id"] for k in blocks["moe"]["kernels"]} == {mlp, attention, moe}
    for block in blocks.values():
        for kernel in block["kernels"]:
            assert set(kernel) == {"problem_id", "schedule_hash", "file"}
            served = native.kernel_for(kernel["problem_id"].split("-")[0], "bias_gelu")
            assert served["schedule_hash"] == kernel["schedule_hash"]
            assert kernel["file"] == f"kf_gen_{kernel['problem_id']}.so"


def test_the_two_variants_are_timed_alternately(native):
    from kernelforge.torch_ops import e2e

    calls = []
    timings = e2e.time_interleaved(
        {"native": lambda: calls.append("n"), "kernelforge": lambda: calls.append("k")},
        repeats=4,
        warmup=2,
    )
    assert "".join(calls) == "nknk" + "nknknknk"
    assert [len(t["samples_ns"]) for t in timings.values()] == [4, 4]


def stale_generated(tmp_path, damage):
    shutil.copytree(paths.repo_root() / "generated", tmp_path / "generated")
    target = sorted((tmp_path / "generated").glob("attention-*.cc"))[0]
    if damage == "hash":
        target.write_text(
            target.read_text(encoding="utf-8").replace("schedule_hash: ", "schedule_hash: 0", 1),
            encoding="utf-8",
        )
    else:
        target.unlink()
    return tmp_path / "generated"


@pytest.mark.parametrize("damage", ["hash", "missing"])
def test_e2e_refuses_to_time_a_stale_build(ops, tmp_path, damage):
    from kernelforge.torch_ops import e2e

    evaluator = Quiet()
    with pytest.raises(e2e.StaleBuildError, match="cmake --build build/torch-ext"):
        e2e.run_e2e(
            tmp_path / "b.json",
            evaluator=evaluator,
            threads=1,
            repeats=2,
            dims=SMALL,
            generated_dir=stale_generated(tmp_path, damage),
        )
    assert evaluator.snapshots == 0 and not (tmp_path / "b.json").exists()


def test_e2e_checks_the_build_against_the_real_generated_directory(ops, native):
    from kernelforge.torch_ops import e2e

    e2e.check_build(paths.repo_root() / "generated", native.kernels())


def test_e2e_stops_before_timing_when_the_blocks_disagree(ops, tmp_path, monkeypatch):
    from kernelforge.torch_ops import e2e

    monkeypatch.setattr(e2e, "MAX_DIFF", 0.0)
    evaluator = Quiet()
    with pytest.raises(AssertionError, match="differ"):
        e2e.run_e2e(tmp_path / "b.json", evaluator=evaluator, threads=1, repeats=2, dims=SMALL)
    assert evaluator.snapshots == 0 and not (tmp_path / "b.json").exists()


def fake_make_evaluator(stopped):
    def make(store, quiet_gate):
        assert quiet_gate is True
        return Quiet(), SimpleNamespace(stop=lambda: stopped.append(True))

    return make


def test_the_e2e_command_runs_the_measurement_and_stops_the_sampler(
    ops, monkeypatch, tmp_path, capsys
):
    from kernelforge import cli
    from kernelforge.torch_ops import e2e

    stopped, seen = [], {}

    def fake_run(out, *, evaluator, threads, repeats):
        seen.update(out=out, threads=threads, repeats=repeats)
        return out

    monkeypatch.setattr(cli, "_make_evaluator", fake_make_evaluator(stopped))
    monkeypatch.setattr(e2e, "run_e2e", fake_run)
    target = tmp_path / "out.json"
    assert main(["e2e", "--threads", "4", "--repeats", "7", "--out", str(target)]) == 0
    assert seen == {"out": target, "threads": 4, "repeats": 7}
    assert json.loads(capsys.readouterr().out)["wrote"]
    assert stopped == [True]


@pytest.mark.parametrize("failure", ["paused", "stale"])
def test_the_e2e_command_reports_a_pause_or_a_stale_build(
    ops, monkeypatch, tmp_path, capsys, failure
):
    from kernelforge import cli
    from kernelforge.evaluator.evaluator import PausedOutsideWindow
    from kernelforge.torch_ops import e2e

    stopped = []

    def fake_run(out, **_):
        if failure == "paused":
            raise PausedOutsideWindow("the machine is busy")
        raise e2e.StaleBuildError("rebuild")

    monkeypatch.setattr(cli, "_make_evaluator", fake_make_evaluator(stopped))
    monkeypatch.setattr(e2e, "run_e2e", fake_run)
    assert main(["e2e", "--out", str(tmp_path / "o.json")]) == 1
    assert "kf e2e" in capsys.readouterr().err
    assert stopped == [True]
