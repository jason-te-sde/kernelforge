"""kf-ref-dump's fp64 references (GEMM and attention) against independent float64 computations in
PyTorch."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from kernelforge.paths import repo_root

SHAPES = [(1, 1, 1), (7, 13, 5), (129, 67, 300), (64, 64, 64)]
EPILOGUES = ["none", "bias", "bias_gelu"]


def ref_dump_binary() -> Path:
    """$KF_REF_DUMP_BIN, else the most recently built build/*/src/kf-ref-dump."""
    override = os.environ.get("KF_REF_DUMP_BIN")
    if override:
        return Path(override)
    candidates = sorted(
        (repo_root() / "build").glob("*/src/kf-ref-dump"), key=lambda p: p.stat().st_mtime
    )
    # A missing binary is a failure, not a skip: a test that cannot run has not passed.
    assert candidates, "kf-ref-dump is not built: run `cmake --build --preset dev` first"
    return candidates[-1]


def run_dump(tmp_path: Path, m: int, n: int, k: int, epilogue: str) -> Path:
    problem = json.dumps({"op": "gemm", "m": m, "n": n, "k": k, "epilogue": epilogue})
    out = tmp_path / f"{m}x{n}x{k}-{epilogue}"
    subprocess.run(
        [str(ref_dump_binary()), "--problem", problem, "--seed", "7", "--out", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    return out


@pytest.mark.parametrize("epilogue", EPILOGUES)
@pytest.mark.parametrize(("m", "n", "k"), SHAPES)
def test_reference_matches_torch_float64(tmp_path: Path, m: int, n: int, k: int, epilogue: str):
    out = run_dump(tmp_path, m, n, k, epilogue)
    a = np.load(out / "a.npy")
    b = np.load(out / "b.npy")
    assert a.dtype == np.float32 and b.dtype == np.float32
    assert a.shape == (m, k) and b.shape == (k, n)
    ref = np.load(out / "ref.npy")
    assert ref.dtype == np.float64 and ref.shape == (m, n)

    expected = torch.from_numpy(a).double() @ torch.from_numpy(b).double()
    if epilogue != "none":
        bias = np.load(out / "bias.npy")
        assert bias.dtype == np.float32 and bias.shape == (n,)
        expected = expected + torch.from_numpy(bias).double()
    if epilogue == "bias_gelu":
        expected = torch.nn.functional.gelu(expected, approximate="tanh")
    assert np.allclose(ref, expected.numpy(), rtol=1e-12, atol=1e-12)

    absprod = np.load(out / "absprod.npy")
    assert absprod.dtype == np.float64 and absprod.shape == (m, n)
    want = (torch.from_numpy(a).double().abs() @ torch.from_numpy(b).double().abs()).numpy()
    assert np.allclose(absprod, want, rtol=1e-12, atol=1e-12)


def test_inputs_follow_the_seeded_scaling(tmp_path: Path):
    out = run_dump(tmp_path, 64, 64, 256, "bias")
    a, b, bias = (np.load(out / f"{name}.npy") for name in ("a", "b", "bias"))
    assert abs(a.std() - 1.0) < 0.05
    assert abs(b.std() - 1.0 / np.sqrt(256)) < 0.05 / np.sqrt(256)
    assert abs(bias.std() - 1.0) < 0.3


def test_unknown_epilogue_is_rejected(tmp_path: Path):
    problem = json.dumps({"op": "gemm", "m": 2, "n": 2, "k": 2, "epilogue": "relu"})
    result = subprocess.run(
        [str(ref_dump_binary()), "--problem", problem, "--seed", "1", "--out", str(tmp_path / "x")],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "relu" in result.stderr


ATTENTION_SHAPES = [(1, 1, 64), (2, 17, 64), (3, 130, 64)]


def run_attention_dump(tmp_path: Path, heads: int, length: int, dim: int, causal: bool) -> Path:
    problem = json.dumps(
        {"op": "attention", "heads": heads, "seq_len": length, "head_dim": dim, "causal": causal}
    )
    out = tmp_path / f"attention-{heads}x{length}x{dim}-{causal}"
    subprocess.run(
        [str(ref_dump_binary()), "--problem", problem, "--seed", "5", "--out", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    return out


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(("heads", "length", "dim"), ATTENTION_SHAPES)
def test_attention_reference_vs_torch(
    tmp_path: Path, heads: int, length: int, dim: int, causal: bool
):
    out = run_attention_dump(tmp_path, heads, length, dim, causal)
    q, k, v = (np.load(out / f"{name}.npy") for name in ("q", "k", "v"))
    for array in (q, k, v):
        assert array.dtype == np.float32 and array.shape == (heads, length, dim)
    ref = np.load(out / "ref.npy")
    assert ref.dtype == np.float64 and ref.shape == (heads, length, dim)

    expected = torch.nn.functional.scaled_dot_product_attention(
        torch.from_numpy(q).double(),
        torch.from_numpy(k).double(),
        torch.from_numpy(v).double(),
        is_causal=causal,
    )
    assert np.allclose(ref, expected.numpy(), rtol=0, atol=1e-12)


def test_attention_inputs_are_standard_normal_and_seeded(tmp_path: Path):
    out = run_attention_dump(tmp_path, 4, 128, 64, False)
    for name in ("q", "k", "v"):
        array = np.load(out / f"{name}.npy")
        assert abs(array.mean()) < 0.02 and abs(array.std() - 1.0) < 0.02
    again = run_attention_dump(tmp_path / "again", 4, 128, 64, False)
    assert np.array_equal(np.load(out / "q.npy"), np.load(again / "q.npy"))
    # The three tensors come from different streams.
    assert not np.array_equal(np.load(out / "q.npy"), np.load(out / "k.npy"))


def test_attention_problem_without_a_mask_field_is_rejected(tmp_path: Path):
    problem = json.dumps({"op": "attention", "heads": 1, "seq_len": 4, "head_dim": 4})
    result = subprocess.run(
        [str(ref_dump_binary()), "--problem", problem, "--seed", "1", "--out", str(tmp_path / "x")],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "causal" in result.stderr
