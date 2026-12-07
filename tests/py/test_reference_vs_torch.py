"""kf-ref-dump's fp64 GEMM reference against an independent float64 computation in PyTorch."""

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
