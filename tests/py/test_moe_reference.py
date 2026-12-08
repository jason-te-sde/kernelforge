"""kf-ref-dump's fp64 MoE reference and seeded inputs against independent float64 computations in
PyTorch, and the PyTorch baseline of spec section 10."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from kernelforge.baseline.torch_moe import moe_forward, route
from kernelforge.problems import PRIMARY, MoeProblem, problem_id, to_json, validation_shapes
from test_reference_vs_torch import ref_dump_binary

MOE_SHAPES = validation_shapes(PRIMARY["moe"])
SKEWS = ["none", "half_to_one"]


def dump(tmp_path: Path, problem: MoeProblem, seed: int = 7) -> tuple[Path, dict]:
    out = tmp_path / f"{problem.tokens}x{problem.d_model}x{problem.d_ff}-{problem.skew}-{seed}"
    done = subprocess.run(
        [
            str(ref_dump_binary()),
            "--problem",
            json.dumps(to_json(problem)),
            "--seed",
            str(seed),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return out, json.loads(done.stdout)


def load(out: Path) -> dict[str, np.ndarray]:
    return {
        name: np.load(out / f"{name}.npy")
        for name in ("x", "w_gate", "gate_bias", "w1", "w2", "ref", "topk_idx", "topk_w")
    }


def as_double(data: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {
        name: torch.from_numpy(data[name]).double()
        for name in ("x", "w_gate", "gate_bias", "w1", "w2")
    }


@pytest.mark.parametrize("skew", SKEWS)
@pytest.mark.parametrize("shape", MOE_SHAPES, ids=lambda p: f"t{p.tokens}")
def test_moe_reference_vs_torch_moe(tmp_path: Path, shape: MoeProblem, skew: str):
    problem = MoeProblem(shape.tokens, shape.d_model, shape.d_ff, 8, 2, skew)  # type: ignore[arg-type]
    out, _ = dump(tmp_path, problem)
    data = load(out)
    t, d, f, e, k = problem.tokens, problem.d_model, problem.d_ff, problem.experts, problem.top_k
    assert data["x"].shape == (t, d) and data["x"].dtype == np.float32
    assert data["w_gate"].shape == (d, e)
    assert data["gate_bias"].shape == (e,)
    assert data["w1"].shape == (e, d, f) and data["w2"].shape == (e, f, d)
    assert data["ref"].shape == (t, d) and data["ref"].dtype == np.float64
    assert data["topk_idx"].shape == (t, k) and data["topk_idx"].dtype == np.int32
    assert data["topk_w"].shape == (t, k) and data["topk_w"].dtype == np.float64

    inputs = as_double(data)
    expected = moe_forward(
        inputs["x"], inputs["w_gate"], inputs["gate_bias"], inputs["w1"], inputs["w2"], k
    )
    assert np.allclose(data["ref"], expected.numpy(), rtol=0, atol=1e-11)
    idx, w = route(inputs["x"], inputs["w_gate"], inputs["gate_bias"], k)
    assert np.array_equal(data["topk_idx"], idx.numpy())
    assert np.allclose(data["topk_w"], w.numpy(), rtol=0, atol=1e-13)


def test_the_input_generator_version_is_shared_by_the_tool_and_the_counts_cache(tmp_path: Path):
    # Both caches (kf-bench's reference and the routing counts) are keyed by it.
    from kernelforge.evaluator.routing import INPUTS_VERSION

    _, report = dump(tmp_path, MoeProblem(4, 8, 8, 8, 2, "none"))
    assert str(report["inputs_version"]) == INPUTS_VERSION


def test_the_reference_cache_file_carries_the_input_version(
    bench_exe, build_kernel, tmp_path: Path
):
    from kernelforge.evaluator.routing import INPUTS_VERSION
    from test_codegen_moe import MOE, bench, expect_ok

    problem = MoeProblem(9, 12, 20, 8, 2, "none")
    expect_ok(bench(bench_exe, build_kernel(MOE, problem), problem, tmp_path, seed=4))
    names = [p.name for p in (tmp_path / "reference").glob("*.ref")]
    assert f"{problem_id(problem)}-inputs{INPUTS_VERSION}-seed4.ref" in names


def test_gate_bias_follows_the_skew(tmp_path: Path):
    flat, _ = dump(tmp_path, MoeProblem(8, 16, 32, 8, 2, "none"))
    assert not np.load(flat / "gate_bias.npy").any()
    skewed, _ = dump(tmp_path, MoeProblem(8, 16, 32, 8, 2, "half_to_one"))
    assert np.array_equal(
        np.load(skewed / "gate_bias.npy"), np.array([0.75] + [0.0] * 7, dtype=np.float32)
    )


def test_inputs_follow_the_seeded_scaling(tmp_path: Path):
    out, _ = dump(tmp_path, MoeProblem(64, 256, 128, 8, 2, "none"))
    data = load(out)
    assert abs(data["x"].std() - 1.0) < 0.02
    assert abs(data["w_gate"].std() - 1 / np.sqrt(256)) < 0.05 / np.sqrt(256)
    assert abs(data["w1"].std() - 1 / np.sqrt(256)) < 0.05 / np.sqrt(256)
    assert abs(data["w2"].std() - 1 / np.sqrt(128)) < 0.05 / np.sqrt(128)
    # Different streams give different values, and the same seed gives the same bytes.
    assert not np.allclose(data["w1"].ravel()[:500] * 16, data["w2"].ravel()[:500] * np.sqrt(128))
    again, _ = dump(tmp_path / "again", MoeProblem(64, 256, 128, 8, 2, "none"))
    assert np.array_equal(data["x"], np.load(again / "x.npy"))
    other, _ = dump(tmp_path / "other", MoeProblem(64, 256, 128, 8, 2, "none"), seed=8)
    assert not np.array_equal(data["x"], np.load(other / "x.npy"))


def margins(data: dict[str, np.ndarray], k: int) -> np.ndarray:
    logits = data["x"].astype(np.float64) @ data["w_gate"].astype(np.float64)
    logits += data["gate_bias"].astype(np.float64)
    ordered = -np.sort(-logits, axis=1)
    # Every adjacent gap among the top k + 1 logits: the slots are compared in order.
    return np.min(ordered[:, :k] - ordered[:, 1 : k + 1], axis=1)


def test_margin_guard_redraws(tmp_path: Path):
    # 20000 tokens of d = 16 make a gap below 1e-3 between the k-th and (k+1)-th logit likely
    # for a few of them; the guard redraws those rows, so none is left.
    problem = MoeProblem(20000, 16, 8, 8, 2, "none")
    out, report = dump(tmp_path, problem, seed=3)
    assert report["redrawn_rows"] > 0
    assert margins(load(out), problem.top_k).min() >= 1e-3


def test_margin_guard_holds_for_the_skewed_problem_too(tmp_path: Path):
    problem = MoeProblem(5000, 16, 8, 8, 2, "half_to_one")
    out, _ = dump(tmp_path, problem, seed=4)
    assert margins(load(out), problem.top_k).min() >= 1e-3


def test_the_skew_sends_about_half_the_tokens_to_expert_zero(tmp_path: Path):
    problem = MoeProblem(4000, 32, 8, 8, 2, "half_to_one")
    out, _ = dump(tmp_path, problem, seed=1)
    fraction = (np.load(out / "topk_idx.npy") == 0).any(axis=1).mean()
    assert 0.40 < fraction < 0.60
    flat = MoeProblem(4000, 32, 8, 8, 2, "none")
    out, _ = dump(tmp_path / "flat", flat, seed=1)
    assert 0.2 < (np.load(out / "topk_idx.npy") == 0).any(axis=1).mean() < 0.3


def test_an_impossible_problem_is_rejected_by_name(tmp_path: Path):
    problem = json.dumps({**to_json(MoeProblem(4, 4, 4, 2, 2, "none")), "top_k": 3})
    result = subprocess.run(
        [str(ref_dump_binary()), "--problem", problem, "--seed", "1", "--out", str(tmp_path / "x")],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "top_k" in result.stderr


def test_the_torch_baseline_matches_the_reference_in_float32(tmp_path: Path):
    problem = MoeProblem(129, 64, 96, 8, 2, "half_to_one")
    out, _ = dump(tmp_path, problem)
    data = load(out)
    y = moe_forward(
        torch.from_numpy(data["x"]),
        torch.from_numpy(data["w_gate"]),
        torch.from_numpy(data["gate_bias"]),
        torch.from_numpy(data["w1"]),
        torch.from_numpy(data["w2"]),
        problem.top_k,
    )
    assert y.dtype == torch.float32
    assert np.abs(y.numpy().astype(np.float64) - data["ref"]).max() < 1e-4


def test_the_torch_baseline_loops_over_experts_with_index_select_and_index_add():
    source = (Path(__file__).parents[2] / "python/kernelforge/baseline/torch_moe.py").read_text()
    assert "index_select" in source and "index_add_" in source
    assert "not an optimised library operator" in source


def test_the_torch_baseline_on_a_hand_computed_case():
    x = torch.tensor([[2.0], [-1.0]], dtype=torch.float64)
    w_gate = torch.tensor(
        [[1.0, -1.0]], dtype=torch.float64
    )  # token 0 picks expert 0, token 1 picks 1
    w1 = torch.tensor([[[1.0]], [[0.5]]], dtype=torch.float64)
    w2 = torch.tensor([[[3.0]], [[4.0]]], dtype=torch.float64)
    y = moe_forward(x, w_gate, torch.zeros(2, dtype=torch.float64), w1, w2, 1)
    gelu = torch.nn.functional.gelu
    hidden = gelu(torch.tensor([2.0, -0.5], dtype=torch.float64), approximate="tanh")
    expected = (hidden * torch.tensor([3.0, 4.0], dtype=torch.float64)).reshape(2, 1)
    assert torch.allclose(y, expected, rtol=0, atol=1e-12)


def test_expert_counts_come_from_the_reference_routing(tmp_path: Path):
    from kernelforge.evaluator.routing import moe_expert_counts

    problem = MoeProblem(200, 16, 8, 8, 2, "half_to_one")
    out, _ = dump(tmp_path, problem, seed=1)
    want = np.bincount(np.load(out / "topk_idx.npy").ravel(), minlength=8).tolist()
    got = moe_expert_counts(problem, 1, ref_dump_binary(), tmp_path / "cache")
    assert got == want and sum(got) == 400
    # The second call is served from the cache file: it works without the tool.
    assert moe_expert_counts(problem, 1, tmp_path / "missing-tool", tmp_path / "cache") == want
    assert list((tmp_path / "cache").glob("*.counts.json"))


def test_the_counts_cache_is_keyed_by_the_input_generator_version(tmp_path: Path):
    from kernelforge.evaluator import routing

    problem = MoeProblem(50, 16, 8, 8, 2, "none")
    cache = tmp_path / "cache"
    cache.mkdir()
    stale = cache / f"{problem_id(problem)}-seed1.counts.json"
    stale.write_text(json.dumps([100, 0, 0, 0, 0, 0, 0, 0]))  # a file of the old naming
    got = routing.moe_expert_counts(problem, 1, ref_dump_binary(), cache)
    assert got != [100, 0, 0, 0, 0, 0, 0, 0] and sum(got) == 100
    assert f"-inputs{routing.INPUTS_VERSION}-" in next(
        p.name for p in cache.glob("*.counts.json") if p != stale
    )


def test_a_failing_ref_dump_raises_a_value_error_with_its_stderr(tmp_path: Path):
    from kernelforge.evaluator import routing

    script = tmp_path / "tool.sh"
    script.write_text("#!/bin/sh\necho 'boom: bad problem' >&2\nexit 1\n")
    script.chmod(0o755)
    with pytest.raises(ValueError, match="boom: bad problem"):
        routing.moe_expert_counts(MoeProblem(4, 4, 4, 2, 1, "none"), 1, script, tmp_path / "c")
