"""The MoE generator: determinism, formatting, validation of the compiled kernels, the
determinism of the output across thread counts and the deliberate flaws that live in the MoE
code."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from kernelforge.baseline.torch_moe import moe_forward
from kernelforge.codegen import GENERATOR_VERSIONS, generate
from kernelforge.evaluator.bench import BenchCrash, BenchResult, run_bench
from kernelforge.paths import repo_root
from kernelforge.problems import MoeProblem, to_json
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import validate_schedule
from test_reference_vs_torch import ref_dump_binary

TOLERANCES = repo_root() / "results" / "tolerances.json"
TARGET = MoeProblem(33, 48, 80, 8, 2, "none")
SKEWED = MoeProblem(33, 48, 80, 8, 2, "half_to_one")
# Three tokens per block row and a K above every small kc: several pc blocks and partial tiles.
RAGGED = MoeProblem(40, 130, 200, 4, 2, "none")

MOE = {
    "kind": "moe",
    "mr": 8,
    "nr": 8,
    "kc": 64,
    "mc": 32,
    "nc": 256,
    "k_unroll": 2,
    "threads": 1,
    "partition": "by_expert",
    "fuse_gating": True,
    "fuse_gelu": True,
    "fuse_combine": True,
}
UNFUSED = {**MOE, "fuse_gating": False, "fuse_gelu": False, "fuse_combine": False}


def bench(exe, lib, problem, tmp_path, workers=8, seed=3, dump=None):
    return run_bench(
        exe,
        lib,
        problem,
        seed=seed,
        mode="validate",
        timing={},
        workers=workers,
        reference_cache=tmp_path / "reference",
        tolerances=TOLERANCES,
        dump_outputs=dump,
    )


def expect_ok(result, context=""):
    assert isinstance(result, BenchResult), f"{context}: {result}"
    assert result.status == "ok", f"{context}: {result.verdict}"


def validated(raw, problem=TARGET):
    return validate_schedule(raw, problem)


def test_generate_is_deterministic():
    for seed in range(5):
        raw = sample_raw("moe", np.random.default_rng(seed))
        assert generate(validated(raw)) == generate(validated(raw))


def test_generated_source_is_formatted(tmp_path):
    for seed in range(10):
        vs = validated(sample_raw("moe", np.random.default_rng(seed)))
        path = tmp_path / f"kernel{seed}.cc"
        path.write_text(generate(vs))
        result = subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "clang-format",
                f"--style=file:{repo_root() / '.clang-format'}",
                "--dry-run",
                "--Werror",
                str(path),
            ],
            capture_output=True,
            text=True,
            cwd=repo_root(),
        )
        assert result.returncode == 0, f"seed {seed}:\n{result.stderr[:2000]}"


def test_source_carries_the_schedule_hash_and_the_moe_generator_version():
    vs = validated(MOE)
    source = generate(vs)
    assert vs.hash in source
    assert f'"{GENERATOR_VERSIONS["moe"]}"' in source
    assert "KF_OP_MOE" in source
    assert "Co-Authored" not in source


@pytest.mark.parametrize(
    ("overrides", "regions"),
    [
        ({}, 6),  # gating, routing, gather, two grouped GEMMs, combine
        ({"fuse_gating": False}, 7),
        ({"fuse_gelu": False}, 7),
        ({"fuse_combine": False}, 7),
        ({"fuse_gating": False, "fuse_gelu": False, "fuse_combine": False}, 9),
    ],
)
def test_the_phases_are_separated_by_parallel_regions(overrides, regions):
    source = generate(validated({**MOE, **overrides}))
    assert source.count("api->parallel_for") == regions


def code_of(source):
    return [line for line in source.splitlines() if not line.startswith("//")]


@pytest.mark.parametrize("flaw", ["moe_drop_overflow_tokens", "topk_unstable_tie"])
def test_the_moe_flaws_change_only_the_banner_of_the_source(flaw):
    # They live in moe.h and topk.h and are switched on by the compiler flag.
    vs = validated(MOE)
    flawed = generate(vs, flaw=flaw)
    assert f"DELIBERATE FLAW: {flaw}" in flawed
    assert code_of(flawed) == code_of(generate(vs))


def test_random_moe_schedules_validate(bench_exe, build_kernel, tmp_path):
    seed = int(os.environ.get("KF_SEED", "0"))
    print(f"test_random_moe_schedules_validate: seed={seed}")
    rng = np.random.default_rng(seed)
    for index in range(int(os.environ.get("KF_SAMPLES", "20"))):
        raw = sample_raw("moe", rng)
        lib = build_kernel(raw, TARGET)
        # The skew is a property of the inputs, so one library serves both problems.
        for problem in (TARGET, SKEWED):
            expect_ok(bench(bench_exe, lib, problem, tmp_path), f"seed={seed} #{index} {raw}")


def expert_counts(problem, seed, tmp_path):
    out = tmp_path / f"counts-{problem.skew}-{seed}"
    subprocess.run(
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
    )
    return np.bincount(np.load(out / "topk_idx.npy").ravel(), minlength=problem.experts)


# The seed whose routing of the validation problem below leaves experts without tokens.
ZERO_SEED = 3


def test_moe_expert_with_zero_tokens(bench_exe, build_kernel, tmp_path):
    problem = MoeProblem(7, 24, 40, 8, 2, "half_to_one")
    counts = expert_counts(problem, ZERO_SEED, tmp_path)
    assert (counts == 0).any(), f"seed {ZERO_SEED} routes a token to every expert: {counts}"
    for raw in (MOE, {**MOE, "threads": 4, "partition": "by_tiles"}, UNFUSED):
        result = bench(bench_exe, build_kernel(raw, problem), problem, tmp_path, seed=ZERO_SEED)
        expect_ok(result, str(raw))


def read_outputs(directory: Path) -> dict[str, bytes]:
    return {name: (directory / f"{name}.npy").read_bytes() for name in ("y", "topk_idx", "topk_w")}


@pytest.mark.parametrize("partition", ["by_expert", "by_tiles"])
@pytest.mark.parametrize("fusion", [True, False])
@pytest.mark.parametrize("problem", [TARGET, SKEWED], ids=["none", "half_to_one"])
def test_moe_output_bit_identical_across_thread_counts(
    bench_exe, build_kernel, tmp_path, partition, fusion, problem
):
    outputs = {}
    for threads in (1, 4, 8):
        raw = {
            **MOE,
            "threads": threads,
            "partition": partition,
            "fuse_gating": fusion,
            "fuse_gelu": fusion,
            "fuse_combine": fusion,
        }
        dump = tmp_path / f"out-{threads}"
        dump.mkdir()
        result = bench(bench_exe, build_kernel(raw, problem), problem, tmp_path, dump=dump)
        expect_ok(result, str(raw))
        outputs[threads] = read_outputs(dump)
    assert outputs[1] == outputs[4] == outputs[8]


def test_moe_output_does_not_depend_on_the_partition(bench_exe, build_kernel, tmp_path):
    outputs = {}
    for partition in ("by_expert", "by_tiles"):
        raw = {**MOE, "threads": 6, "partition": partition}
        dump = tmp_path / partition
        dump.mkdir()
        expect_ok(bench(bench_exe, build_kernel(raw, SKEWED), SKEWED, tmp_path, dump=dump))
        outputs[partition] = read_outputs(dump)
    assert outputs["by_expert"] == outputs["by_tiles"]


@pytest.mark.parametrize("partition", ["by_expert", "by_tiles"])
@pytest.mark.parametrize("threads", [2, 6])
def test_partitions_agree(bench_exe, build_kernel, tmp_path, partition, threads):
    raw = {**MOE, "threads": threads, "partition": partition, "mc": 32, "nc": 256}
    for problem in (TARGET, SKEWED):
        expect_ok(bench(bench_exe, build_kernel(raw, problem), problem, tmp_path))


@pytest.mark.parametrize(
    ("mr", "nr", "kc", "k_unroll"),
    [(4, 16, 64, 1), (16, 4, 64, 8), (12, 8, 128, 4), (8, 12, 192, 2), (4, 4, 64, 4)],
)
def test_register_tiles_and_k_blocking_that_do_not_divide_the_problem(
    bench_exe, build_kernel, tmp_path, mr, nr, kc, k_unroll
):
    raw = {**MOE, "mr": mr, "nr": nr, "kc": kc, "k_unroll": k_unroll, "threads": 2}
    for fusion in (True, False):
        raw = {**raw, "fuse_gating": fusion, "fuse_gelu": fusion, "fuse_combine": fusion}
        expect_ok(bench(bench_exe, build_kernel(raw, RAGGED), RAGGED, tmp_path), str(raw))


def test_blocks_smaller_than_an_experts_tokens_split_the_expert_into_items(
    bench_exe, build_kernel, tmp_path
):
    # mc = 32 against about 200 tokens per expert splits an expert's rows; d_ff = 300 is above
    # nc = 256, so the first product has two n blocks per m block (d = 130 has one).
    for problem in (
        MoeProblem(400, 130, 200, 2, 1, "none"),
        MoeProblem(400, 130, 300, 2, 1, "none"),
    ):
        for partition in ("by_expert", "by_tiles"):
            raw = {**MOE, "threads": 6, "partition": partition}
            expect_ok(bench(bench_exe, build_kernel(raw, problem), problem, tmp_path), partition)


def test_by_expert_and_by_tiles_are_byte_identical_when_experts_span_several_n_blocks(
    bench_exe, build_kernel, tmp_path
):
    problem = MoeProblem(400, 130, 300, 2, 1, "none")
    outputs = {}
    for partition in ("by_expert", "by_tiles"):
        for threads in (1, 6):
            raw = {**MOE, "threads": threads, "partition": partition}
            dump = tmp_path / f"{partition}-{threads}"
            dump.mkdir()
            expect_ok(bench(bench_exe, build_kernel(raw, problem), problem, tmp_path, dump=dump))
            outputs[partition, threads] = read_outputs(dump)
    assert len({tuple(sorted(v.items())) for v in outputs.values()}) == 1


@pytest.mark.parametrize(("experts", "top_k"), [(2, 2), (3, 3), (4, 1), (8, 4), (5, 3), (64, 2)])
def test_expert_and_top_k_counts(bench_exe, build_kernel, tmp_path, experts, top_k):
    problem = MoeProblem(25, 24, 40, experts, top_k, "none")
    for raw in (MOE, UNFUSED):
        expect_ok(bench(bench_exe, build_kernel(raw, problem), problem, tmp_path), str(problem))


def test_threads_exceed_experts(bench_exe, build_kernel, tmp_path):
    problem = MoeProblem(25, 24, 40, 2, 1, "none")
    raw = {**MOE, "threads": 8, "partition": "by_expert"}
    result = bench(bench_exe, build_kernel(raw, problem), problem, tmp_path)
    expect_ok(result)
    assert result.threads == 8 and result.workers == 8


def test_an_unsupported_top_k_is_a_kernel_error_not_a_wrong_answer(
    bench_exe, build_kernel, tmp_path
):
    problem = MoeProblem(8, 16, 16, 8, 5, "none")
    outcome = bench(bench_exe, build_kernel(MOE, problem), problem, tmp_path)
    assert isinstance(outcome, BenchCrash) and outcome.signal_or_code == 3


def test_workspace_is_the_documented_size(bench_exe, build_kernel, tmp_path):
    def up(n):
        return -(-n // 128) * 128

    t, d, f, e, k = TARGET.tokens, TARGET.d_model, TARGET.d_ff, TARGET.experts, TARGET.top_k
    shared = up((e + 1) * 8) + up(t * k * 4) + up(t * k * d * 4) + up(t * k * f * 4)
    shared += up(t * k * d * 4)  # the slot buffer
    a_block = up(32 * 64 * 4)  # mc x kc floats
    b_block = up(64 * 256 * 4)  # kc x nc floats
    fused = shared + 4 * (a_block + b_block + up(32 * 256 * 4)) + 128
    raw = {**MOE, "threads": 4, "partition": "by_tiles"}
    result = bench(bench_exe, build_kernel(raw, TARGET), TARGET, tmp_path)
    expect_ok(result)
    assert result.workspace_bytes == fused
    unfused = shared + up(t * e * 4) + up(t * k * d * 4) + 4 * (a_block + b_block) + 128
    raw = {**UNFUSED, "threads": 4, "partition": "by_tiles"}
    result = bench(bench_exe, build_kernel(raw, TARGET), TARGET, tmp_path)
    expect_ok(result)
    assert result.workspace_bytes == unfused


def test_the_kernel_agrees_with_the_torch_baseline(bench_exe, build_kernel, tmp_path):
    problem = MoeProblem(129, 64, 96, 8, 2, "half_to_one")
    raw = {**MOE, "threads": 4, "partition": "by_tiles"}
    dump = tmp_path / "out"
    dump.mkdir()
    expect_ok(bench(bench_exe, build_kernel(raw, problem), problem, tmp_path, seed=5, dump=dump))
    inputs = tmp_path / "inputs"
    subprocess.run(
        [
            str(ref_dump_binary()),
            "--problem",
            json.dumps(to_json(problem)),
            "--seed",
            "5",
            "--out",
            str(inputs),
        ],
        check=True,
        capture_output=True,
    )
    names = ("x", "w_gate", "gate_bias", "w1", "w2")
    expected = moe_forward(*(torch.from_numpy(np.load(inputs / f"{n}.npy")) for n in names), 2)
    got = np.load(dump / "y.npy")
    assert np.abs(got - expected.numpy()).max() < 1e-4
    assert np.array_equal(np.load(dump / "topk_idx.npy"), np.load(inputs / "topk_idx.npy"))


def test_flaw_moe_drop_overflow_tokens_is_caught(bench_exe, build_kernel, tmp_path):
    # Expert 0 receives far more than T k / E tokens under the skew, so it overflows.
    lib = build_kernel(MOE, SKEWED, flaw="moe_drop_overflow_tokens")
    result = bench(bench_exe, lib, SKEWED, tmp_path)
    assert isinstance(result, BenchResult) and result.status == "incorrect", result
    assert result.verdict["max_abs_err"] > 1e-2


def test_flaw_moe_drop_overflow_tokens_is_caught_by_the_unfused_kernel_too(
    bench_exe, build_kernel, tmp_path
):
    lib = build_kernel(UNFUSED, SKEWED, flaw="moe_drop_overflow_tokens")
    result = bench(bench_exe, lib, SKEWED, tmp_path)
    assert isinstance(result, BenchResult) and result.status == "incorrect", result


@pytest.mark.parametrize("flaw", ["gelu_wrong_constant", "pack_b_stride_slip"])
@pytest.mark.parametrize("raw", [MOE, UNFUSED], ids=["fused", "unfused"])
def test_the_header_flaws_in_the_moe_closure_are_caught(
    bench_exe, build_kernel, tmp_path, flaw, raw
):
    lib = build_kernel(raw, TARGET, flaw=flaw)
    result = bench(bench_exe, lib, TARGET, tmp_path)
    assert isinstance(result, BenchResult) and result.status == "incorrect", result


def test_flaw_topk_unstable_tie_builds_and_matches_without_ties(bench_exe, build_kernel, tmp_path):
    # Ties do not occur in the seeded inputs (the margin guard), so validation passes; the
    # tie-breaking itself is caught by TopkTest.TiesGoToLowerIndex built with the flaw.
    lib = build_kernel(MOE, TARGET, flaw="topk_unstable_tie")
    expect_ok(bench(bench_exe, lib, TARGET, tmp_path))


REFUSED = [
    "gemm_drop_k_tail",
    "gemm_edge_tile_skip",
    "partition_overlap",
    "softmax_no_rescale",
    "causal_off_by_one",
]


@pytest.mark.parametrize("flaw", REFUSED)
def test_a_flaw_the_moe_kernel_does_not_contain_is_refused(flaw):
    # Otherwise the kernel would be correct and still carry a DELIBERATE FLAW banner.
    with pytest.raises(ValueError, match=flaw):
        generate(validated(MOE), flaw=flaw)


def test_dump_outputs_is_refused_when_timing(bench_exe, build_kernel, tmp_path):
    # The flag is test support for validation runs: no side I/O in the timing path.
    dump = tmp_path / "out"
    dump.mkdir()
    outcome = run_bench(
        bench_exe,
        build_kernel(MOE, TARGET),
        TARGET,
        seed=3,
        mode="validate-time",
        timing={"min_repeats": 1, "max_repeats": 1, "min_seconds": 0},
        workers=1,
        reference_cache=tmp_path / "reference",
        tolerances=TOLERANCES,
        dump_outputs=dump,
    )
    assert isinstance(outcome, BenchCrash) and outcome.signal_or_code == 2
    assert "dump-outputs" in outcome.stderr_tail
    assert not list(dump.iterdir())


@pytest.mark.parametrize("header", ["topk.h", "moe.h"])
def test_the_gating_headers_use_no_double_precision(header):
    # The whole gating pass is fp32 (spec section 2): logits and the top-k softmax.
    text = (repo_root() / "include" / "kf" / "kernels" / header).read_text()
    code = "\n".join(line.split("//")[0] for line in text.splitlines())
    assert "double" not in code and "f64" not in code


def test_the_tolerances_file_holds_both_moe_keys():
    tolerances = json.loads(TOLERANCES.read_text())
    assert tolerances["moe_tau"] > 0 and tolerances["moe_w_tau"] > 0


def test_a_bench_without_the_weight_tolerance_names_the_missing_key(
    bench_exe, build_kernel, tmp_path
):
    only_tau = tmp_path / "tolerances.json"
    only_tau.write_text(json.dumps({"moe_tau": 1e-3}))
    outcome = run_bench(
        bench_exe,
        build_kernel(MOE, TARGET),
        TARGET,
        seed=3,
        mode="validate",
        timing={},
        workers=1,
        reference_cache=tmp_path / "reference",
        tolerances=only_tau,
    )
    assert isinstance(outcome, BenchCrash) and "moe_w_tau" in outcome.stderr_tail


def test_the_verdict_reports_the_weight_error(bench_exe, build_kernel, tmp_path):
    result = bench(bench_exe, build_kernel(MOE, TARGET), TARGET, tmp_path)
    expect_ok(result)
    assert 0.0 <= result.verdict["max_w_err"] <= json.loads(TOLERANCES.read_text())["moe_w_tau"]
