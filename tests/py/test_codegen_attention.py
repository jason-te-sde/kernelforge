"""The attention generators: determinism, formatting, validation of the compiled kernels and the
two deliberate flaws that live in the attention code."""

import os
import subprocess

import numpy as np
import pytest

from kernelforge.codegen import GENERATOR_VERSIONS, generate
from kernelforge.evaluator.bench import BenchResult, run_bench
from kernelforge.paths import repo_root
from kernelforge.problems import AttentionProblem
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import validate_schedule

TOLERANCES = repo_root() / "results" / "tolerances.json"
TARGET = AttentionProblem(3, 130, 64, False)
CAUSAL_TARGET = AttentionProblem(3, 130, 64, True)

FUSED = {
    "kind": "attention",
    "br": 16,
    "bc": 16,
    "mr": 8,
    "nr": 8,
    "exp_impl": "libm",
    "k_unroll": 2,
    "kv_prefetch": False,
    "threads": 1,
    "partition": "heads",
}
UNFUSED = {
    "kind": "attention_unfused",
    "gemm": {
        "kind": "gemm",
        "mr": 8,
        "nr": 8,
        "kc": 64,
        "mc": 64,
        "nc": 256,
        "outer_order": "jc_pc_ic",
        "inner_order": "jr_ir",
        "pack_a": True,
        "pack_b": True,
        "k_unroll": 2,
        "prefetch": "off",
        "prefetch_distance": 1,
        "threads": 1,
        "partition": "rows",
        "fuse_epilogue": True,
    },
}


def bench(exe, lib, problem, tmp_path, workers=8, seed=3):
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
    )


def expect_ok(result, context=""):
    assert isinstance(result, BenchResult), f"{context}: {result}"
    assert result.status == "ok", f"{context}: {result.verdict}"


def validated(raw, problem=TARGET):
    return validate_schedule(raw, problem)


def test_generate_is_deterministic():
    for kind in ("attention", "attention_unfused"):
        for seed in range(5):
            raw = sample_raw(kind, np.random.default_rng(seed))
            assert generate(validated(raw)) == generate(validated(raw))


@pytest.mark.parametrize("kind", ["attention", "attention_unfused"])
def test_generated_source_is_formatted(tmp_path, kind):
    for seed in range(10):
        vs = validated(sample_raw(kind, np.random.default_rng(seed)))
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
        assert result.returncode == 0, f"{kind} seed {seed}:\n{result.stderr[:2000]}"


@pytest.mark.parametrize("raw", [FUSED, UNFUSED])
def test_source_carries_the_schedule_hash_and_its_kinds_generator_version(raw):
    vs = validated(raw)
    source = generate(vs)
    assert vs.hash in source
    assert f'"{GENERATOR_VERSIONS[raw["kind"]]}"' in source
    assert "KF_OP_ATTENTION" in source
    assert "Co-Authored" not in source


def test_fused_source_runs_one_parallel_region_and_unfused_three_per_head():
    assert generate(validated(FUSED)).count("api->parallel_for") == 1
    assert generate(validated(UNFUSED)).count("api->parallel_for") == 3


def code_of(source):
    return [line for line in source.splitlines() if not line.startswith("//")]


@pytest.mark.parametrize(
    ("raw", "flaws"),
    [(FUSED, ("softmax_no_rescale", "causal_off_by_one")), (UNFUSED, ("causal_off_by_one",))],
)
def test_the_attention_flaws_change_only_the_banner_of_the_source(raw, flaws):
    # The flaws live in softmax.h and are switched on by the compiler flag.
    vs = validated(raw)
    plain = generate(vs)
    for flaw in flaws:
        flawed = generate(vs, flaw=flaw)
        assert f"DELIBERATE FLAW: {flaw}" in flawed
        assert code_of(flawed) == code_of(plain)


def test_random_attention_schedules_validate(bench_exe, build_kernel, tmp_path):
    seed = int(os.environ.get("KF_SEED", "0"))
    print(f"test_random_attention_schedules_validate: seed={seed}")
    rng = np.random.default_rng(seed)
    for index in range(int(os.environ.get("KF_SAMPLES", "20"))):
        raw = sample_raw("attention", rng)
        lib = build_kernel(raw, TARGET)
        # `causal` is a runtime argument, so one library serves both masks.
        for problem in (TARGET, CAUSAL_TARGET):
            result = bench(bench_exe, lib, problem, tmp_path)
            expect_ok(result, f"seed={seed} #{index} {raw} {problem}")


def test_attention_threads_exceed_heads(bench_exe, build_kernel, tmp_path):
    problem = AttentionProblem(3, 130, 64, True)
    raw = {**FUSED, "threads": 8, "partition": "heads"}
    result = bench(bench_exe, build_kernel(raw, problem), problem, tmp_path)
    expect_ok(result)
    assert result.threads == 8 and result.workers == 8


@pytest.mark.parametrize("partition", ["heads", "q_blocks", "heads_x_q_blocks"])
@pytest.mark.parametrize("threads", [2, 6])
@pytest.mark.parametrize("causal", [False, True])
def test_partitions_agree(bench_exe, build_kernel, tmp_path, partition, threads, causal):
    problem = AttentionProblem(3, 130, 64, causal)
    raw = {**FUSED, "br": 16, "bc": 32, "threads": threads, "partition": partition}
    expect_ok(bench(bench_exe, build_kernel(raw, problem), problem, tmp_path))


@pytest.mark.parametrize(
    ("br", "bc", "mr", "nr"),
    [(8, 256, 16, 4), (128, 16, 4, 16), (64, 64, 12, 8), (32, 128, 12, 4)],
)
def test_blocks_larger_than_the_problem_and_ragged_register_tiles(
    bench_exe, build_kernel, tmp_path, br, bc, mr, nr
):
    for problem in (AttentionProblem(2, 17, 64, True), AttentionProblem(2, 17, 24, False)):
        raw = {**FUSED, "br": br, "bc": bc, "mr": mr, "nr": nr, "exp_impl": "neon_poly"}
        expect_ok(bench(bench_exe, build_kernel(raw, problem), problem, tmp_path), str(raw))


def test_head_dim_that_is_not_a_multiple_of_the_register_tile(bench_exe, build_kernel, tmp_path):
    problem = AttentionProblem(2, 40, 20, True)
    raw = {**FUSED, "br": 16, "bc": 16, "mr": 8, "nr": 12, "kv_prefetch": True}
    expect_ok(bench(bench_exe, build_kernel(raw, problem), problem, tmp_path))


def test_fused_workspace_is_the_documented_size(bench_exe, build_kernel, tmp_path):
    # Per task: S (br*bc) + O_acc (br*d) + m and l (2*br) + packed K and V (2*bc*d) floats, each
    # task rounded up to 128 bytes, plus 128 bytes of alignment slack.
    raw = {**FUSED, "br": 16, "bc": 64, "threads": 4, "partition": "heads"}
    result = bench(bench_exe, build_kernel(raw, TARGET), TARGET, tmp_path)
    expect_ok(result)
    floats = 16 * 64 + 16 * 64 + 2 * 16 + 2 * 64 * 64
    assert result.workspace_bytes == 4 * (-(-floats * 4 // 128) * 128) + 128


def test_unfused_attention_validates(bench_exe, build_kernel, tmp_path):
    for problem in (TARGET, CAUSAL_TARGET):
        result = bench(bench_exe, build_kernel(UNFUSED, problem), problem, tmp_path)
        expect_ok(result, str(problem))
        # One head's L x L scores live in the workspace.
        assert result.workspace_bytes >= 130 * 130 * 4


def test_random_unfused_schedules_validate(bench_exe, build_kernel, tmp_path):
    rng = np.random.default_rng(int(os.environ.get("KF_SEED", "0")))
    for index in range(8):
        raw = sample_raw("attention_unfused", rng)
        lib = build_kernel(raw, TARGET)
        for problem in (TARGET, CAUSAL_TARGET):
            expect_ok(bench(bench_exe, lib, problem, tmp_path), f"#{index} {raw}")


def test_unfused_threads_exceed_rows(bench_exe, build_kernel, tmp_path):
    problem = AttentionProblem(2, 17, 64, True)
    raw = {**UNFUSED, "gemm": {**UNFUSED["gemm"], "threads": 8, "partition": "cols"}}
    result = bench(bench_exe, build_kernel(raw, problem), problem, tmp_path)
    expect_ok(result)
    assert result.threads == 8


def test_flaw_softmax_no_rescale_is_caught(bench_exe, build_kernel, tmp_path):
    # bc = 16 splits L = 130 into nine blocks, so the running maximum moves.
    lib = build_kernel(FUSED, TARGET, flaw="softmax_no_rescale")
    result = bench(bench_exe, lib, TARGET, tmp_path)
    assert isinstance(result, BenchResult) and result.status == "incorrect", result


def test_flaw_causal_off_by_one_is_caught_on_causal_problems_only(
    bench_exe, build_kernel, tmp_path
):
    lib = build_kernel(FUSED, CAUSAL_TARGET, flaw="causal_off_by_one")
    flawed = bench(bench_exe, lib, CAUSAL_TARGET, tmp_path)
    assert isinstance(flawed, BenchResult) and flawed.status == "incorrect", flawed
    # Without a mask the flawed function is never consulted, so the same library passes.
    expect_ok(bench(bench_exe, lib, TARGET, tmp_path))


def test_flaw_causal_off_by_one_is_caught_in_the_unfused_kernel(bench_exe, build_kernel, tmp_path):
    lib = build_kernel(UNFUSED, CAUSAL_TARGET, flaw="causal_off_by_one")
    flawed = bench(bench_exe, lib, CAUSAL_TARGET, tmp_path)
    assert isinstance(flawed, BenchResult) and flawed.status == "incorrect", flawed


GEMM_FLAWS = ["gemm_drop_k_tail", "gemm_edge_tile_skip", "pack_b_stride_slip", "partition_overlap"]
OTHER_FLAWS = ["gelu_wrong_constant", "moe_drop_overflow_tokens", "topk_unstable_tie"]


@pytest.mark.parametrize(
    ("raw", "flaw"),
    [(FUSED, flaw) for flaw in [*GEMM_FLAWS, *OTHER_FLAWS]]
    # The unfused softmax pass sees each row in one block, so the rescale flaw changes nothing
    # there: it is not one of that kernel's flaws.
    + [(UNFUSED, flaw) for flaw in [*GEMM_FLAWS, *OTHER_FLAWS, "softmax_no_rescale"]],
)
def test_a_flaw_the_kind_does_not_contain_is_refused(raw, flaw):
    # Otherwise the kernel would be correct and still carry a DELIBERATE FLAW banner.
    with pytest.raises(ValueError, match=flaw):
        generate(validated(raw), flaw=flaw)
