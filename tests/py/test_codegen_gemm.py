"""The GEMM generator: determinism, formatting and the flaws it can emit."""

import subprocess

import numpy as np
import pytest

from kernelforge.codegen import GENERATOR_VERSIONS, generate
from kernelforge.codegen.compile import default_flags
from kernelforge.paths import repo_root
from kernelforge.problems import GemmProblem
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import validate_schedule

PROBLEM = GemmProblem(129, 67, 300, "bias_gelu")


def validated(seed: int, problem=PROBLEM):
    return validate_schedule(sample_raw("gemm", np.random.default_rng(seed)), problem)


def test_generate_is_deterministic():
    for seed in range(5):
        assert generate(validated(seed)) == generate(validated(seed))


def test_generated_source_is_formatted(tmp_path):
    for seed in range(20):
        path = tmp_path / f"kernel{seed}.cc"
        path.write_text(generate(validated(seed)))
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


def test_source_carries_the_schedule_hash_and_generator_version():
    vs = validated(1)
    source = generate(vs)
    assert vs.hash in source
    assert f'"{GENERATOR_VERSIONS["gemm"]}"' in source
    assert "Co-Authored" not in source


def test_unfused_epilogue_gets_a_separate_pass():
    raw = sample_raw("gemm", np.random.default_rng(2), fixed={"fuse_epilogue": False})
    source = generate(validate_schedule(raw, PROBLEM))
    assert source.count("parallel_for") == 2


def test_flaws_change_the_source_and_unknown_flaws_are_refused():
    raw = sample_raw("gemm", np.random.default_rng(4), fixed={"threads": 4, "partition": "rows"})
    vs = validate_schedule(raw, PROBLEM)
    plain = generate(vs)
    assert generate(vs, flaw="gemm_drop_k_tail") != plain
    assert generate(vs, flaw="partition_overlap") != plain
    with pytest.raises(ValueError, match="flaw"):
        generate(vs, flaw="no_such_flaw")


def test_partition_overlap_needs_row_tasks():
    raw = sample_raw("gemm", np.random.default_rng(4), fixed={"threads": 4, "partition": "cols"})
    with pytest.raises(ValueError, match="partition_overlap"):
        generate(validate_schedule(raw, PROBLEM), flaw="partition_overlap")


def test_default_flags_are_the_documented_set():
    flags = default_flags(repo_root()).flags
    for banned in ("-ffast-math", "-march", "-mcpu"):
        assert not any(f.startswith(banned) for f in flags)
    assert {"-std=c++20", "-O3", "-DNDEBUG", "-fPIC", "-shared", "-fno-exceptions"} <= set(flags)
    assert "-fvisibility=hidden" in flags and "-Werror" in flags
    assert "-DKF_FLAW_GEMM_DROP_K_TAIL" in default_flags(repo_root(), flaw="gemm_drop_k_tail").flags


@pytest.mark.parametrize("flaw", [None, "gemm_drop_k_tail", "partition_overlap"])
@pytest.mark.parametrize("packing", [(True, True), (False, False), (True, False), (False, True)])
@pytest.mark.parametrize("fuse", [True, False])
def test_every_emitted_variant_is_formatted(tmp_path, flaw, packing, fuse):
    raw = sample_raw(
        "gemm",
        np.random.default_rng(9),
        fixed={
            "pack_a": packing[0],
            "pack_b": packing[1],
            "fuse_epilogue": fuse,
            "threads": 4,
            "partition": "rows",
        },
    )
    path = tmp_path / "kernel.cc"
    path.write_text(generate(validate_schedule(raw, PROBLEM), flaw=flaw))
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
    assert result.returncode == 0, result.stderr[:2000]
