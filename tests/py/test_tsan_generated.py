"""Generated multi-threaded kernels under ThreadSanitizer.

kf-bench built with the `tsan` preset loads kernels compiled with -fsanitize=thread, so the
kernel's own accesses are instrumented. A data race between the tasks of a correct schedule fails
the run. Runs only when $KF_TSAN_BENCH names that kf-bench (CI builds it); $KF_SEED (default 0) and
$KF_SAMPLES (default 10) choose the schedules and are printed.
"""

import os

import numpy as np
import pytest

from conftest import tsan_bench_or_skip as tsan_bench
from kernelforge.codegen import generate
from kernelforge.codegen.compile import KernelCache, default_flags
from kernelforge.evaluator.bench import BenchCrash, BenchResult, run_bench
from kernelforge.paths import repo_root
from kernelforge.problems import PRIMARY, validation_shapes
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import validate_schedule

TOLERANCES = repo_root() / "results" / "tolerances.json"
KIND_PROBLEMS = {
    "gemm": "gemm",
    "attention": "attention",
    "attention_unfused": "attention",
    "moe": "moe",
}
MAX_DRAWS = 100


def threads_of(raw: dict) -> int:
    return int(raw["gemm"]["threads"] if raw["kind"] == "attention_unfused" else raw["threads"])


def multithreaded_schedules(kind: str, seed: int, count: int) -> list[dict]:
    """`count` sampled schedules of `kind` that run on more than one thread."""
    rng = np.random.default_rng(seed)
    found: list[dict] = []
    for _ in range(MAX_DRAWS * count):
        raw = sample_raw(kind, rng)
        if threads_of(raw) > 1:
            found.append(raw)
        if len(found) == count:
            return found
    raise AssertionError(f"no multi-threaded {kind} schedule in {MAX_DRAWS * count} draws")


@pytest.mark.parametrize("kind", sorted(KIND_PROBLEMS))
def test_sampled_multithreaded_schedules_are_race_free(kind, tmp_path):
    exe = tsan_bench()
    seed = int(os.environ.get("KF_SEED", "0"))
    count = int(os.environ.get("KF_SAMPLES", "10"))
    print(
        f"test_sampled_multithreaded_schedules_are_race_free[{kind}]: seed={seed} samples={count}"
    )
    cache = KernelCache(tmp_path / "kernels")
    flags = default_flags(repo_root(), sanitize="thread")
    for index, raw in enumerate(multithreaded_schedules(kind, seed, count)):
        for problem in validation_shapes(PRIMARY[KIND_PROBLEMS[kind]]):
            vs = validate_schedule(raw, problem)
            lib = cache.build(generate(vs), flags)
            result = run_bench(
                exe,
                lib,
                problem,
                seed=3,
                mode="validate",
                timing={},
                workers=threads_of(raw),
                reference_cache=tmp_path / "reference",
                tolerances=TOLERANCES,
            )
            context = f"seed={seed} #{index} {raw} {problem}"
            assert not isinstance(result, BenchCrash), f"{context}: {result.stderr_tail}"
            assert isinstance(result, BenchResult) and result.status == "ok", context


def test_the_sanitizer_flag_leaves_the_default_flags_alone():
    plain = default_flags(repo_root())
    assert not any("sanitize" in flag for flag in plain.flags)
    assert default_flags(repo_root(), sanitize="thread").flags[:-1] == plain.flags


def test_the_job_would_notice_a_race(tmp_path):
    # The negative control: the partition_overlap flaw makes two row tasks write the same tiles,
    # and the race is in the generated kernel. The same problem without the flaw is clean.
    from kernelforge.evaluator.flaws import tsan_reports_a_race

    cache = KernelCache(tmp_path / "kernels")
    assert tsan_reports_a_race(tsan_bench(), cache, tmp_path / "ref", "partition_overlap")
    assert not tsan_reports_a_race(tsan_bench(), cache, tmp_path / "ref", None)


def test_a_required_sanitizer_binary_that_is_missing_fails_instead_of_skipping(monkeypatch):
    monkeypatch.setenv("KF_TSAN_BENCH", "/nonexistent/kf-bench")
    monkeypatch.setenv("KF_REQUIRE_TSAN", "1")
    with pytest.raises(pytest.fail.Exception, match="ThreadSanitizer kf-bench"):
        tsan_bench()
    monkeypatch.delenv("KF_REQUIRE_TSAN")
    with pytest.raises(pytest.skip.Exception):
        tsan_bench()
