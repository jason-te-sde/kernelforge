"""The injected-flaw matrix: the validation catches every deliberate flaw and raises no alarm on
the same schedules built without it. The matrix is run by scripts/run-flaws.sh, as CI runs it."""

import subprocess
from pathlib import Path

import pytest

from conftest import tsan_bench_or_skip
from kernelforge.codegen.neon.common import KNOWN_FLAWS
from kernelforge.evaluator import flaws
from kernelforge.paths import repo_root

SCRIPT = repo_root() / "scripts" / "run-flaws.sh"
CONTROLLED = [name for name in KNOWN_FLAWS if name != "topk_unstable_tie"]


def run_script(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), *args], capture_output=True, text=True, cwd=repo_root()
    )


def test_the_matrix_lists_the_nine_flaws():
    assert len(KNOWN_FLAWS) == 9
    assert set(flaws.PLANS) == set(CONTROLLED)


@pytest.mark.parametrize("name", KNOWN_FLAWS)
def test_every_flaw_is_caught(name):
    done = run_script(name)
    assert done.returncode == 0, f"{name}:\n{done.stdout}\n{done.stderr}"
    assert f"{name}: CAUGHT" in done.stdout


@pytest.mark.parametrize("name", CONTROLLED)
def test_no_flaw_build_is_clean(name):
    done = run_script("--control", name)
    assert done.returncode == 0, f"{name}:\n{done.stdout}\n{done.stderr}"
    assert f"{name}: CLEAN" in done.stdout


def test_partition_overlap_is_a_data_race_under_tsan():
    done = run_script("--tsan-bench", str(tsan_bench_or_skip()), "partition_overlap")
    assert done.returncode == 0, f"{done.stdout}\n{done.stderr}"
    assert "tsan: data race reported" in done.stdout


@pytest.mark.parametrize("name", CONTROLLED)
def test_the_schedules_and_seeds_of_a_flaw_are_fixed(name):
    first, second = flaws.PLANS[name], flaws.plan_for(name)
    assert first == second
    assert first.cases and first.problems
    # The seeds are part of the printed output, so a failure can be reproduced.
    assert all(isinstance(case.seed, int) for case in first.cases)


def test_an_unknown_flaw_is_a_usage_error():
    done = run_script("no_such_flaw")
    assert done.returncode == 2
    assert "unknown flaw" in done.stderr


KERNEL = Path("0123abcd.so")
KERNEL_RACE = f"""WARNING: ThreadSanitizer: data race (pid=1)
  Write of size 8 at 0x1 by main thread:
    #0 micro_kernel<8, 12> <null> ({KERNEL.name}:arm64+0x7a10)
  Previous write of size 8 at 0x1 by thread T1:
    #0 micro_kernel<8, 12> <null> ({KERNEL.name}:arm64+0x7a10)
SUMMARY: ThreadSanitizer: data race ({KERNEL.name}:arm64+0x7a10) in micro_kernel
"""
POOL_RACE = """WARNING: ThreadSanitizer: data race (pid=1)
  Write of size 4 at 0x1 by main thread:
    #0 kf::ThreadPool::run() <null> (kf-bench:arm64+0x100)
  Previous write of size 4 at 0x1 by thread T1:
    #0 kf::ThreadPool::worker() <null> (kf-bench:arm64+0x200)
SUMMARY: ThreadSanitizer: data race (kf-bench:arm64+0x100) in kf::ThreadPool::run()
"""


def test_a_race_counts_only_when_an_access_is_in_the_generated_kernel():
    assert flaws.race_in_kernel(KERNEL_RACE, KERNEL)
    assert flaws.race_in_kernel(POOL_RACE + KERNEL_RACE, KERNEL)  # the report is not the tail
    assert not flaws.race_in_kernel(POOL_RACE, KERNEL)
    assert not flaws.race_in_kernel("", KERNEL)
    # A kernel frame without a report is not a race.
    assert not flaws.race_in_kernel(f"    #0 micro_kernel <null> ({KERNEL.name}:arm64+0x1)", KERNEL)


def run_of(status: str) -> flaws.Run:
    return flaws.Run(flaws.Case(0, {}), flaws.PRIMARY["gemm"], status, 1.0, "")


def test_only_an_incorrect_verdict_is_a_catch():
    assert flaws.caught_runs([run_of("ok"), run_of("incorrect")]) == [run_of("incorrect")]
    assert flaws.caught_runs([run_of("ok"), run_of("rejected")]) == []


def test_a_broken_harness_is_an_assertion_error(tmp_path):
    from kernelforge.codegen.compile import KernelCache

    assert issubclass(flaws.HarnessError, AssertionError)
    plan = flaws.Plan(
        "x", flaws.PLANS["gemm_drop_k_tail"].cases[:1], flaws.PLANS["gemm_drop_k_tail"].problems[:1]
    )
    with pytest.raises(flaws.HarnessError, match="exit 1"):
        flaws.run_plan(
            plan,
            None,
            exe=Path("/usr/bin/false"),
            cache=KernelCache(tmp_path / "kernels"),
            reference_cache=tmp_path / "ref",
            tolerances=tmp_path / "t.json",
            report=lambda _: None,
        )


def test_the_flaw_runners_have_no_default_report(tmp_path):
    from kernelforge.codegen.compile import KernelCache

    plan = flaws.PLANS["gemm_drop_k_tail"]
    with pytest.raises(TypeError, match="report"):
        flaws.run_plan(
            plan,
            None,
            exe=Path("/usr/bin/false"),
            cache=KernelCache(tmp_path / "kernels"),
            reference_cache=tmp_path / "ref",
            tolerances=tmp_path / "t.json",
        )
    with pytest.raises(TypeError, match="report"):
        flaws.check_flaw("gemm_drop_k_tail")
    with pytest.raises(TypeError, match="report"):
        flaws.topk_flaw_fails_its_test(tmp_path)
