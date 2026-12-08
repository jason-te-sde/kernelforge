"""The injected-flaw matrix: the validation catches every deliberate flaw and raises no alarm on
the same schedules built without it. The matrix is run by scripts/run-flaws.sh, as CI runs it."""

import os
import subprocess
from pathlib import Path

import pytest

from kernelforge.codegen.neon.common import KNOWN_FLAWS
from kernelforge.evaluator import flaws
from kernelforge.paths import repo_root

SCRIPT = repo_root() / "scripts" / "run-flaws.sh"
CONTROLLED = [name for name in KNOWN_FLAWS if name != "topk_unstable_tie"]


def run_script(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), *args], capture_output=True, text=True, cwd=repo_root()
    )


def tsan_bench() -> Path | None:
    override = os.environ.get("KF_TSAN_BENCH")
    path = Path(override) if override else repo_root() / "build" / "tsan" / "src" / "kf-bench"
    return path if path.is_file() else None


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


@pytest.mark.skipif(tsan_bench() is None, reason="no ThreadSanitizer kf-bench (build/tsan)")
def test_partition_overlap_is_a_data_race_under_tsan():
    done = run_script("--tsan-bench", str(tsan_bench()), "partition_overlap")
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
