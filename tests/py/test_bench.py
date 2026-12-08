"""kf-bench through run_bench: random schedules, edge cases, crashes and the deliberate flaws."""

import json
import os
import signal
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import GOOD_RAW
from kernelforge.codegen.compile import default_flags
from kernelforge.evaluator.bench import BenchCrash, BenchResult, run_bench
from kernelforge.paths import repo_root
from kernelforge.problems import GemmProblem, problem_id, to_json
from kernelforge.schedule.space import sample_raw

NO_TIMING: dict = {}


def bench(exe, lib, problem, tmp_path, mode="validate", timing=None, seed=3, workers=8):
    return run_bench(
        exe,
        lib,
        problem,
        seed=seed,
        mode=mode,
        timing=timing or NO_TIMING,
        workers=workers,
        reference_cache=tmp_path / "reference",
        tolerances=tmp_path / "no-tolerances.json",
    )


def test_random_gemm_schedules_validate(bench_exe, build_kernel, tmp_path):
    seed = int(os.environ.get("KF_SEED", "0"))
    print(f"test_random_gemm_schedules_validate: seed={seed}")
    rng = np.random.default_rng(seed)
    problem = GemmProblem(129, 67, 300, "bias_gelu")
    for index in range(int(os.environ.get("KF_SAMPLES", "20"))):
        raw = sample_raw("gemm", rng)
        lib = build_kernel(raw, problem)
        result = bench(bench_exe, lib, problem, tmp_path)
        assert isinstance(result, BenchResult), f"seed={seed} #{index} {raw}: {result}"
        assert result.status == "ok", f"seed={seed} #{index} {raw}: {result.verdict}"


def test_threads_exceed_work(bench_exe, build_kernel, tmp_path):
    problem = GemmProblem(7, 13, 5, "none")
    raw = {**GOOD_RAW, "threads": 8, "partition": "rows"}
    result = bench(bench_exe, build_kernel(raw, problem), problem, tmp_path)
    assert isinstance(result, BenchResult) and result.status == "ok"
    assert result.threads == 8 and result.workers == 8


@pytest.mark.parametrize("partition", ["rows", "cols", "tiles2d"])
@pytest.mark.parametrize("order", ["jc_pc_ic", "pc_ic_jc", "ic_pc_jc", "ic_jc_pc"])
def test_loop_orders_and_partitions_agree(bench_exe, build_kernel, tmp_path, order, partition):
    problem = GemmProblem(129, 67, 300, "bias")
    raw = {**GOOD_RAW, "outer_order": order, "partition": partition, "threads": 6, "kc": 128}
    result = bench(bench_exe, build_kernel(raw, problem), problem, tmp_path)
    assert isinstance(result, BenchResult) and result.status == "ok", result


def test_validate_time_reports_timing(bench_exe, build_kernel, tmp_path):
    problem = GemmProblem(64, 64, 64, "none")
    result = bench(
        bench_exe,
        build_kernel(GOOD_RAW, problem),
        problem,
        tmp_path,
        mode="validate-time",
        timing={"min_repeats": 5, "min_seconds": 0.01, "max_repeats": 20},
    )
    assert isinstance(result, BenchResult) and result.status == "ok"
    assert result.timing is not None and result.timing["repeats"] >= 5
    assert result.timing["median_ns"] > 0 and result.gflops and result.gflops > 0
    assert result.kernel_info["generator_version"] == "1"
    assert len(result.kernel_info["schedule_hash"]) == 64
    assert result.workspace_bytes > 0


def test_truncation_stops_a_slow_kernel_early(bench_exe, build_kernel, tmp_path):
    problem = GemmProblem(64, 64, 64, "none")
    result = bench(
        bench_exe,
        build_kernel(GOOD_RAW, problem),
        problem,
        tmp_path,
        mode="validate-time",
        timing={"min_repeats": 50, "min_seconds": 5.0, "truncate_above_ns": 1},
    )
    assert isinstance(result, BenchResult) and result.timing is not None
    assert result.timing["truncated"] is True and result.timing["repeats"] == 3


def test_reference_is_cached(bench_exe, build_kernel, tmp_path):
    problem = GemmProblem(33, 17, 20, "none")
    lib = build_kernel(GOOD_RAW, problem)
    bench(bench_exe, lib, problem, tmp_path)
    cached = list((tmp_path / "reference").glob("gemm-33x17x20-none-seed3*"))
    assert len(cached) == 1
    assert isinstance(bench(bench_exe, lib, problem, tmp_path), BenchResult)


def test_flaw_drop_k_tail_is_caught(bench_exe, build_kernel, tmp_path):
    problem = GemmProblem(129, 67, 300, "none")
    raw = {**GOOD_RAW, "kc": 256}
    good = bench(bench_exe, build_kernel(raw, problem), problem, tmp_path)
    assert isinstance(good, BenchResult) and good.status == "ok"
    flawed = bench(
        bench_exe, build_kernel(raw, problem, flaw="gemm_drop_k_tail"), problem, tmp_path
    )
    assert isinstance(flawed, BenchResult) and flawed.status == "incorrect", flawed


def test_flaw_drop_k_tail_leaves_full_blocks_alone(bench_exe, build_kernel, tmp_path):
    # K = 256 is a multiple of kc, so the target has no tail and must pass; the flaw is then
    # caught by a validation shape (K = 5 or 300), never by the target.
    problem = GemmProblem(33, 17, 256, "none")
    raw = {**GOOD_RAW, "kc": 256}
    result = bench(
        bench_exe, build_kernel(raw, problem, flaw="gemm_drop_k_tail"), problem, tmp_path
    )
    assert isinstance(result, BenchResult) and result.status == "incorrect"
    assert result.verdict["shape"] != problem_id(problem), result.verdict


def test_flaw_partition_overlap_is_caught(bench_exe, build_kernel, tmp_path):
    problem = GemmProblem(256, 256, 2048, "none")
    raw = {**GOOD_RAW, "threads": 4, "partition": "rows", "kc": 256}
    result = bench(
        bench_exe,
        build_kernel(raw, problem, flaw="partition_overlap"),
        problem,
        tmp_path,
        workers=4,
    )
    assert isinstance(result, BenchResult) and result.status == "incorrect", result


CRASH_SOURCE = """
#include "kf/abi.h"
extern "C" {
int kf_kernel_v1(const kf_args*, kf_pool*, const kf_pool_api*) {
  %s
}
const kf_kernel_info* kf_kernel_info_v1(void) {
  static const kf_kernel_info info = {KF_ABI_VERSION, KF_OP_GEMM, "crash", "0"};
  return &info;
}
int64_t kf_workspace_bytes_v1(const kf_args*) { return 0; }
}
"""


def compile_stub(tmp_path: Path, body: str) -> Path:
    source = tmp_path / "stub.cc"
    source.write_text(CRASH_SOURCE % body)
    lib = tmp_path / "stub.so"
    flags = default_flags(repo_root())
    subprocess.run(
        [
            flags.cxx,
            "-std=c++20",
            "-fPIC",
            "-shared",
            f"-I{repo_root()}/include",
            str(source),
            "-o",
            str(lib),
        ],
        check=True,
        capture_output=True,
    )
    return lib


def test_bench_crash_is_reported(bench_exe, tmp_path):
    lib = compile_stub(tmp_path, "*static_cast<volatile int*>(nullptr) = 1; return 0;")
    result = bench(bench_exe, lib, GemmProblem(4, 4, 4, "none"), tmp_path)
    assert isinstance(result, BenchCrash)
    assert result.signal_or_code in (-signal.SIGSEGV, -signal.SIGBUS)


def test_failing_kernel_is_reported_as_an_exit_code(bench_exe, tmp_path):
    lib = compile_stub(tmp_path, "return 7;")
    result = bench(bench_exe, lib, GemmProblem(4, 4, 4, "none"), tmp_path)
    assert isinstance(result, BenchCrash) and result.signal_or_code == 3
    assert "status 7" in result.stderr_tail


def test_missing_tolerances_for_attention_name_file_and_key(bench_exe, tmp_path):
    from kernelforge.problems import AttentionProblem

    lib = compile_stub(tmp_path, "return 0;")
    result = bench(bench_exe, lib, AttentionProblem(1, 4, 8, False), tmp_path)
    assert isinstance(result, BenchCrash)
    assert "tolerances" in result.stderr_tail.lower()


def test_bench_binary_override(monkeypatch, tmp_path):
    from kernelforge.evaluator.bench import bench_binary

    monkeypatch.setenv("KF_BENCH_BIN", str(tmp_path / "kf-bench"))
    assert bench_binary() == tmp_path / "kf-bench"


def test_validate_time_refuses_more_tasks_than_workers(bench_exe, build_kernel, tmp_path):
    problem = GemmProblem(64, 64, 64, "none")
    lib = build_kernel({**GOOD_RAW, "threads": 4}, problem)
    result = bench(bench_exe, lib, problem, tmp_path, mode="validate-time", workers=2)
    assert isinstance(result, BenchCrash) and result.signal_or_code == 2
    assert "--workers" in result.stderr_tail
    ok = bench(
        bench_exe,
        lib,
        problem,
        tmp_path,
        mode="validate-time",
        workers=4,
        timing={"min_repeats": 3, "min_seconds": 0.0, "max_repeats": 5},
    )
    assert isinstance(ok, BenchResult) and ok.threads == 4 and ok.workers == 4


def run_exe(exe, *extra):
    return subprocess.run([str(exe), *extra], capture_output=True, text=True)


def test_kf_bench_rejects_bad_usage_with_exit_2(bench_exe, build_kernel, tmp_path):
    problem = GemmProblem(8, 8, 8, "none")
    lib = build_kernel(GOOD_RAW, problem)
    base = [
        "--kernel",
        str(lib),
        "--problem",
        json.dumps(to_json(problem)),
        "--seed",
        "1",
        "--mode",
        "validate",
        "--reference-cache",
        str(tmp_path / "r"),
        "--out",
        str(tmp_path / "out.json"),
    ]
    assert run_exe(bench_exe, *base, "--bogus", "1").returncode == 2
    assert run_exe(bench_exe, *base, "--max-repeats", "0").returncode == 2
    assert run_exe(bench_exe, *base, "--workers", "0").returncode == 2
    assert run_exe(bench_exe, "--kernel").returncode == 2
    assert run_exe(bench_exe, *base).returncode == 0


def test_crash_tail_has_no_absolute_paths(bench_exe, tmp_path):
    result = bench(bench_exe, tmp_path / "missing" / "k.so", GemmProblem(4, 4, 4, "none"), tmp_path)
    assert isinstance(result, BenchCrash) and result.signal_or_code == 1
    assert str(tmp_path) not in result.stderr_tail
    assert str(repo_root()) not in result.stderr_tail
    assert "<cache>" in result.stderr_tail


def test_bench_binary_defaults_to_the_release_build(monkeypatch, tmp_path):
    from kernelforge.evaluator import bench as bench_module

    monkeypatch.delenv("KF_BENCH_BIN", raising=False)
    monkeypatch.setattr(bench_module, "repo_root", lambda: tmp_path)
    with pytest.raises(FileNotFoundError, match="cmake --preset release"):
        bench_module.bench_binary()
    exe = tmp_path / "build" / "release" / "src" / "kf-bench"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    assert bench_module.bench_binary() == exe
