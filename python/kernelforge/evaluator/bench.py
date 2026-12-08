"""Runs kf-bench on a compiled kernel and reads its result."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from kernelforge.codegen.compile import scrub_paths
from kernelforge.paths import repo_root
from kernelforge.problems import Problem, to_json

STDERR_TAIL_CHARS = 2000


@dataclass(frozen=True)
class BenchResult:
    """What kf-bench reported. `status` is "ok" or "incorrect"."""

    status: str
    verdict: dict
    timing: dict | None
    gflops: float | None
    workspace_bytes: int
    counters: dict | None
    kernel_info: dict
    threads: int
    workers: int


@dataclass(frozen=True)
class BenchCrash:
    """kf-bench did not produce a result.

    `signal_or_code` is the process's return code: negative when a signal killed it (minus the
    signal number), else its exit status (1 harness error, 2 bad usage, 3 the kernel failed).
    """

    signal_or_code: int
    stderr_tail: str


def bench_binary() -> Path:
    """$KF_BENCH_BIN, else build/release/src/kf-bench."""
    override = os.environ.get("KF_BENCH_BIN")
    if override:
        return Path(override)
    path = repo_root() / "build" / "release" / "src" / "kf-bench"
    if not path.is_file():
        raise FileNotFoundError(
            "kf-bench is not built at build/release/src/kf-bench: run "
            "`cmake --preset release && cmake --build --preset release`, "
            "or set KF_BENCH_BIN"
        )
    return path


_TIMING_FLAGS = {
    "min_repeats": "--min-repeats",
    "min_seconds": "--min-seconds",
    "max_repeats": "--max-repeats",
    "truncate_above_ns": "--truncate-above-ns",
}


def run_bench(
    exe: Path,
    lib: Path,
    problem: Problem,
    *,
    seed: int,
    mode: str,
    timing: dict,
    workers: int,
    reference_cache: Path,
    tolerances: Path,
    counters: bool = False,
    dump_outputs: Path | None = None,
    stderr_tail_chars: int = STDERR_TAIL_CHARS,
) -> BenchResult | BenchCrash:
    """Validates `lib` on `problem` and, in mode "validate-time", times it.

    `timing` may hold min_repeats, min_seconds, max_repeats and truncate_above_ns. `workers` is the
    pool size and must be at least the kernel's thread count (the evaluator passes the schedule's
    `threads`); in mode "validate-time" kf-bench refuses a kernel that needs more. With
    `dump_outputs` (an existing directory) the validated kernel's output on the target shape is
    written there as .npy files. A crash keeps the last `stderr_tail_chars` of stderr.
    """
    unknown = set(timing) - set(_TIMING_FLAGS)
    if unknown:
        raise ValueError(f"unknown timing option(s): {sorted(unknown)}")
    with tempfile.TemporaryDirectory(prefix="kf-bench-") as scratch:
        out = Path(scratch) / "result.json"
        command = [
            str(exe),
            "--kernel",
            str(lib),
            "--problem",
            json.dumps(to_json(problem)),
            "--workers",
            str(workers),
            "--seed",
            str(seed),
            "--mode",
            mode,
            "--reference-cache",
            str(reference_cache),
            "--tolerances",
            str(tolerances),
            "--out",
            str(out),
        ]
        for name, value in timing.items():
            command += [_TIMING_FLAGS[name], str(value)]
        if counters:
            command.append("--counters")
        if dump_outputs is not None:
            command += ["--dump-outputs", str(dump_outputs)]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            tail = scrub_paths(
                done.stderr[-stderr_tail_chars:],
                repo=repo_root(),
                cache=Path(lib).parent,
                reference_cache=reference_cache,
                tmp=scratch,
            )
            return BenchCrash(done.returncode, tail)
        data = json.loads(out.read_text(encoding="utf-8"))
    return BenchResult(
        status=data["status"],
        verdict=data["verdict"],
        timing=data["timing"],
        gflops=data["gflops"],
        workspace_bytes=data["workspace_bytes"],
        counters=data["counters"],
        kernel_info=data["kernel_info"],
        threads=data["threads"],
        workers=data["workers"],
    )
