"""Runs kf-bench on a compiled kernel and reads its result."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class BenchCrash:
    """kf-bench did not produce a result.

    `signal_or_code` is the process's return code: negative when a signal killed it (minus the
    signal number), else its exit status (1 harness error, 2 bad usage, 3 the kernel failed).
    """

    signal_or_code: int
    stderr_tail: str


def bench_binary() -> Path:
    """$KF_BENCH_BIN, else the most recently built build/*/src/kf-bench."""
    override = os.environ.get("KF_BENCH_BIN")
    if override:
        return Path(override)
    candidates = sorted(
        (repo_root() / "build").glob("*/src/kf-bench"), key=lambda p: p.stat().st_mtime
    )
    if not candidates:
        raise FileNotFoundError(
            "kf-bench is not built: run `cmake --preset dev && cmake --build --preset dev`"
        )
    return candidates[-1]


_TIMING_FLAGS = {
    "min_repeats": "--min-repeats",
    "min_seconds": "--min-seconds",
    "max_repeats": "--max-repeats",
    "truncate_above_ns": "--truncate-above-ns",
    "workers": "--workers",
}


def run_bench(
    exe: Path,
    lib: Path,
    problem: Problem,
    *,
    seed: int,
    mode: str,
    timing: dict,
    reference_cache: Path,
    tolerances: Path,
    counters: bool = False,
) -> BenchResult | BenchCrash:
    """Validates `lib` on `problem` and, in mode "validate-time", times it.

    `timing` may hold min_repeats, min_seconds, max_repeats, truncate_above_ns and workers.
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
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            return BenchCrash(done.returncode, done.stderr[-STDERR_TAIL_CHARS:])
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
    )
