"""Hardware characterisation (`kf hw`) and the quiet-gate calibration (`kf load calibrate`)."""

from __future__ import annotations

import json
import statistics
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from time import monotonic, sleep
from typing import Any

from kernelforge import paths
from kernelforge.evaluator import load, machine

THREADS = (1, 4, 8)
# Working sets: 64 KiB sits in L1D, 4 MiB in the P cluster's L2, 256 MiB in DRAM. Each is the
# total size of one array, split over the threads.
WORKING_SETS = {"l1": 64 * 1024, "l2": 4 * 1024 * 1024, "dram": 256 * 1024 * 1024}
IDLE_MARGIN_CORES = 0.25
QUIET_FLOOR_CORES = 1.0

Runner = Callable[[Sequence[str]], dict[str, Any]]


def default_tool_dir() -> Path:
    return paths.repo_root() / "build" / "release" / "src"


def default_cpu_source() -> load.CpuSource:
    return load.PsutilCpuSource()


def run_tool(command: Sequence[str]) -> dict[str, Any]:
    """Runs a kf tool and parses the one JSON object it prints."""
    done = subprocess.run(list(command), capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{Path(command[0]).name} failed ({done.returncode}): {done.stderr}")
    return json.loads(done.stdout)


def _median(command: list[str], key: str, runs: int, runner: Runner) -> float:
    return statistics.median(float(runner(command)[key]) for _ in range(runs))


def characterise(
    tool_dir: Path,
    seconds: float,
    runs: int,
    runner: Runner | None = None,
    threads: Sequence[int] = THREADS,
) -> dict[str, Any]:
    """Measures the compute peak, and read and triad bandwidth at each working set.

    Every cell is the median of `runs` runs of `seconds` each. Triad is recorded for the docs only;
    the roofline ceilings come from `read`.
    """
    run = runner if runner is not None else run_tool
    peak = {
        str(n): _median(
            [str(tool_dir / "kf-peak"), "--threads", str(n), "--seconds", str(seconds)],
            "gflops",
            runs,
            run,
        )
        for n in threads
    }

    def stream(kernel: str) -> dict[str, dict[str, float]]:
        return {
            level: {
                str(n): _median(
                    [
                        str(tool_dir / "kf-stream"),
                        "--kernel",
                        kernel,
                        "--bytes-per-array",
                        str(size),
                        "--threads",
                        str(n),
                        "--seconds",
                        str(seconds),
                    ],
                    "gbps",
                    runs,
                    run,
                )
                for n in threads
            }
            for level, size in WORKING_SETS.items()
        }

    return {
        "seconds_per_run": seconds,
        "runs_per_cell": runs,
        "working_set_bytes": dict(WORKING_SETS),
        "peak_gflops": peak,
        "bw_gbps": stream("read"),
        "triad_gbps": stream("triad"),
    }


def load_thresholds(quiet_path: Path) -> load.QuietThresholds:
    """The calibrated thresholds when `quiet_path` exists, else the defaults."""
    if not quiet_path.is_file():
        return load.QuietThresholds()
    data = json.loads(quiet_path.read_text(encoding="utf-8"))
    return load.QuietThresholds(
        quiet_max_other_cores=float(data["quiet_max_other_cores"]),
        blocked_above_other_cores=float(data["blocked_above_other_cores"]),
    )


def hw_command(
    out: Path,
    seconds: float = 3.0,
    runs: int = 3,
    tool_dir: Path | None = None,
    quiet_path: Path | None = None,
) -> dict[str, Any]:
    """Characterises the machine and writes the result, with the machine record and load."""
    tool_dir = tool_dir if tool_dir is not None else default_tool_dir()
    quiet_path = quiet_path if quiet_path is not None else out.parent / "quiet.json"
    sampler = load.LoadSampler()
    sampler.start()
    try:
        started = monotonic()
        result = characterise(tool_dir, seconds, runs)
        window = max(1.0, monotonic() - started)
        snapshot = sampler.snapshot(window_s=window)
    finally:
        sampler.stop()
    result["machine"] = machine.machine_record()
    result["load"] = asdict(snapshot)
    result["load_class"] = load.classify(snapshot, load_thresholds(quiet_path))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def calibrate(
    source: load.CpuSource,
    seconds: float,
    period_s: float = 1.0,
    sleep: Callable[[float], None] = sleep,
) -> dict[str, Any]:
    """Records `other_cpu_cores` on an idle machine and derives the quiet threshold.

    quiet_max = max(1.0, p95 + 0.25), where p95 is the 95th percentile (nearest rank) of the
    per-second samples.
    """
    count = max(1, round(seconds / period_s))
    samples: list[float] = []
    for _ in range(count):
        sleep(period_s)
        total, own, _swap = source.sample()
        samples.append(max(0.0, total - own) / 100.0)
    ordered = sorted(samples)
    rank = max(1, -(-95 * len(ordered) // 100))  # ceil(0.95 * n)
    p95 = ordered[rank - 1]
    return {
        "quiet_max_other_cores": max(QUIET_FLOOR_CORES, p95 + IDLE_MARGIN_CORES),
        "blocked_above_other_cores": load.QuietThresholds().blocked_above_other_cores,
        "remeasure_all_noisy": False,
        "idle_p95": p95,
    }


def calibrate_command(out: Path, seconds: float = 60.0) -> dict[str, Any]:
    result = calibrate(default_cpu_source(), seconds)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
