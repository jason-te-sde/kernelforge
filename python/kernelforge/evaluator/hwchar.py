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
BAND_WIDTH_CORES = 1.0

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


EXP_KEY = "exp"


def merge_exp_throughput(path: Path, measured: dict[str, Any]) -> None:
    """Puts the output of `kf-microkernel --exp` under the key "exp" of the GEMM table at `path`.

    The merge is textual: the file is a single JSON object, and the new entry is written just
    before its closing brace, so the GEMM table keeps its bytes. An earlier "exp" entry, which is
    always the last, is replaced.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"{path.name} does not exist: write the GEMM table first "
            f"(`kf-microkernel > {path.name}`)"
        )
    rows = measured.get("ns_per_element", {})
    for name in ("exp_libm", "exp_neon_poly"):
        if not isinstance(rows.get(name), int | float):
            raise ValueError(f"the exp output has no number for {name!r}: {measured}")
    text = path.read_text(encoding="utf-8")
    if json.loads(text).get(EXP_KEY) is not None:
        text = text[: text.rindex(f',"{EXP_KEY}":')] + "}"
    body = text.rstrip()
    if not body.endswith("}"):
        raise ValueError(f"{path.name} is not a JSON object")
    entry = json.dumps(measured, separators=(",", ":"))
    path.write_text(f'{body[:-1]},"{EXP_KEY}":{entry}}}\n', encoding="utf-8")


def exp_throughput_command(
    out: Path,
    seconds: float = 0.2,
    repeats: int = 5,
    tool_dir: Path | None = None,
    runner: Runner | None = None,
) -> dict[str, Any]:
    """Measures exp_libm and exp_neon_poly (ns per element, one thread, L1) and merges them into
    the micro-kernel file at `out`. It is a measurement: run it in a quiet window."""
    tool_dir = tool_dir if tool_dir is not None else default_tool_dir()
    run = runner if runner is not None else run_tool
    command = [
        str(tool_dir / "kf-microkernel"),
        "--exp",
        "--seconds",
        str(seconds),
        "--repeats",
        str(repeats),
    ]
    measured = run(command)
    merge_exp_throughput(out, measured)
    return measured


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


def _p95(values: Sequence[float]) -> float:
    """The 95th percentile by nearest rank."""
    ordered = sorted(values)
    rank = max(1, -(-95 * len(ordered) // 100))  # ceil(0.95 * n)
    return ordered[rank - 1]


def _rolling_means(values: Sequence[float], width: int) -> list[float]:
    """Means of every `width` consecutive values; one mean over all of them when fewer exist."""
    width = max(1, min(width, len(values)))
    return [sum(values[i : i + width]) / width for i in range(len(values) - width + 1)]


def calibrate(
    source: load.CpuSource,
    seconds: float,
    period_s: float = 1.0,
    sleep: Callable[[float], None] = sleep,
    window_s: float = 10.0,
) -> dict[str, Any]:
    """Records `other_cpu_cores` on an idle machine and derives the gate thresholds.

    The gate classifies the mean over the last `window_s` seconds, so the calibration uses the
    same statistic: `idle_p95_10s` is the 95th percentile of the rolling `window_s` means.
    `idle_p95_1s`, the percentile of the single-second samples, is recorded for reference only.

    quiet_max = max(1.0, idle_p95_10s + 0.25); blocked_above = max(2.0, quiet_max + 1.0).
    """
    count = max(1, round(seconds / period_s))
    samples: list[float] = []
    for _ in range(count):
        sleep(period_s)
        total, own, _swap = source.sample()
        samples.append(max(0.0, total - own) / 100.0)
    p95_1s = _p95(samples)
    p95_window = _p95(_rolling_means(samples, max(1, round(window_s / period_s))))
    quiet_max = max(QUIET_FLOOR_CORES, p95_window + IDLE_MARGIN_CORES)
    return {
        "quiet_max_other_cores": quiet_max,
        "blocked_above_other_cores": max(
            load.QuietThresholds().blocked_above_other_cores, quiet_max + BAND_WIDTH_CORES
        ),
        "remeasure_all_noisy": False,
        "idle_p95_1s": p95_1s,
        "idle_p95_10s": p95_window,
    }


class WholeMachineReference:
    """Whole-machine busy cores over the interval since the previous call, from psutil.

    It is computed as the average busy fraction times the CPU count, which is independent of the
    per-CPU sum that the sampler uses.
    """

    def __init__(self) -> None:
        import psutil

        self._psutil = psutil
        psutil.cpu_percent(None)

    def busy_cores(self) -> float:
        return float(self._psutil.cpu_percent(None)) * (self._psutil.cpu_count() or 1) / 100.0


def diagnose(
    source: load.CpuSource,
    reference: Callable[[], float],
    seconds: int,
    period_s: float = 1.0,
    sleep: Callable[[float], None] = sleep,
) -> list[dict[str, float]]:
    """One row per sample: the reference whole-machine busy cores beside the sampler's figures.

    `excess` is other cores minus the reference; it must stay near zero, since the other load
    cannot exceed what the whole machine is doing.
    """
    rows: list[dict[str, float]] = []
    for _ in range(max(1, seconds)):
        sleep(period_s)
        ref = reference()
        total, own, _swap = source.sample()
        other = max(0.0, total - own) / 100.0
        rows.append(
            {
                "reference_cores": ref,
                "total_cores": total / 100.0,
                "own_cores": own / 100.0,
                "other_cores": other,
                "excess": other - ref,
            }
        )
    return rows


def calibrate_command(out: Path, seconds: float = 60.0) -> dict[str, Any]:
    result = calibrate(default_cpu_source(), seconds)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
