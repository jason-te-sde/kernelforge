"""`kf reproduce`: rebuild and re-check what the repository claims.

- `quick`: compile a fixed set of schedules of every kernel kind and the exported best kernels,
  and validate them against the fp64 reference on small shapes. No timing, no model key.
- `full`: every section 5.4 shape, validated and timed by the evaluator (hours).
- `replay`: re-validate and re-time the committed agent proposals, no model call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from kernelforge import paths
from kernelforge.codegen import generate
from kernelforge.codegen.compile import CompileError, KernelCache, default_flags
from kernelforge.evaluator.bench import BenchCrash, run_bench
from kernelforge.evaluator.evaluator import INPUT_SEED, TOLERANCES_FILE
from kernelforge.evaluator.lock import MachineLock
from kernelforge.problems import PRIMARY, Problem, problem_id, validation_shapes
from kernelforge.report.export import read_exported
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import ScheduleError, validate_schedule
from kernelforge.search.analysis import load_logs
from kernelforge.search.best import SUPPLEMENTARY_PARENT, all_problems
from kernelforge.search.state import problem_for_id

# Kinds validated by `quick`, each on the primary problem that uses it.
QUICK_KINDS = (
    ("gemm", "gemm"),
    ("gemm_mlp", "gemm"),
    ("attention", "attention"),
    ("attention", "attention_unfused"),
    ("moe", "moe"),
)
QUICK_SEED = 20261208
MAX_DRAWS = 500


def quick_schedules(samples: int = 2) -> list[tuple[str, str, dict[str, Any]]]:
    """`samples` valid schedules per kind, drawn from fixed seeds: (kind, problem key, raw)."""
    out: list[tuple[str, str, dict[str, Any]]] = []
    for key, kind in QUICK_KINDS:
        rng = np.random.default_rng(QUICK_SEED)
        drawn: list[dict[str, Any]] = []
        for _ in range(MAX_DRAWS):
            raw = sample_raw(kind, rng)
            try:
                validate_schedule(raw, validation_shapes(PRIMARY[key])[-1])
            except ScheduleError:
                continue
            if raw not in drawn:
                drawn.append(raw)
            if len(drawn) == samples:
                break
        else:
            raise AssertionError(f"no valid {kind} schedule in {MAX_DRAWS} draws")
        out += [(kind, key, raw) for raw in drawn]
    return out


def validate_source(
    source: str,
    problem: Problem,
    *,
    threads: int,
    cache: KernelCache,
    flags: Any,
    bench_exe: Path,
    reference_cache: Path,
) -> tuple[bool, str]:
    """Compiles `source` and validates it on `problem`, holding the machine lock (one compile or
    kf-bench run at a time). Returns (ok, detail)."""
    with MachineLock():
        return _validate_locked(source, problem, threads, cache, flags, bench_exe, reference_cache)


def _validate_locked(
    source: str,
    problem: Problem,
    threads: int,
    cache: KernelCache,
    flags: Any,
    bench_exe: Path,
    reference_cache: Path,
) -> tuple[bool, str]:
    try:
        lib = cache.build(source, flags)
    except CompileError as error:
        return False, f"compile error: {str(error)[:400]}"
    outcome = run_bench(
        bench_exe,
        lib,
        problem,
        seed=INPUT_SEED,
        mode="validate",
        timing={},
        workers=threads,
        reference_cache=reference_cache,
        tolerances=paths.repo_root() / TOLERANCES_FILE,
    )
    if isinstance(outcome, BenchCrash):
        return False, f"crash ({outcome.signal_or_code}): {outcome.stderr_tail[-300:]}"
    if outcome.status != "ok":
        return False, f"validation said {outcome.status}: {outcome.verdict.get('reason', '')}"
    return True, "ok"


def quick(
    root: Path, cache: KernelCache, bench_exe: Path, samples: int = 2
) -> tuple[int, list[str]]:
    """Validates sampled schedules and the exported kernels on small shapes. Returns the exit
    status (0 when every kernel validates) and the lines to print; this module prints nothing."""
    lines: list[str] = []
    flags = default_flags(root)
    reference_cache = paths.cache_dir() / "reference"
    failures = 0

    def check(label: str, source: str, problem: Problem, threads: int) -> None:
        nonlocal failures
        ok, detail = validate_source(
            source,
            problem,
            threads=threads,
            cache=cache,
            flags=flags,
            bench_exe=bench_exe,
            reference_cache=reference_cache,
        )
        failures += 0 if ok else 1
        lines.append(f"{label}: {'ok' if ok else 'FAILED'}" + ("" if ok else f" ({detail})"))

    for kind, key, raw in quick_schedules(samples):
        problem = validation_shapes(PRIMARY[key])[-1]
        vs = validate_schedule(raw, problem)
        label = kind if kind == "attention_unfused" else key
        check(label, generate(vs), problem, vs.schedule.threads)
    exported = sorted((root / "generated").glob("*.cc"))
    for path in exported:
        kernel = read_exported(path)
        small = validation_shapes(kernel.problem)[-1]
        check(f"generated/{path.name}", kernel.source, small, int(kernel.raw["threads"]))
    if not exported:
        failures += 1
        lines.append("generated/: FAILED (no exported kernel to validate)")
    lines.append(
        "reproduce --quick: " + ("ok" if failures == 0 else f"{failures} kernel(s) FAILED")
    )
    return (0 if failures == 0 else 1), lines


def full(root: Path, evaluator: Any) -> tuple[int, list[str]]:
    """Validates and times a kernel on every section 5.4 shape: the exported best kernel where
    there is one, else the fixed quick schedule of its kind. Returns the exit status and the lines
    to print."""
    lines: list[str] = []
    schedules = {key: raw for kind, key, raw in quick_schedules(1) if kind != "attention_unfused"}
    failures = 0
    for key, problem in all_problems().items():
        exported = root / "generated" / f"{problem_id(problem)}.cc"
        if exported.is_file():
            raw = read_exported(exported).raw
            origin = "best known"
        else:
            raw = schedules[SUPPLEMENTARY_PARENT.get(key, key)]
            origin = "quick schedule"
        vs = validate_schedule(raw, problem)
        result = evaluator.evaluate(vs, truncate=False, force_remeasure=True)
        failures += result.status != "ok"
        shown = "-" if result.median_ns is None else f"{result.median_ns / 1e6:.2f} ms"
        lines.append(f"{key} ({origin}): {result.status}, {shown}, quiet={result.quiet}")
    lines.append("reproduce --full: " + ("ok" if failures == 0 else f"{failures} kernel(s) FAILED"))
    return (0 if failures == 0 else 1), lines


def replay(root: Path, evaluator: Any) -> tuple[dict[str, int], list[str]]:
    """Re-validates and re-times every committed agent proposal that was measured. No model call.
    Returns the number of proposals and how many validated, and the lines to print."""
    proposals = ok = 0
    for directory in sorted((Path(root) / "results" / "search").glob("*")):
        if not directory.is_dir():
            continue
        for log in load_logs(root, directory.name):
            if log.header["method"] != "agent":
                continue
            problem = problem_for_id(log.header["problem_id"])
            for trial in log.trials:
                if trial.status != "ok" or trial.raw is None:
                    continue
                result = evaluator.evaluate(
                    validate_schedule(trial.raw, problem), truncate=False, force_remeasure=True
                )
                proposals += 1
                ok += result.status == "ok"
    line = f"re-measured recorded proposals: {proposals} ({ok} validated)"
    return {"proposals": proposals, "ok": ok}, [line]
