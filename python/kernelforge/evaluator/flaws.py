"""The injected-flaw matrix: proof that the validation notices every deliberate flaw.

Each flaw is a `#if KF_FLAW_<NAME>` branch in the kernels (include/kf/kernels/flaws.h lists them).
A flaw is CAUGHT when kf-bench returns `incorrect` for a kernel that carries it, on at least one of
the schedules and problems of its plan; `partition_overlap` may instead be reported as a data race
by a ThreadSanitizer build, and `topk_unstable_tie` is caught by a unit test (seeded inputs never
tie, so only a constructed input reaches it). The control run compiles the same schedules without
the flaw and every one of them must be `ok`: the no-alarm side of the proof.

The schedules are sampled from fixed seeds, which are printed with every run so that a failure can
be reproduced. Nothing here times anything.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kernelforge.codegen import generate
from kernelforge.codegen.compile import KernelCache, default_flags
from kernelforge.evaluator.bench import BenchCrash, BenchResult, bench_binary, run_bench
from kernelforge.evaluator.lock import MachineLock
from kernelforge.paths import cache_dir, repo_root
from kernelforge.problems import (
    PRIMARY,
    SUPPLEMENTARY,
    GemmProblem,
    Problem,
    problem_id,
    validation_shapes,
)
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import validate_schedule

SAMPLE_SEEDS = (0, 1, 2)
INPUT_SEED = 3
TOPK_FLAW = "topk_unstable_tie"
TOPK_TEST = "TopkTest.TiesGoToLowerIndex"
# A ThreadSanitizer report starts with this line; the exit status differs by platform.
TSAN_RACE = "WARNING: ThreadSanitizer: data race"
# Enough of kf-bench's stderr to hold every report of a run.
TSAN_STDERR_CHARS = 10_000_000
# A problem that gives every row task a long K loop: overlapping row tasks write the same tiles.
TSAN_PROBLEM = GemmProblem(256, 256, 512, "none")

# A fixed GEMM schedule for the flaws that need particular parameters.
BASE_GEMM: dict[str, object] = {
    "kind": "gemm",
    "mr": 8,
    "nr": 12,
    "kc": 256,
    "mc": 128,
    "nc": 1024,
    "outer_order": "jc_pc_ic",
    "inner_order": "jr_ir",
    "pack_a": True,
    "pack_b": True,
    "k_unroll": 4,
    "prefetch": "ab",
    "prefetch_distance": 2,
    "threads": 2,
    "partition": "rows",
    "fuse_epilogue": True,
}


class HarnessError(AssertionError):
    """kf-bench or a build failed: neither a catch of the flaw nor a pass, so nothing is proven."""


@dataclass(frozen=True)
class Case:
    """One schedule; `seed` is the sampling seed, or -1 for a fixed schedule."""

    seed: int
    raw: dict[str, object]


@dataclass(frozen=True)
class Plan:
    """The schedules and problems a flaw is checked on."""

    name: str
    cases: tuple[Case, ...]
    problems: tuple[Problem, ...]


@dataclass(frozen=True)
class Run:
    """What kf-bench said about one schedule on one problem."""

    case: Case
    problem: Problem
    status: str
    max_abs_err: float
    detail: str


def _sampled(kind: str, fixed: dict[str, object] | None = None) -> tuple[Case, ...]:
    return tuple(
        Case(seed, sample_raw(kind, np.random.default_rng(seed), fixed)) for seed in SAMPLE_SEEDS
    )


def plan_for(name: str) -> Plan:
    """The plan of a flaw checked by kf-bench validation (all but topk_unstable_tie)."""
    gemm, mlp = PRIMARY["gemm"], PRIMARY["gemm_mlp"]
    attention, causal = PRIMARY["attention"], SUPPLEMENTARY["attention_causal"]
    if name == "gemm_drop_k_tail":
        return Plan(name, _sampled("gemm"), validation_shapes(gemm))
    if name == "gemm_edge_tile_skip":
        return Plan(name, _sampled("gemm", {"pack_a": False}), validation_shapes(gemm))
    if name == "pack_b_stride_slip":
        return Plan(name, _sampled("gemm", {"pack_b": True}), (gemm,))
    if name == "partition_overlap":
        fixed = {**BASE_GEMM, "threads": 4, "partition": "rows", "kc": 256}
        return Plan(name, (Case(-1, fixed),), (gemm,))
    if name == "gelu_wrong_constant":
        cases = tuple(Case(-1, {**BASE_GEMM, "fuse_epilogue": fuse}) for fuse in (True, False))
        return Plan(name, cases, (mlp,))
    if name == "softmax_no_rescale":
        return Plan(name, _sampled("attention"), (*validation_shapes(attention), attention))
    if name == "causal_off_by_one":
        return Plan(name, _sampled("attention"), validation_shapes(causal))
    if name == "moe_drop_overflow_tokens":
        return Plan(name, _sampled("moe"), validation_shapes(SUPPLEMENTARY["moe_skew"]))
    raise ValueError(f"no validation plan for flaw {name!r}")


PLANS: dict[str, Plan] = {
    name: plan_for(name)
    for name in (
        "gemm_drop_k_tail",
        "gemm_edge_tile_skip",
        "pack_b_stride_slip",
        "partition_overlap",
        "gelu_wrong_constant",
        "softmax_no_rescale",
        "causal_off_by_one",
        "moe_drop_overflow_tokens",
    )
}


def caught_runs(runs: list[Run]) -> list[Run]:
    """The runs where the validation rejected the kernel: an `incorrect` verdict, nothing else."""
    return [r for r in runs if r.status == "incorrect"]


def _describe(case: Case) -> str:
    raw = case.raw
    if case.seed >= 0:
        return f"seed={case.seed}"
    return f"fixed threads={raw.get('threads')} fuse_epilogue={raw.get('fuse_epilogue')}"


def run_plan(
    plan: Plan,
    flaw: str | None,
    *,
    exe: Path,
    cache: KernelCache,
    reference_cache: Path,
    tolerances: Path,
    report: Callable[[str], None] = print,
) -> list[Run]:
    """Compiles every schedule of `plan` (with `flaw`, or without) and validates it on every problem
    of the plan.

    Raises HarnessError when kf-bench itself fails: that is neither a catch nor a pass.
    """
    flags = default_flags(repo_root(), flaw=flaw)
    runs: list[Run] = []
    for case in plan.cases:
        for problem in plan.problems:
            vs = validate_schedule(case.raw, problem)
            lib = cache.build(generate(vs, flaw=flaw), flags)
            outcome = run_bench(
                exe,
                lib,
                problem,
                seed=INPUT_SEED,
                mode="validate",
                timing={},
                workers=int(case.raw.get("threads", 1)),  # type: ignore[call-overload]
                reference_cache=reference_cache,
                tolerances=tolerances,
            )
            if isinstance(outcome, BenchCrash):
                raise HarnessError(
                    f"kf-bench failed on {problem_id(problem)} ({_describe(case)}): "
                    f"exit {outcome.signal_or_code}: {outcome.stderr_tail}"
                )
            assert isinstance(outcome, BenchResult)
            if outcome.status not in ("ok", "incorrect"):
                raise HarnessError(
                    f"kf-bench reported status {outcome.status!r} on {problem_id(problem)} "
                    f"({_describe(case)}): expected ok or incorrect"
                )
            verdict = outcome.verdict
            error = float(verdict.get("max_abs_err", 0.0))
            detail = str(verdict.get("reason", ""))
            run = Run(case, problem, outcome.status, error, detail)
            runs.append(run)
            report(
                f"  {_describe(case)} {problem_id(problem)}: {outcome.status} "
                f"max_abs_err={error:.3e}" + (f" ({detail})" if outcome.status != "ok" else "")
            )
    return runs


def race_in_kernel(stderr: str, lib: Path) -> bool:
    """Whether `stderr` holds a ThreadSanitizer data race with an access in the library `lib`.

    A race report lists the frames of each access, and the first frame of an access (`#0`) is the
    code that touched the memory. It must be in the generated kernel: a race in the harness or in
    the thread pool is a different bug and proves nothing about the kernel.
    """
    if TSAN_RACE not in stderr:
        return False
    return any(
        line.lstrip().startswith("#0 ") and Path(lib).name in line for line in stderr.splitlines()
    )


def tsan_reports_a_race(
    tsan_exe: Path,
    cache: KernelCache,
    reference_cache: Path,
    flaw: str | None = "partition_overlap",
) -> bool:
    """Whether a ThreadSanitizer kf-bench reports a data race in the kernel of the partition_overlap
    plan, built with `flaw` (None for the clean control) on the same problem.

    The kernel is compiled with -fsanitize=thread, so that its own accesses are instrumented. The
    whole of stderr is searched. A clean control that crashes for another reason raises
    HarnessError: its silence would prove nothing.
    """
    case = PLANS["partition_overlap"].cases[0]
    vs = validate_schedule(case.raw, TSAN_PROBLEM)
    lib = cache.build(
        generate(vs, flaw=flaw), default_flags(repo_root(), flaw=flaw, sanitize="thread")
    )
    with tempfile.TemporaryDirectory(prefix="kf-flaw-tsan-") as scratch:
        outcome = run_bench(
            tsan_exe,
            lib,
            TSAN_PROBLEM,
            seed=INPUT_SEED,
            mode="validate",
            timing={},
            workers=int(case.raw["threads"]),  # type: ignore[call-overload]
            reference_cache=reference_cache,
            tolerances=Path(scratch) / "no-tolerances.json",
            stderr_tail_chars=TSAN_STDERR_CHARS,
        )
    raced = isinstance(outcome, BenchCrash) and race_in_kernel(outcome.stderr_tail, lib)
    if flaw is None and isinstance(outcome, BenchCrash) and not raced:
        raise HarnessError(
            f"the clean control crashed without a race in the kernel: exit "
            f"{outcome.signal_or_code}: {outcome.stderr_tail[-2000:]}"
        )
    return raced


def topk_flaw_fails_its_test(root: Path, report: Callable[[str], None] = print) -> bool:
    """Whether `TopkTest.TiesGoToLowerIndex` fails in a build with -DKF_FLAW=topk_unstable_tie."""
    build = root / "build" / f"flaw-{TOPK_FLAW}"
    for command in (
        ["cmake", "-S", str(root), "-B", str(build), "-G", "Ninja", f"-DKF_FLAW={TOPK_FLAW}"]
        + ["-DCMAKE_BUILD_TYPE=Release"],
        ["cmake", "--build", str(build), "--target", "Topk_test"],
    ):
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            raise HarnessError(f"{' '.join(command[:2])} failed:\n{done.stdout}{done.stderr}")
    done = subprocess.run(
        [str(build / "tests" / "Topk_test"), f"--gtest_filter={TOPK_TEST}"],
        capture_output=True,
        text=True,
    )
    failed = done.returncode != 0 and f"[  FAILED  ] {TOPK_TEST}" in done.stdout
    report(f"  {TOPK_TEST} built with {TOPK_FLAW}: {'FAILED' if failed else 'passed'}")
    return failed


def check_flaw(
    name: str,
    *,
    control: bool = False,
    tsan_bench: Path | None = None,
    report: Callable[[str], None] = print,
) -> bool:
    """Runs the check of one flaw and prints the verdict line; returns whether it passed.

    Without `control` the check passes when the flaw is CAUGHT; with it, the same schedules are
    built without the flaw and it passes when every one is `ok` (CLEAN). `tsan_bench` is a
    ThreadSanitizer kf-bench: for partition_overlap a reported data race is a catch too.
    """
    root = repo_root()
    with MachineLock():
        if name == TOPK_FLAW:
            if control:
                raise ValueError(f"{name} has no schedule set: there is no control run")
            caught = topk_flaw_fails_its_test(root, report)
            report(f"{name}: {'CAUGHT' if caught else 'MISSED'}")
            return caught
        plan = PLANS[name]
        for case in plan.cases:
            report(f"{name}: {_describe(case)} schedule {case.raw}")
        reference_cache = cache_dir() / "reference"
        runs = run_plan(
            plan,
            None if control else name,
            exe=bench_binary(),
            cache=KernelCache.default(),
            reference_cache=reference_cache,
            tolerances=root / "results" / "tolerances.json",
            report=report,
        )
        if control:
            clean = all(r.status == "ok" for r in runs)
            report(f"{name}: {'CLEAN' if clean else 'FALSE ALARM'} ({len(runs)} runs)")
            return clean
        caught_by = [c for c in plan.cases if any(r.case is c for r in caught_runs(runs))]
        caught = bool(caught_by)
        worst = max((r.max_abs_err for r in caught_runs(runs)), default=0.0)
        if name == "partition_overlap" and tsan_bench is not None:
            cache = KernelCache.default()
            race = tsan_reports_a_race(tsan_bench, cache, reference_cache)
            clean = tsan_reports_a_race(tsan_bench, cache, reference_cache, None)
            report(f"  tsan: {'data race reported' if race else 'no race reported'}")
            report(f"  tsan control without the flaw: {'RACE' if clean else 'no race'}")
            race = race and not clean
            caught = caught or race
        report(
            f"{name}: {'CAUGHT' if caught else 'MISSED'} "
            f"(incorrect on {len(caught_by)} of {len(plan.cases)} schedules, "
            f"largest max_abs_err {worst:.3e})"
        )
        return caught


def tsan_bench_from(value: str | None) -> Path | None:
    """The `--tsan-bench` option, or $KF_TSAN_BENCH."""
    chosen = value or os.environ.get("KF_TSAN_BENCH")
    return Path(chosen) if chosen else None
