"""The attention and MoE tolerances (spec 8.2, ADR 0003).

tau_att is four times the largest max-abs-error that a correct kernel shows against the fp64
reference, over every (br, bc) in {16, 64} x {16, 128} with libm exp, 8 x 8 register tiles and one
thread, on the validation shapes and the primary shape, with and without the causal mask.

tau_moe is four times the largest max-abs-error of y, and moe_w_tau four times the largest error of
a top-k weight, over the MoE calibration set: register tiles
8 x 8 and 4 x 16, both partitions, every fusion flag on or every one off, on one and four threads,
on the validation shapes and the primary shape, with and without the skew.

The cases only validate: nothing here times anything. Every case must also stay under the gross
check (1e-3); one that does not is a bug in a kernel, not a tolerance, and stops the derivation.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from kernelforge.codegen import generate
from kernelforge.codegen.compile import KernelCache, default_flags
from kernelforge.evaluator.bench import BenchCrash, BenchResult, bench_binary, run_bench
from kernelforge.evaluator.lock import MachineLock
from kernelforge.paths import cache_dir, repo_root
from kernelforge.problems import (
    PRIMARY,
    AttentionProblem,
    MoeProblem,
    Problem,
    problem_id,
    validation_shapes,
)
from kernelforge.schedule.validate import validate_schedule

BLOCKS = ((16, 16), (16, 128), (64, 16), (64, 128))
SEEDS = (1, 2, 3)
GROSS_CHECK = 1e-3
TAU_FACTOR = 4.0
EXP_IMPLS = ("libm", "neon_poly")
# The flaws that tau has to catch, each on the problem where it shows.
FLAWS = {"softmax_no_rescale": False, "causal_off_by_one": True}
FLAW_SHAPE = (3, 130)

Validate = Callable[[dict[str, Any], Any, int], float]
# The flaws tau_moe has to catch, each on a problem where it shows: dropped tokens need a skew.
MOE_FLAWS = ("moe_drop_overflow_tokens", "gelu_wrong_constant", "pack_b_stride_slip")
MOE_FLAW_SHAPE = (129, 67, 300)
MOE_PARTITIONS = ("by_expert", "by_tiles")
MOE_TILES = ((8, 8), (4, 16))
MOE_THREADS = (1, 4)


class GrossCheckFailed(AssertionError):
    """A calibration case is further from the reference than the gross check allows."""


def calibration_problems() -> tuple[AttentionProblem, ...]:
    """The validation shapes and the primary shape, each without and with the causal mask."""
    primary = PRIMARY["attention"]
    assert isinstance(primary, AttentionProblem)
    shapes = [*validation_shapes(primary), primary]
    return tuple(
        replace(shape, causal=causal)  # type: ignore[type-var]
        for shape in shapes
        for causal in (False, True)
    )


def calibration_schedule(br: int, bc: int, exp_impl: str) -> dict[str, Any]:
    return {
        "kind": "attention",
        "br": br,
        "bc": bc,
        "mr": 8,
        "nr": 8,
        "exp_impl": exp_impl,
        "k_unroll": 2,
        "kv_prefetch": False,
        "threads": 1,
        "partition": "heads",
    }


def run_cases(
    blocks: Sequence[tuple[int, int]],
    exp_impls: Sequence[str],
    problems: Sequence[AttentionProblem],
    seeds: Sequence[int],
    validate: Validate,
) -> list[dict[str, Any]]:
    """One row per (block sizes, exp, problem, seed) with the max-abs-error `validate` reports."""
    rows = []
    for br, bc in blocks:
        for exp_impl in exp_impls:
            raw = calibration_schedule(br, bc, exp_impl)
            for problem in problems:
                for seed in seeds:
                    rows.append(
                        {
                            "br": br,
                            "bc": bc,
                            "exp_impl": exp_impl,
                            "problem": problem_id(problem),
                            "seed": seed,
                            "max_abs_err": validate(raw, problem, seed),
                        }
                    )
    return rows


def _check_gross(rows: Sequence[dict[str, Any]], describe: Callable[[dict[str, Any]], str]) -> None:
    """Every row must be under the gross check; one that is not is a wrong kernel."""
    for row in rows:
        if not row["max_abs_err"] <= GROSS_CHECK:
            raise GrossCheckFailed(
                f"{row['problem']} seed {row['seed']} with {describe(row)} has max abs error "
                f"{row['max_abs_err']:.3g}, above the gross check {GROSS_CHECK}"
            )


def derive_tau(rows: Sequence[dict[str, Any]]) -> float:
    """Four times the largest libm error. Every row, neon_poly included, must pass the gross
    check first."""
    _check_gross(rows, lambda r: f"br={r['br']} bc={r['bc']} exp={r['exp_impl']}")
    libm = [row["max_abs_err"] for row in rows if row["exp_impl"] == "libm"]
    worst = max(libm, default=0.0)
    if worst == 0.0:
        raise ValueError("every libm case has zero error: nothing to calibrate a tolerance on")
    return TAU_FACTOR * worst


def moe_calibration_schedules() -> tuple[dict[str, Any], ...]:
    """The sixteen schedules: register tiles 8 x 8 and 4 x 16, both partitions, every fusion
    flag on or every one off, one and four threads. kc = 64 and mc = 32 give the primary
    problem's K of 1024 and 2048 several pc blocks each."""
    return tuple(
        {
            "kind": "moe",
            "mr": mr,
            "nr": nr,
            "kc": 64,
            "mc": 32,
            "nc": 256,
            "k_unroll": 2,
            "threads": threads,
            "partition": partition,
            "fuse_gating": fused,
            "fuse_gelu": fused,
            "fuse_combine": fused,
        }
        for mr, nr in MOE_TILES
        for partition in MOE_PARTITIONS
        for fused in (True, False)
        for threads in MOE_THREADS
    )


def moe_calibration_problems() -> tuple[MoeProblem, ...]:
    """The validation shapes and the primary shape, each without and with the skew."""
    primary = PRIMARY["moe"]
    assert isinstance(primary, MoeProblem)
    shapes = [*validation_shapes(primary), primary]
    return tuple(
        replace(shape, skew=skew)  # type: ignore[type-var]
        for shape in shapes
        for skew in ("none", "half_to_one")
    )


def run_moe_cases(
    schedules: Sequence[dict[str, Any]],
    problems: Sequence[MoeProblem],
    seeds: Sequence[int],
    validate: Validate,
) -> list[dict[str, Any]]:
    """One row per (schedule, problem, seed) with the errors `validate` reports: the largest
    |y - ref_y| and the largest |topk_w - ref_w|."""
    rows = []
    for raw in schedules:
        for problem in problems:
            for seed in seeds:
                y_err, w_err = validate(raw, problem, seed)
                rows.append(
                    {
                        "mr": raw["mr"],
                        "nr": raw["nr"],
                        "partition": raw["partition"],
                        "threads": raw["threads"],
                        "fusion": raw["fuse_gating"],
                        "problem": problem_id(problem),
                        "seed": seed,
                        "max_abs_err": y_err,
                        "max_w_err": w_err,
                    }
                )
    return rows


def derive_moe_tau(rows: Sequence[dict[str, Any]]) -> float:
    """Four times the largest error over the calibration set, every row first under the gross
    check."""
    _check_gross(rows, _moe_describe)
    worst = max((row["max_abs_err"] for row in rows), default=0.0)
    if worst == 0.0:
        raise ValueError("every case has zero error: nothing to calibrate a tolerance on")
    return TAU_FACTOR * worst


def _moe_describe(r: dict[str, Any]) -> str:
    return (
        f"{r['mr']}x{r['nr']} tiles, {r['partition']}, {r['threads']} thread(s), "
        f"fusion={'on' if r['fusion'] else 'off'}"
    )


def derive_moe_w_tau(rows: Sequence[dict[str, Any]]) -> float:
    """Four times the largest top-k weight error, every one first under the gross check."""
    _check_gross([{**r, "max_abs_err": r["max_w_err"]} for r in rows], _moe_describe)
    worst = max((row["max_w_err"] for row in rows), default=0.0)
    if worst == 0.0:
        raise ValueError("every case has zero weight error: nothing to calibrate a tolerance on")
    return TAU_FACTOR * worst


def _describe(raw: dict[str, Any]) -> str:
    """The schedule fields a calibration failure message names."""
    if raw["kind"] == "moe":
        return (
            f"{raw['mr']}x{raw['nr']} tiles, {raw['partition']}, {raw['threads']} thread(s), "
            f"fusion={'on' if raw['fuse_gating'] else 'off'}"
        )
    return f"br={raw['br']} bc={raw['bc']} {raw['exp_impl']} exp"


def _validate_with_bench(
    exe: Path,
    cache: KernelCache,
    tolerances: Path,
    reference_cache: Path,
    flaw: str | None = None,
    strict: bool = True,
    weights: bool = False,
) -> Validate:
    """A validator of one case. `strict` makes any outcome but `ok` a gross-check failure: a
    kernel that outputs NaN or inf stops kf-bench at the first bad element, so the error it
    reports (0 when that is element 0) says nothing. The flaw measurement is not strict. With
    `weights` the validator returns (max |y - ref|, max |topk_w - ref|) instead of the first."""
    flags = default_flags(repo_root(), flaw=flaw)

    def validate(raw: dict[str, Any], problem: Problem, seed: int) -> Any:
        vs = validate_schedule(raw, problem)
        lib = cache.build(generate(vs, flaw=flaw), flags)
        outcome = run_bench(
            exe,
            lib,
            problem,
            seed=seed,
            mode="validate",
            timing={},
            workers=int(raw.get("threads", 1)),
            reference_cache=reference_cache,
            tolerances=tolerances,
        )
        if isinstance(outcome, BenchCrash):
            raise RuntimeError(f"kf-bench failed on {problem_id(problem)}: {outcome.stderr_tail}")
        assert isinstance(outcome, BenchResult)
        if strict and outcome.status != "ok":
            raise GrossCheckFailed(
                f"{problem_id(problem)} seed {seed} with {_describe(raw)}: status "
                f"{outcome.status}, {outcome.verdict.get('reason')}"
            )
        # An `incorrect` verdict still carries the error of the shape that failed.
        error = float(outcome.verdict["max_abs_err"])
        if weights:
            return error, float(outcome.verdict["max_w_err"])
        return error

    return validate


def calibrate_attention(out: Path | None = None) -> dict[str, Any]:
    """Compiles and validates the calibration set under the machine lock, derives tau and measures
    how far the two attention flaws are above it. Writes the report to `out` when given."""
    with tempfile.TemporaryDirectory(prefix="kf-calibrate-") as scratch:
        # The gross check stands in for tau while tau is being derived.
        tolerances = Path(scratch) / "tolerances.json"
        tolerances.write_text(json.dumps({"attention_tau": GROSS_CHECK}), encoding="utf-8")
        reference_cache = cache_dir() / "reference"
        cache = KernelCache.default()
        exe = bench_binary()
        with MachineLock():
            rows = run_cases(
                BLOCKS,
                EXP_IMPLS,
                calibration_problems(),
                SEEDS,
                _validate_with_bench(exe, cache, tolerances, reference_cache),
            )
            tau = derive_tau(rows)
            flaw_errors = {}
            for flaw, causal in FLAWS.items():
                problem = AttentionProblem(*FLAW_SHAPE, PRIMARY["attention"].head_dim, causal)  # type: ignore[union-attr]
                validate = _validate_with_bench(
                    exe, cache, tolerances, reference_cache, flaw, strict=False
                )
                flaw_errors[flaw] = validate(
                    calibration_schedule(16, 16, "libm"), problem, SEEDS[0]
                )
    libm = [r["max_abs_err"] for r in rows if r["exp_impl"] == "libm"]
    poly = [r["max_abs_err"] for r in rows if r["exp_impl"] == "neon_poly"]
    report = {
        "gross_check": GROSS_CHECK,
        "seeds": list(SEEDS),
        "max_libm_abs_err": max(libm),
        "max_neon_poly_abs_err": max(poly),
        "tau": tau,
        "flaw_abs_err": flaw_errors,
        "rows": rows,
    }
    if out is not None:
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def calibrate_moe(out: Path | None = None) -> dict[str, Any]:
    """Compiles and validates the MoE calibration set under the machine lock, derives tau and
    measures how far the MoE flaws are above it. Writes the report to `out` when given."""
    with tempfile.TemporaryDirectory(prefix="kf-calibrate-") as scratch:
        # The gross check stands in for tau while tau is being derived.
        tolerances = Path(scratch) / "tolerances.json"
        tolerances.write_text(
            json.dumps({"moe_tau": GROSS_CHECK, "moe_w_tau": GROSS_CHECK}), encoding="utf-8"
        )
        reference_cache = cache_dir() / "reference"
        cache = KernelCache.default()
        exe = bench_binary()
        with MachineLock():
            rows = run_moe_cases(
                moe_calibration_schedules(),
                moe_calibration_problems(),
                SEEDS,
                _validate_with_bench(exe, cache, tolerances, reference_cache, weights=True),
            )
            tau = derive_moe_tau(rows)
            w_tau = derive_moe_w_tau(rows)
            flaw_errors = {}
            problem = MoeProblem(*MOE_FLAW_SHAPE, 8, 2, "half_to_one")
            schedule = moe_calibration_schedules()[0]
            for flaw in MOE_FLAWS:
                validate = _validate_with_bench(
                    exe, cache, tolerances, reference_cache, flaw, strict=False, weights=True
                )
                flaw_errors[flaw] = validate(schedule, problem, SEEDS[0])[0]
    report = {
        "gross_check": GROSS_CHECK,
        "seeds": list(SEEDS),
        "max_abs_err": max(r["max_abs_err"] for r in rows),
        "max_w_err": max(r["max_w_err"] for r in rows),
        "tau": tau,
        "w_tau": w_tau,
        "flaw_abs_err": flaw_errors,
        "rows": rows,
    }
    if out is not None:
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
