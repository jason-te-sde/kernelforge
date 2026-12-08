"""The attention tolerance (spec 8.2, ADR 0003).

tau_att is four times the largest max-abs-error that a correct kernel shows against the fp64
reference, over every (br, bc) in {16, 64} x {16, 128} with libm exp, 8 x 8 register tiles and one
thread, on the validation shapes and the primary shape, with and without the causal mask. The
cases only validate: nothing here times anything. Every case must also stay under the gross check
(1e-3); one that does not is a bug in a kernel, not a tolerance, and stops the derivation.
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
from kernelforge.problems import PRIMARY, AttentionProblem, problem_id, validation_shapes
from kernelforge.schedule.validate import validate_schedule

BLOCKS = ((16, 16), (16, 128), (64, 16), (64, 128))
SEEDS = (1, 2, 3)
GROSS_CHECK = 1e-3
TAU_FACTOR = 4.0
EXP_IMPLS = ("libm", "neon_poly")
# The flaws that tau has to catch, each on the problem where it shows.
FLAWS = {"softmax_no_rescale": False, "causal_off_by_one": True}
FLAW_SHAPE = (3, 130)

Validate = Callable[[dict[str, Any], AttentionProblem, int], float]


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


def derive_tau(rows: Sequence[dict[str, Any]]) -> float:
    """Four times the largest libm error. Every row, neon_poly included, must pass the gross
    check first."""
    for row in rows:
        if not row["max_abs_err"] <= GROSS_CHECK:
            raise GrossCheckFailed(
                f"{row['problem']} seed {row['seed']} with br={row['br']} bc={row['bc']} "
                f"exp={row['exp_impl']} has max abs error {row['max_abs_err']:.3g}, above the "
                f"gross check {GROSS_CHECK}"
            )
    libm = [row["max_abs_err"] for row in rows if row["exp_impl"] == "libm"]
    worst = max(libm, default=0.0)
    if worst == 0.0:
        raise ValueError("every libm case has zero error: nothing to calibrate a tolerance on")
    return TAU_FACTOR * worst


def _validate_with_bench(
    exe: Path,
    cache: KernelCache,
    tolerances: Path,
    reference_cache: Path,
    flaw: str | None = None,
    strict: bool = True,
) -> Validate:
    """A validator of one case. `strict` makes any outcome but `ok` a gross-check failure: a
    kernel that outputs NaN or inf stops kf-bench at the first bad element, so the error it
    reports (0 when that is element 0) says nothing. The flaw measurement is not strict."""
    flags = default_flags(repo_root(), flaw=flaw)

    def validate(raw: dict[str, Any], problem: AttentionProblem, seed: int) -> float:
        vs = validate_schedule(raw, problem)
        lib = cache.build(generate(vs, flaw=flaw), flags)
        outcome = run_bench(
            exe,
            lib,
            problem,
            seed=seed,
            mode="validate",
            timing={},
            workers=1,
            reference_cache=reference_cache,
            tolerances=tolerances,
        )
        if isinstance(outcome, BenchCrash):
            raise RuntimeError(f"kf-bench failed on {problem_id(problem)}: {outcome.stderr_tail}")
        assert isinstance(outcome, BenchResult)
        if strict and outcome.status != "ok":
            raise GrossCheckFailed(
                f"{problem_id(problem)} seed {seed} with {raw['exp_impl']} exp: status "
                f"{outcome.status}, {outcome.verdict.get('reason')}"
            )
        # An `incorrect` verdict still carries the error of the shape that failed.
        return float(outcome.verdict["max_abs_err"])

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
