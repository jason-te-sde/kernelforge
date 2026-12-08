"""Builds the messages that ask a model for the next schedule."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from kernelforge.model.hardware import Hardware
from kernelforge.model.roofline import RooflinePoint, bound_of
from kernelforge.model.traffic_gemm import gemm_traffic
from kernelforge.problems import GemmProblem, Problem
from kernelforge.schedule.space import VALUE_SETS
from kernelforge.schedule.validate import ScheduleError, validate_schedule
from kernelforge.search.state import Trial

PROMPT_VERSION = "1"
BEST_SHOWN = 5
RECENT_SHOWN = 15
ERROR_CHARS = 300
USER_MARKER = "<!-- user -->"

_TEMPLATE = Path(__file__).with_name("prompt_template.md")
HARDWARE_JSON = "results/hardware/m2.json"
MICROKERNEL_JSON = "results/hardware/microkernel.json"


def _template() -> str:
    return _TEMPLATE.read_text(encoding="utf-8")


def prompt_hash() -> str:
    """sha256 of the template text and the prompt version: what a run's header records."""
    return hashlib.sha256((_template() + PROMPT_VERSION).encode("utf-8")).hexdigest()


def load_hw_summary(root: Path) -> dict[str, Any]:
    """The machine facts the prompt shows: ceilings, cache sizes and the best micro-kernels."""
    hardware = json.loads((root / HARDWARE_JSON).read_text(encoding="utf-8"))
    micro = json.loads((root / MICROKERNEL_JSON).read_text(encoding="utf-8"))
    best = sorted(micro["results"], key=lambda r: -r["gflops"])[:5]
    summary = {key: hardware[key] for key in ("peak_gflops", "bw_gbps") if key in hardware}
    summary.update(
        {
            k: hardware["machine"]["cache_bytes"][v]
            for k, v in (("l1d_bytes", "l1d"), ("l2_bytes", "l2"), ("line_bytes", "line"))
        }
    )
    summary["chip"] = hardware["machine"]["chip"]
    summary["performance_cores"] = hardware["machine"]["perflevel_cores"]["performance"]
    summary["best_microkernels_one_thread"] = [
        {k: r[k] for k in ("mr", "nr", "k_unroll", "pack_a", "pack_b", "gflops")} for r in best
    ]
    return summary


def schedule_schema(kind: str) -> dict[str, Any]:
    """The parameters of a schedule kind with their allowed values, and the rules between them."""
    if kind not in VALUE_SETS:
        raise ValueError(f"unknown schedule kind {kind!r}: one of {sorted(VALUE_SETS)}")
    schema: dict[str, Any] = {
        "parameters": {name: list(values) for name, values in VALUE_SETS[kind].items()}
    }
    if kind == "gemm":
        schema["rules"] = [
            'kind is the string "gemm".',
            "The micro-kernel keeps an mr x nr tile of C in NEON registers: "
            "mr*nr/4 + nr/4 + ceil(mr/4) must not exceed 32.",
            "kc, mc and nc are the cache block sizes along k, m and n.",
            "outer_order lists the loops jc (n blocks), pc (k blocks) and ic (m blocks), "
            "outermost first.",
            "prefetch_distance counts packed k steps ahead and matters only when prefetch is not "
            '"off"; partition matters only when threads > 1.',
            "fuse_epilogue matters only when the problem has an epilogue.",
        ]
    return schema


def trial_profile(problem: Problem, hw: Hardware, trial: Trial) -> dict[str, Any] | None:
    """Achieved rate and roofline position of a measured trial, or None when it has none."""
    if not isinstance(problem, GemmProblem):
        raise ValueError(f"the prompt supports GEMM problems only, got {type(problem).__name__}")
    if trial.status != "ok" or trial.median_ns is None or trial.raw is None:
        return None
    try:
        schedule = validate_schedule(trial.raw, problem).schedule
    except ScheduleError:
        return None
    traffic = gemm_traffic(schedule, problem, hw)  # type: ignore[arg-type]
    gflops = traffic.flops / trial.median_ns
    ai = traffic.flops / traffic.dram_bytes
    point = RooflinePoint("trial", ai, gflops, schedule.threads)  # type: ignore[union-attr]
    return {
        "gflops": round(gflops, 2),
        "pct_neon_peak": round(point.pct_of_peak(hw), 1),
        "pct_attainable": round(point.pct_of_attainable(hw), 1),
        "bound": bound_of(ai, hw, schedule.threads),  # type: ignore[union-attr]
        "dram_bytes": int(traffic.dram_bytes),
    }


def select_history(trials: list[Trial]) -> list[Trial]:
    """The best 5 measured trials and the last 15, once each, in trial order."""
    timed = sorted(
        (t for t in trials if t.status == "ok" and t.median_ns is not None),
        key=lambda t: (t.median_ns, t.index),
    )
    keep = {t.index for t in timed[:BEST_SHOWN]} | {t.index for t in trials[-RECENT_SHOWN:]}
    return [t for t in trials if t.index in keep]


def _row(problem: Problem, hw: Hardware, trial: Trial) -> dict[str, Any]:
    row: dict[str, Any] = {"index": trial.index, "status": trial.status}
    if trial.raw is not None and "__invalid__" not in trial.raw:
        row["schedule"] = trial.raw
    if trial.median_ns is not None:
        row["median_ns"] = trial.median_ns
    profile = trial_profile(problem, hw, trial)
    if profile is not None:
        row.update(profile)
    error = trial.meta.get("error")
    if error:
        row["error"] = str(error)[:ERROR_CHARS]
    return row


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True)


def _problem_text(problem: Problem) -> str:
    if not isinstance(problem, GemmProblem):
        raise ValueError(f"the prompt supports GEMM problems only, got {type(problem).__name__}")
    epilogue = {
        "none": "no epilogue",
        "bias": "a bias added per column",
        "bias_gelu": "a bias added per column, then GELU",
    }[problem.epilogue]
    return (
        f"C = A x B with A {problem.m} x {problem.k}, B {problem.k} x {problem.n} and "
        f"C {problem.m} x {problem.n}, fp32, row-major, forward only; the epilogue is {epilogue}. "
        f"(m={problem.m}, n={problem.n}, k={problem.k}.)"
    )


def build_messages(
    problem: Problem,
    hw_summary: dict[str, Any],
    schema: dict[str, Any],
    history: list[Trial],
    best_profile: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """The system and user message for the next proposal. The same inputs give the same text."""
    hw = Hardware.from_dict(hw_summary)
    shown = [_row(problem, hw, t) for t in select_history(history)]
    history_text = _json(shown) if shown else "Nothing yet: this is the first proposal."
    best_text = (
        "Best so far:\n\n" + _json(best_profile)
        if best_profile is not None
        else "There is no measured schedule yet."
    )
    system, user = _template().split(USER_MARKER)
    filled = {
        "{{problem}}": _problem_text(problem),
        "{{hardware}}": _json(hw_summary),
        "{{schema}}": _json(schema),
        "{{history}}": history_text,
        "{{best}}": best_text,
    }
    for placeholder, text in filled.items():
        user = user.replace(placeholder, text)
    return [
        {"role": "system", "content": system.strip()},
        {"role": "user", "content": user.strip()},
    ]
