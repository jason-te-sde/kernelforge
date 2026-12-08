"""Builds the messages that ask a model for the next schedule."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kernelforge.model.hardware import Hardware
from kernelforge.model.roofline import RooflinePoint, bound_of
from kernelforge.model.traffic_attention import traffic_attention
from kernelforge.model.traffic_gemm import Traffic, gemm_traffic
from kernelforge.model.traffic_moe import traffic_moe
from kernelforge.problems import AttentionProblem, GemmProblem, MoeProblem, Problem
from kernelforge.schedule.validate import KINDS, ScheduleError, validate_schedule
from kernelforge.search.state import Trial

PROMPT_VERSION = "1"
AGENT_KINDS = ("gemm", "attention", "moe")
BEST_SHOWN = 5
RECENT_SHOWN = 15
ERROR_CHARS = 300

# The keys of a history row and of the best-kernel profile. They are part of the prompt hash.
ROW_FIELDS = (
    "index",
    "status",
    "schedule",
    "median_ns",
    "gflops",
    "pct_neon_peak",
    "pct_attainable",
    "bound",
    "dram_bytes",
    "error",
)
BEST_FIELDS = (
    "index",
    "schedule",
    "median_ns",
    "min_ns",
    "iqr_ns",
    "cv",
    "gflops",
    "gb_per_s",
    "pct_neon_peak",
    "pct_attainable",
    "bound",
    "dram_bytes",
)

_TEMPLATE = Path(__file__).with_name("prompt_template.md")
_BLOCK = re.compile(r"^<!-- block: ([\w@]+) -->\n", re.MULTILINE)
HARDWARE_JSON = "results/hardware/m2.json"


def _template() -> str:
    return _TEMPLATE.read_text(encoding="utf-8")


def _blocks() -> dict[str, str]:
    """The named blocks of the template: all the text the model reads."""
    text = _template()
    marks = list(_BLOCK.finditer(text))
    blocks = {}
    for mark, following in zip(marks, [*marks[1:], None], strict=True):
        end = following.start() if following else len(text)
        blocks[mark.group(1)] = text[mark.end() : end].strip()
    return blocks


def _check_kind(kind: str) -> None:
    if kind not in AGENT_KINDS:
        raise ValueError(f"the agent has no prompt for kind {kind!r}: one of {list(AGENT_KINDS)}")


def kind_of_problem(problem: Problem) -> str:
    """The schedule kind the agent proposes for `problem`."""
    if isinstance(problem, GemmProblem):
        return "gemm"
    if isinstance(problem, AttentionProblem):
        return "attention"
    if isinstance(problem, MoeProblem):
        return "moe"
    raise ValueError(f"no prompt for {type(problem).__name__}")


def block_names(kind: str) -> list[str]:
    """The blocks the prompt of `kind` is made of: the shared ones and the kind's own."""
    _check_kind(kind)
    return [n for n in _blocks() if "@" not in n or n.endswith(f"@{kind}")]


def prompt_hash(kind: str) -> str:
    """sha256 of the blocks of `kind`, the prompt version and the settings that shape the history.

    Everything the model reads comes from those blocks or from these settings, so a run's header
    pins the prompt by this one value. Another kind's blocks are not in it: editing them leaves
    this hash alone.
    """
    blocks = _blocks()
    settings = {
        "kind": kind,
        "best_shown": BEST_SHOWN,
        "recent_shown": RECENT_SHOWN,
        "error_chars": ERROR_CHARS,
        "row_fields": list(ROW_FIELDS),
        "best_fields": list(BEST_FIELDS),
        "json": "indent=2 sort_keys",
    }
    own = {name: blocks[name] for name in block_names(kind)}
    text = json.dumps(own, sort_keys=True) + PROMPT_VERSION + json.dumps(settings, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def reask_message(error: str) -> str:
    """What the model is told when its reply was rejected."""
    return _blocks()["reask"].replace("{{error}}", error)


def load_hw_summary(root: Path) -> dict[str, Any]:
    """The machine facts the prompt shows: the measured peaks and bandwidths (spec 6.1)."""
    hardware = json.loads((root / HARDWARE_JSON).read_text(encoding="utf-8"))
    summary: dict[str, Any] = {key: hardware[key] for key in ("peak_gflops", "bw_gbps")}
    for name, key in (("l1d_bytes", "l1d"), ("l2_bytes", "l2"), ("line_bytes", "line")):
        summary[name] = hardware["machine"]["cache_bytes"][key]
    summary["chip"] = hardware["machine"]["chip"]
    return summary


def schedule_schema(kind: str) -> dict[str, Any]:
    """The JSON Schema of a schedule kind, as pydantic emits it."""
    _check_kind(kind)
    return KINDS[kind][0].model_json_schema()


def _traffic(
    problem: Problem, schedule: Any, hw: Hardware, expert_counts: Sequence[int] | None
) -> Traffic:
    if isinstance(problem, GemmProblem):
        return gemm_traffic(schedule, problem, hw)
    if isinstance(problem, AttentionProblem):
        return traffic_attention(schedule, problem, hw)
    if isinstance(problem, MoeProblem):
        if expert_counts is None:
            raise ValueError("a MoE profile needs expert_counts, the routing of the search inputs")
        return traffic_moe(schedule, problem, hw, expert_counts)
    raise ValueError(f"no profile for {type(problem).__name__}")


def trial_profile(
    problem: Problem,
    hw: Hardware,
    trial: Trial,
    expert_counts: Sequence[int] | None = None,
) -> dict[str, Any] | None:
    """Achieved rate and roofline position of a measured trial, or None when it has none.

    The traffic is the model's account of bytes and FLOPs only; no predicted time is involved.
    """
    kind_of_problem(problem)
    if trial.status != "ok" or trial.median_ns is None or trial.raw is None:
        return None
    try:
        schedule = validate_schedule(trial.raw, problem).schedule
    except ScheduleError:
        return None
    traffic = _traffic(problem, schedule, hw, expert_counts)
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


def _row(
    problem: Problem, hw: Hardware, trial: Trial, expert_counts: Sequence[int] | None = None
) -> dict[str, Any]:
    row: dict[str, Any] = {"index": trial.index, "status": trial.status}
    if trial.raw is not None and "__invalid__" not in trial.raw:
        row["schedule"] = trial.raw
    if trial.median_ns is not None:
        row["median_ns"] = trial.median_ns
    profile = trial_profile(problem, hw, trial, expert_counts)
    if profile is not None:
        row.update(profile)
    error = trial.meta.get("error")
    if error:
        row["error"] = str(error)[:ERROR_CHARS]
    return row


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True)


def _problem_text(problem: Problem, blocks: dict[str, str]) -> str:
    kind = kind_of_problem(problem)
    text = blocks[f"problem@{kind}"]
    if isinstance(problem, GemmProblem):
        text = text.replace("{{epilogue}}", blocks[f"epilogue_{problem.epilogue}@gemm"])
    elif isinstance(problem, AttentionProblem):
        mask = "mask_causal@attention" if problem.causal else "mask_full@attention"
        text = text.replace("{{mask}}", blocks[mask])
    else:
        text = text.replace("{{skew}}", blocks[f"skew_{problem.skew}@moe"])
    for field in dataclasses.fields(problem):
        text = text.replace("{{" + field.name + "}}", str(getattr(problem, field.name)))
    return text


def best_profile(
    problem: Problem,
    hw_summary: dict[str, Any],
    trial: Trial,
    timing: dict[str, Any] | None,
    expert_counts: Sequence[int] | None = None,
) -> dict[str, Any]:
    """The best kernel's profile report (spec 6.4): timing spread, rate, traffic, roofline.

    `timing` is the stored measurement's timing block; without it only what the trial itself
    carries is reported.
    """
    profile = trial_profile(problem, Hardware.from_dict(hw_summary), trial, expert_counts) or {}
    report: dict[str, Any] = {
        "index": trial.index,
        "schedule": trial.raw,
        "median_ns": trial.median_ns,
        **profile,
    }
    if timing:
        if "min_ns" in timing:
            report["min_ns"] = timing["min_ns"]
        if "cv" in timing:
            report["cv"] = round(timing["cv"], 4)
        if "p25_ns" in timing and "p75_ns" in timing:
            report["iqr_ns"] = [timing["p25_ns"], timing["p75_ns"]]
    if "dram_bytes" in report and trial.median_ns:
        report["gb_per_s"] = round(report["dram_bytes"] / trial.median_ns, 2)
    return report


def build_messages(
    problem: Problem,
    hw_summary: dict[str, Any],
    schema: dict[str, Any],
    history: list[Trial],
    best: dict[str, Any] | None,
    expert_counts: Sequence[int] | None = None,
) -> list[dict[str, str]]:
    """The system and user message for the next proposal. The same inputs give the same text."""
    blocks = _blocks()
    kind = kind_of_problem(problem)
    if isinstance(problem, MoeProblem) and expert_counts is None:
        raise ValueError("a MoE prompt needs expert_counts, the routing of the search inputs")
    hw = Hardware.from_dict(hw_summary)
    shown = [_row(problem, hw, t, expert_counts) for t in select_history(history)]
    user = blocks["user"]
    filled = {
        "{{problem}}": _problem_text(problem, blocks),
        "{{hardware}}": _json(hw_summary),
        "{{schema}}": _json(schema),
        "{{constraints}}": blocks[f"constraints@{kind}"],
        "{{history}}": _json(shown) if shown else blocks["no_history"],
        "{{best}}": _json(best) if best is not None else blocks["no_best"],
    }
    for placeholder, text in filled.items():
        user = user.replace(placeholder, text)
    system = (
        blocks["system"]
        .replace("{{role}}", blocks[f"role@{kind}"])
        .replace("{{choice}}", blocks[f"choice@{kind}"])
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
