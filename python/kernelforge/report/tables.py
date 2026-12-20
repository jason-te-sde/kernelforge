"""Markdown tables rendered from committed results. Nothing here measures anything.

Every table lists the raw per-run values next to the medians and quartiles, as `docs/search.md`
requires, and every figure comes from a summary or a headline window file. The notes the
experiments recorded are attached to the tables they qualify:

- the cost model's quality figure is the Spearman correlation over the random runs, and the cost
  runs, which pick the predicted-fast end of the space, show range restriction;
- the bandwidth coefficient cannot be identified at 2048^3 (the problem is compute bound);
- the best-known kernel's own spread can be wider than the 5% ttw line, so the verdict rests on
  the headline re-measure of the best-known value, and a verdict on an incomplete summary is
  provisional.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from kernelforge.model.hardware import Hardware
from kernelforge.problems import problem_id
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.analysis import NOT_REACHED, TIERS
from kernelforge.search.best import all_problems
from kernelforge.search.runner import RunLog

GEMM_2048_ID = "gemm-2048x2048x2048-none"


def markdown(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def quartiles(values: Sequence[float]) -> tuple[float, float, float]:
    """(Q1, median, Q3) by the inclusive method; a single value is all three."""
    if not values:
        raise ValueError("no values")
    if len(values) == 1:
        return values[0], values[0], values[0]
    q = statistics.quantiles(sorted(values), n=4, method="inclusive")
    return q[0], q[1], q[2]


def ms(ns: float | None) -> str:
    return "-" if ns is None else f"{ns / 1e6:.2f}"


def ttw_text(value: int | float) -> str:
    return ">100" if value >= NOT_REACHED else f"{value:g}"


def _spearman_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _group_name(run: Mapping[str, Any]) -> str:
    name = str(run["method"])
    if run.get("kind"):
        name += f" (baseline: {run['kind']})"
    if run.get("model"):
        name += f" ({run['model']})"
    if run["fixed"]:
        name += " " + ", ".join(f"{k}={str(v).lower()}" for k, v in sorted(run["fixed"].items()))
    return name


def _groups(summary: Mapping[str, Any]) -> dict[str, list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for run_id in sorted(summary["runs"]):
        run = summary["runs"][run_id]
        groups.setdefault(_group_name(run), []).append({**run, "run_id": run_id})
    return groups


def wasted_by_status(logs: Sequence[RunLog]) -> dict[str, dict[str, int]]:
    """Trials that did not give a measurement, per method group, by status."""
    out: dict[str, dict[str, int]] = {}
    for log in logs:
        header = log.header
        name = _group_name(
            {"method": header["method"], "model": header.get("model"), "fixed": header["fixed"]}
        )
        counts = out.setdefault(name, {})
        for trial in log.trials:
            if trial.status != "ok":
                counts[trial.status] = counts.get(trial.status, 0) + 1
    return out


def method_table(summary: Mapping[str, Any], logs: Sequence[RunLog] = ()) -> str:
    """Per method: the raw trials-to-within-5% of every run, their median and quartiles, the best
    time after 25, 50 and 100 trials (median and quartiles over runs) and the wasted trials."""
    excluded = summary.get("excluded_runs", {})  # discarded and incomplete runs (ruling P21)
    wasted = wasted_by_status([log for log in logs if log.header.get("run_id") not in excluded])
    rows = []
    for name, runs in _groups(summary).items():
        raw = [r["ttw"] for r in runs]
        q1, median, q3 = quartiles(raw)
        tier_cells = []
        for tier in TIERS:
            values = [r["tiers"][str(tier)] for r in runs if r["tiers"][str(tier)] is not None]
            if values:
                a, b, c = quartiles(values)
                tier_cells.append(f"{ms(b)} ({ms(a)}-{ms(c)})")
            else:
                tier_cells.append("-")
        lost = wasted.get(name, {})
        rows.append(
            [
                name,
                len(runs),
                ", ".join(ttw_text(v) for v in raw),
                ttw_text(median),
                f"{ttw_text(q1)}-{ttw_text(q3)}",
                *tier_cells,
                ", ".join(f"{k} {v}" for k, v in sorted(lost.items())) or "none",
            ]
        )
    header = [
        "method",
        "runs",
        "trials to within 5%, per run",
        "median",
        "quartiles",
        *(f"best after {t} (ms)" for t in TIERS),
        "wasted trials",
    ]
    return markdown(header, rows) + (
        "\nTimes in the tier columns are `median (Q1-Q3)` over the runs of the method. "
        "`>100` is the sentinel 101: the run never got within 5% of the best known time.\n"
    )


def rank_table(summary: Mapping[str, Any]) -> str:
    """Spearman correlation and top-10 overlap of the model with the measurement, per run."""
    rows = []
    for runs in _groups(summary).values():
        for run in runs:
            rows.append(
                [
                    run["run_id"],
                    _spearman_text(run["spearman_frozen"]),
                    _spearman_text(run["spearman_refit"]),
                    run["top10_overlap_frozen"],
                    run["top10_overlap_refit"],
                    f"{run['refit_coeffs'][0]:.3g}, {run['refit_coeffs'][1]:.3g}",
                ]
            )
    table = markdown(
        [
            "run",
            "Spearman, frozen",
            "Spearman, refit",
            "top-10 overlap, frozen",
            "top-10 overlap, refit",
            "refit coefficients (compute, bandwidth)",
        ],
        rows,
    )
    random_runs = [
        r for r in summary["runs"].values() if r["method"] == "random" and not r["fixed"]
    ]
    lines = [table]
    values = [r["spearman_frozen"] for r in random_runs if r["spearman_frozen"] is not None]
    if values:
        q1, median, q3 = quartiles(values)
        lines.append(
            f"\nThe quality figure of the frozen cost model is the Spearman correlation over the "
            f"random runs, which sample the whole space: median {median:.2f}, quartiles "
            f"{q1:.2f}-{q3:.2f} over {len(values)} runs.\n"
        )
    lines.append(
        "\nThe cost-model runs pick the schedules the model predicts fastest, so their "
        "measured trials cover a narrow range of times: their correlations show range "
        "restriction and are not a measure of model quality.\n"
    )
    if summary["problem_id"] == GEMM_2048_ID:
        lines.append(
            "\nAt 2048^3 the bandwidth coefficient is not identifiable from the measured trials, "
            "so its refit value says nothing.\n"
        )
    return "".join(lines)


def verdict_section(
    summary: Mapping[str, Any],
    spend: Mapping[str, float] | None = None,
    *,
    budget_gated: bool = False,
) -> str:
    """The agent runs and the verdict. A verdict from an incomplete summary is provisional.
    `budget_gated` marks a problem whose agent runs were never run for budget."""
    agent_runs = [r for r in summary["runs"].values() if r["method"] == "agent"]
    if not agent_runs:
        if budget_gated:
            return "not run: budget (docs/agent.md)\n"
        return "No agent runs are recorded for this problem.\n"
    rows = []
    for run_id in sorted(summary["runs"]):
        run = summary["runs"][run_id]
        if run["method"] != "agent":
            continue
        rows.append(
            [
                run_id,
                run["model"],
                ttw_text(run["ttw"]),
                ms(run["tiers"]["100"]),
                "-" if not spend else f"${spend.get(run['model'], 0.0):.2f}",
            ]
        )
    text = markdown(
        ["run", "model", "trials to within 5%", "best after 100 (ms)", "model spend to date"], rows
    )
    verdicts = summary.get("verdicts")
    if not verdicts:
        return text + "\nNo verdict: random or cost-model runs are missing.\n"
    provisional = not summary["complete"] or any(v.get("provisional") for v in verdicts.values())
    for model in sorted(verdicts):
        verdict = verdicts[model]
        answer = "helped" if verdict["helped"] else "did not help"
        text += (
            f"\nVerdict for {model}{' (provisional)' if provisional else ''}: the agent {answer}.\n"
        )
        text += "".join(f"- {reason}\n" for reason in verdict["reasons"])
    if provisional:
        text += (
            "\nThe summary is incomplete: noisy records within 2x of the best known time are "
            "not measured again, so these verdicts may change.\n"
        )
    text += (
        "\nThe best-known kernel's own spread can be wider than the 5% line the trials are "
        "scored against. The headline re-measure settles the best-known value, and the final "
        "verdict uses the re-measured values.\n"
    )
    return text


def usable(item: Mapping[str, Any]) -> bool:
    """True when the entry or baseline was measured quietly. Only quiet values are quoted, so
    this is checked on the flag itself, never assumed from the headline gate."""
    return item.get("quiet") is True


def _best_entry(window: Mapping[str, Any], problem_key: str) -> Mapping[str, Any] | None:
    for entry in window["entries"]:
        if entry["problem_key"] == problem_key and entry["roles"][0] in ("best", "parent_best"):
            return entry
    return None


def _baseline(window: Mapping[str, Any], pid: str, threads: int) -> Mapping[str, Any] | None:
    for item in window["baselines"]:
        if item["problem_id"] == pid and item["threads"] == threads:
            return item
    return None


def _blas_backend(config: str) -> str | None:
    match = re.search(r"BLAS_INFO=(\w+)", config)
    return match.group(1) if match else None


def baseline_table(window: Mapping[str, Any]) -> str:
    """Our best kernel against the PyTorch baselines of the same problem, from one window."""
    rows = []
    backend = None
    for key, problem in all_problems().items():
        entry = _best_entry(window, key)
        if entry is None:
            continue
        if not usable(entry) or entry["median_ns"] is None:
            rows.append([key, "excluded: not measured quietly", "-", "-", "-", "-"])
            continue
        pid = problem_id(problem)
        for threads in sorted({b["threads"] for b in window["baselines"]}):
            item = _baseline(window, pid, threads)
            if item is None:
                continue
            if not usable(item):
                rows.append(
                    [
                        key,
                        ms(entry["median_ns"]),
                        f"PyTorch, {threads} threads: excluded, not measured quietly",
                        "-",
                        "-",
                        "-",
                    ]
                )
                continue
            backend = backend or _blas_backend(item["torch_config"])
            for name, timing in item["variants"].items():
                rows.append(
                    [
                        key,
                        f"{entry['median_ns'] / 1e6:.2f} ({entry['schedule']['threads']} threads)",
                        f"{item['labels'][name]}, {threads} threads",
                        ms(timing["median_ns"]),
                        f"{timing['cv'] * 100:.1f}%",
                        f"{timing['median_ns'] / entry['median_ns']:.2f}",
                    ]
                )
    text = markdown(
        [
            "problem",
            "kernelforge best (ms)",
            "PyTorch variant",
            "PyTorch (ms)",
            "PyTorch cv",
            "PyTorch time / ours",
        ],
        rows,
    )
    if backend == "accelerate":
        text += (
            "\nPyTorch's BLAS backend here is Accelerate. Its sgemm can use Apple's matrix "
            "coprocessor (AMX, undocumented), which NEON kernels cannot reach, so the roofline "
            "uses the measured NEON peak and a PyTorch GEMM may run well above it.\n"
        )
    text += (
        "\nThe MoE baseline is a hand-written PyTorch layer, not an optimised library "
        "operator: PyTorch CPU has no fused MoE operator.\n"
    )
    return text


def fusion_table(window: Mapping[str, Any], hw: Hardware, expert_counts: Any = None) -> str:
    """Fused against unfused: measured runtime and workspace, modeled and compulsory DRAM bytes."""
    from kernelforge.model.traffic_attention import traffic_attention
    from kernelforge.model.traffic_gemm import gemm_traffic

    rows = []
    for entry in window["entries"]:
        roles = set(entry["roles"])
        if not roles & {"fused_best", "unfused_best"}:
            continue
        if not usable(entry) or entry["median_ns"] is None:
            rows.append(
                [
                    entry["problem_key"],
                    "fused" if "fused_best" in roles else "unfused",
                    "excluded: not measured quietly",
                    "-",
                    "-",
                    "-",
                    "-",
                ]
            )
            continue
        problem = all_problems()[entry["problem_key"]]
        schedule = validate_schedule(entry["schedule"], problem).schedule
        if entry["problem_key"] == "gemm_mlp":
            traffic = gemm_traffic(schedule, problem, hw)
        elif entry["problem_key"] == "attention":
            traffic = traffic_attention(schedule, problem, hw)
        else:
            continue
        rows.append(
            [
                entry["problem_key"],
                "fused" if "fused_best" in roles else "unfused",
                ms(entry["median_ns"]),
                f"{entry['cv'] * 100:.1f}%",
                entry["workspace_bytes"],
                f"{traffic.dram_bytes:.4g}",
                f"{traffic.compulsory_bytes:.4g}",
            ]
        )
    return markdown(
        [
            "problem",
            "variant",
            "median (ms)",
            "cv",
            "workspace (bytes, measured)",
            "modeled DRAM bytes",
            "compulsory DRAM bytes",
        ],
        rows,
    ) + (
        "\nRuntime and workspace are measured. DRAM bytes are the traffic model's, not a "
        "counter reading.\n"
    )


def best_table(window: Mapping[str, Any], hw: Hardware) -> str:
    """The best kernel of every problem in a window against the measured NEON peak."""
    rows = []
    for key in all_problems():
        entry = _best_entry(window, key)
        if entry is None:
            continue
        if not usable(entry) or entry["median_ns"] is None:
            rows.append([key, "excluded: not measured quietly", "-", "-", "-", "-", "-"])
            continue
        threads = entry["schedule"]["threads"]
        peak = hw.peak_at(threads)
        rows.append(
            [
                key,
                ms(entry["median_ns"]),
                f"{entry['cv'] * 100:.1f}%",
                f"{entry['gflops']:.1f}" if entry["gflops"] is not None else "-",
                threads,
                f"{100 * entry['gflops'] / peak:.1f}%" if entry["gflops"] is not None else "-",
                entry["schedule_hash"][:12],
            ]
        )
    return markdown(
        ["problem", "median (ms)", "cv", "GFLOP/s", "threads", "of NEON peak", "schedule"], rows
    )


def reproducibility_table(result: Mapping[str, Mapping[str, Any]]) -> str:
    """Within-window cv and between-window spread of the medians per kernel."""
    rows = [
        [
            kernel,
            figures["windows"],
            ", ".join(f"{m / 1e6:.2f}" for m in figures["medians_ns"]),
            ", ".join(f"{cv * 100:.1f}%" for cv in figures["within_window_cv"]),
            "-"
            if figures["between_window_spread"] is None
            else f"{figures['between_window_spread'] * 100:.2f}%",
        ]
        for kernel, figures in sorted(result.items())
    ]
    return markdown(
        [
            "kernel",
            "windows",
            "median per window (ms)",
            "cv per window",
            "between-window spread (max-min)/median",
        ],
        rows,
    )


SETTLED_NOTE = (
    "These tables use the settled values: a kernel's value is the median of the three window "
    "medians (`results/headline/settled.json`)."
)


def settled_rows(
    settled: Mapping[str, Any], plan: Mapping[str, Any]
) -> list[tuple[str, str, str, Mapping[str, Any]]]:
    """(problem key, entry id, note, entry) of the settled best of every primary problem, then of
    every supplementary problem: its single listed entry, the parent's planned best.

    `plan` maps an entry id to its planned entry (anything with `.raw`).
    """
    entries = settled["entries"]
    rows = [(key, eid, "settled best", entries[eid]) for key, eid in settled["best"].items()]
    for eid, item in sorted(entries.items()):
        if "parent_best" in item["roles"]:
            rows.append((item["problem_key"], eid, "parent's planned best", item))
    return [row for row in rows if row[1] in plan]


def _threads(plan: Mapping[str, Any], eid: str) -> int:
    return int(plan[eid].raw["threads"])


def settled_best_table(settled: Mapping[str, Any], plan: Mapping[str, Any], hw: Hardware) -> str:
    """The settled best of every problem: value, rate and the share of the measured NEON peak."""
    rows = []
    for key, eid, note, item in settled_rows(settled, plan):
        threads = _threads(plan, eid)
        gflops = item.get("gflops")
        rows.append(
            [
                key,
                eid,
                ms(item["value_ns"]),
                "-" if gflops is None else f"{gflops:.1f}",
                threads,
                "-" if gflops is None else f"{100 * gflops / hw.peak_at(threads):.1f}%",
                note,
            ]
        )
    return markdown(
        ["problem", "kernel", "value (ms)", "GFLOP/s", "threads", "of NEON peak", "note"], rows
    )


def settled_baseline_table(
    settled: Mapping[str, Any], plan: Mapping[str, Any], torch_config: str = ""
) -> str:
    """The settled PyTorch baselines next to the settled kernel of the same problem."""
    rows = []
    backend = _blas_backend(torch_config)
    for key, eid, _, item in settled_rows(settled, plan):
        ours = item["value_ns"]
        for base_key in sorted(settled["baselines"]):
            base = settled["baselines"][base_key]
            if base["problem_id"] != item["problem_id"]:
                continue
            for variant in base["variants"].values():
                rows.append(
                    [
                        key,
                        f"{ours / 1e6:.2f} ({_threads(plan, eid)} threads)",
                        f"{variant['label']}, {base['threads']} threads",
                        ms(variant["value_ns"]),
                        f"{variant['value_ns'] / ours:.2f}",
                    ]
                )
    text = markdown(
        ["problem", "kernelforge (ms)", "PyTorch variant", "PyTorch (ms)", "PyTorch time / ours"],
        rows,
    )
    if backend == "accelerate":
        text += (
            "\nPyTorch's BLAS backend here is Accelerate. Its sgemm can use Apple's matrix "
            "coprocessor (AMX, undocumented), which NEON kernels cannot reach, so the roofline "
            "uses the measured NEON peak and a PyTorch GEMM may run well above it.\n"
        )
    text += (
        "\nThe MoE baseline is a hand-written PyTorch layer, not an optimised library "
        "operator: PyTorch CPU has no fused MoE operator.\n"
    )
    return text


def settled_fusion_table(settled: Mapping[str, Any], plan: Mapping[str, Any], hw: Hardware) -> str:
    """Fused against unfused at the settled values, with the traffic model's DRAM bytes.

    gemm_mlp: the settled fusion pair. attention: the settled best against the best entry of
    role `unfused_best`.
    """
    from kernelforge.model.traffic_attention import traffic_attention
    from kernelforge.model.traffic_gemm import gemm_traffic

    entries = settled["entries"]
    pairs: dict[str, tuple[str, str]] = {
        key: (pair["fused"], pair["unfused"]) for key, pair in settled["fusion"].items()
    }
    unfused = next(
        (
            e
            for e, v in sorted(entries.items())
            if v["problem_key"] == "attention" and "unfused_best" in v["roles"]
        ),
        None,
    )
    if "attention" in settled["best"] and unfused is not None:
        pairs.setdefault("attention", (settled["best"]["attention"], unfused))
    rows = []
    for key, (fused_id, unfused_id) in pairs.items():
        for variant, eid in (("fused", fused_id), ("unfused", unfused_id)):
            if eid not in plan:
                continue
            problem = all_problems()[key]
            schedule = validate_schedule(plan[eid].raw, problem).schedule
            traffic = (
                gemm_traffic(schedule, problem, hw)
                if key.startswith("gemm")
                else traffic_attention(schedule, problem, hw)
            )
            rows.append(
                [
                    key,
                    variant,
                    eid,
                    ms(entries[eid]["value_ns"]),
                    f"{traffic.dram_bytes:.4g}",
                    f"{traffic.compulsory_bytes:.4g}",
                ]
            )
    return (
        markdown(
            [
                "problem",
                "variant",
                "kernel",
                "value (ms)",
                "modeled DRAM bytes",
                "compulsory DRAM bytes",
            ],
            rows,
        )
        + "\nValues are settled; DRAM bytes are the traffic model's, not a counter reading.\n"
    )
