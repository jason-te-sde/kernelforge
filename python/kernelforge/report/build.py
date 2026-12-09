"""`kf report`: the tables and figures of the results, written into one directory.

It reads committed results only (search summaries and logs, headline windows, hardware) and
measures nothing. A section whose results do not exist yet says so instead of staying silent.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from kernelforge.evaluator.machine import load_hardware
from kernelforge.headline import reproducibility
from kernelforge.model.hardware import Hardware
from kernelforge.model.roofline import RooflinePoint
from kernelforge.model.traffic_attention import traffic_attention
from kernelforge.model.traffic_gemm import gemm_traffic
from kernelforge.model.traffic_moe import traffic_moe
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.report import plots, tables
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.analysis import load_logs
from kernelforge.search.best import all_problems

HARDWARE_JSON = Path("results") / "hardware" / "m2.json"
SPEND_JSON = Path("results") / "agent" / "spend.jsonl"


def window_files(root: Path) -> list[Path]:
    return sorted((root / "results" / "headline").glob("window-*.json"))


def roofline_points(
    window: Mapping[str, Any], hw: Hardware, expert_counts: Sequence[int] | None = None
) -> list[RooflinePoint]:
    """The best kernel of every problem as a roofline point: modeled arithmetic intensity (FLOPs
    over modeled DRAM bytes) against the achieved rate. A MoE point needs `expert_counts`."""
    points = []
    for key, problem in all_problems().items():
        entry = next(
            (
                e
                for e in window["entries"]
                if e["problem_key"] == key and e["roles"][0] in ("best", "parent_best")
            ),
            None,
        )
        if entry is None or entry["gflops"] is None or entry.get("quiet") is not True:
            continue
        schedule = validate_schedule(entry["schedule"], problem).schedule
        if key.startswith("gemm"):
            traffic = gemm_traffic(schedule, problem, hw)
        elif key.startswith("attention"):
            traffic = traffic_attention(schedule, problem, hw)
        elif expert_counts is not None:
            traffic = traffic_moe(schedule, problem, hw, expert_counts)
        else:
            continue
        points.append(
            RooflinePoint(
                f"{key} ({entry['schedule']['threads']} threads)",
                traffic.flops / traffic.dram_bytes,
                entry["gflops"],
                entry["schedule"]["threads"],
            )
        )
    return points


def _spend_by_model(root: Path) -> dict[str, float]:
    path = root / SPEND_JSON
    if not path.is_file():
        return {}
    totals: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            totals[record["model"]] = totals.get(record["model"], 0.0) + record["cost_usd"]
    return totals


def build_report(
    root: Path, out_dir: Path, expert_counts: Sequence[int] | None = None
) -> list[Path]:
    """Writes `report.md` and the SVG figures into `out_dir`; returns the files."""
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    sections = ["# Results report\n"]
    spend = _spend_by_model(root)

    sections.append("\n## Search\n")
    any_search = False
    for key, problem in PRIMARY.items():
        pid = problem_id(problem)
        summary_path = root / "results" / "search" / pid / "summary.json"
        if not summary_path.is_file():
            sections.append(f"\n### {key} ({pid})\n\nNo analysed search results yet.\n")
            continue
        any_search = True
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        logs = load_logs(root, pid)
        flag = "" if summary["complete"] else " (incomplete: noisy records are unresolved)"
        sections.append(f"\n### {key} ({pid}){flag}\n\n")
        sections.append(tables.method_table(summary, logs))
        sections.append("\n#### Cost-model rank agreement\n\n" + tables.rank_table(summary))
        sections.append("\n#### Agent\n\n" + tables.verdict_section(summary, spend))
        figure = out_dir / f"search-{key}.svg"
        plots.search_curves(key, figure, root)
        written.append(figure)
        sections.append(f"\n![search curves of {key}]({figure.name})\n")
    if not any_search:
        sections.append("\nNo search results are analysed yet.\n")

    sections.append("\n## Headline measurements\n")
    windows = window_files(root)
    hardware_path = root / HARDWARE_JSON
    if not windows or not hardware_path.is_file():
        sections.append("\nNo headline window is committed yet.\n")
    else:
        hw = load_hardware(hardware_path)
        latest = json.loads(windows[-1].read_text(encoding="utf-8"))
        sections.append(f"\nLatest window: {windows[-1].name}, {len(windows)} committed.\n")
        sections.append("\n### Best kernels\n\n" + tables.best_table(latest, hw))
        sections.append("\n### Against PyTorch\n\n" + tables.baseline_table(latest))
        sections.append("\n### Fusion\n\n" + tables.fusion_table(latest, hw))
        sections.append(
            "\n### Reproducibility\n\n" + tables.reproducibility_table(reproducibility(windows))
        )
        points = roofline_points(latest, hw, expert_counts)
        if points:
            figure = out_dir / "roofline.svg"
            plots.roofline_svg(points, hw, figure)
            written.append(figure)
            sections.append(f"\n![roofline]({figure.name})\n")
    report = out_dir / "report.md"
    report.write_text("".join(sections), encoding="utf-8")
    return [report, *written]
