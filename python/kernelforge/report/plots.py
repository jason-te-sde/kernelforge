"""Plots. This module holds the roofline ceilings; other figures are added by later tasks."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kernelforge import paths  # noqa: E402
from kernelforge.model.hardware import Hardware  # noqa: E402
from kernelforge.model.roofline import RooflinePoint, attainable_gflops  # noqa: E402
from kernelforge.problems import PRIMARY, problem_id  # noqa: E402

CEILING_THREADS = (1, 4, 8)


def plot_roofline_ceilings(
    hw: Hardware, path: Path | str, threads: tuple[int, ...] = CEILING_THREADS
) -> None:
    """Draws the measured ceilings per thread count: L1, L2 and DRAM bandwidth, and the peak.

    The SVG is deterministic: it carries no date and a fixed id salt, so a re-run is byte-equal.
    """
    # Ascending AI from 1/16 to 128 FLOP/byte, log-spaced by powers of two.
    ais = [2.0**k for k in range(-4, 8)]
    fig, axes = plt.subplots(1, len(threads), figsize=(4.2 * len(threads), 3.8), sharey=True)
    for ax, n in zip(axes if len(threads) > 1 else [axes], threads, strict=True):
        for level, style in (("dram", "-"), ("l2", "--"), ("l1", ":")):
            ax.plot(
                ais,
                [attainable_gflops(ai, hw, n, level) for ai in ais],
                style,
                label=f"{level.upper()} bandwidth",
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"{n} thread{'s' if n > 1 else ''}: peak {hw.peak_at(n):.0f} GFLOP/s")
        ax.set_xlabel("arithmetic intensity (FLOP/byte)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("attainable GFLOP/s")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({"svg.hashsalt": "kernelforge"}):
        fig.savefig(Path(path), format="svg", metadata={"Date": None, "Creator": "kernelforge"})
    plt.close(fig)


def _save(fig: plt.Figure, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({"svg.hashsalt": "kernelforge"}):
        fig.savefig(Path(path), format="svg", metadata={"Date": None, "Creator": "kernelforge"})
    plt.close(fig)


def roofline_svg(
    points: Sequence[RooflinePoint], hw: Hardware, out: Path | str, level: str = "dram"
) -> None:
    """The measured ceilings with the kernels on them: one panel per thread count of `points`.

    Each ceiling is the NEON peak and the bandwidth of `level`; a point sits at its arithmetic
    intensity and achieved rate. The SVG is deterministic.
    """
    if not points:
        raise ValueError("no points to draw")
    threads = sorted({p.threads for p in points})
    ais = [2.0**k for k in range(-4, 8)]
    fig, axes = plt.subplots(1, len(threads), figsize=(5.0 * len(threads), 4.2), squeeze=False)
    for ax, n in zip(axes[0], threads, strict=True):
        ax.plot(
            ais,
            [attainable_gflops(ai, hw, n, level) for ai in ais],
            "-",
            color="0.3",
            label=f"{level.upper()} roofline (NEON peak)",
        )
        for point in (p for p in points if p.threads == n):
            ax.plot(point.ai, point.achieved_gflops, "o", label=point.name)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"{n} thread{'s' if n > 1 else ''}: peak {hw.peak_at(n):.0f} GFLOP/s")
        ax.set_xlabel("arithmetic intensity (FLOP/byte, modeled DRAM traffic)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right", fontsize=7)
    axes[0][0].set_ylabel("GFLOP/s")
    fig.tight_layout()
    _save(fig, out)


def _group_curves(summary: dict) -> dict[str, list[list[float]]]:
    groups: dict[str, list[list[float]]] = {}
    for run in summary["runs"].values():
        name = run["method"]
        if run.get("kind"):
            name += f" (baseline: {run['kind']})"
        if run.get("model"):
            name += f" ({run['model']})"
        if run["fixed"]:
            name += " " + ", ".join(
                f"{k}={str(v).lower()}" for k, v in sorted(run["fixed"].items())
            )
        groups.setdefault(name, []).append(
            [float("nan") if v is None else v / 1e6 for v in run["curve"]]
        )
    return groups


def search_curves(problem_key: str, out: Path | str, root: Path | None = None) -> None:
    """The best time so far against the number of trials, per method.

    A method with several runs is drawn as the median over its runs with the quartile band; a
    single run is a line. The dashed lines are the best known time and 1.05 times it, the line
    that trials-to-within-5% is scored against. Read from `summary.json`, so the figure shows
    what the analysis saw.
    """
    root = Path(root) if root is not None else paths.repo_root()
    pid = problem_id(PRIMARY[problem_key])
    path = root / "results" / "search" / pid / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path.name} is missing for {pid}: run `kf analyze --problem {problem_key}`"
        )
    summary = json.loads(path.read_text(encoding="utf-8"))
    best_ms = summary["best_known"]["median_ns"] / 1e6
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for name, curves in sorted(_group_curves(summary).items()):
        length = max(len(c) for c in curves)
        grid = np.full((len(curves), length), np.nan)
        for i, c in enumerate(curves):
            grid[i, : len(c)] = c
        x = np.arange(1, length + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns before a first value
            if len(curves) > 1:
                low, mid, high = np.nanpercentile(grid, [25, 50, 75], axis=0)
                ax.fill_between(x, low, high, alpha=0.2)
            else:
                mid = grid[0]
        ax.plot(x, mid, label=f"{name} ({len(curves)} run{'s' if len(curves) > 1 else ''})")
    ax.axhline(best_ms, linestyle="--", color="0.3", linewidth=0.8, label="best known")
    ax.axhline(1.05 * best_ms, linestyle=":", color="0.3", linewidth=0.8, label="1.05 x best known")
    ax.set_yscale("log")
    ax.set_xlabel("trials")
    ax.set_ylabel("best time so far (ms)")
    ax.set_title(pid)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out)
