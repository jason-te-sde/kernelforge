"""Plots. This module holds the roofline ceilings; other figures are added by later tasks."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kernelforge.model.hardware import Hardware  # noqa: E402
from kernelforge.model.roofline import attainable_gflops  # noqa: E402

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
