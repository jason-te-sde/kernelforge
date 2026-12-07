"""The roofline model over a measured Hardware."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from kernelforge.model.hardware import Hardware


def attainable_gflops(ai: float, hw: Hardware, threads: int, level: str = "dram") -> float:
    """min(compute peak, arithmetic intensity x bandwidth of `level`), in GFLOP/s."""
    return min(hw.peak_at(threads), ai * hw.bw_at(level, threads))


def bound_of(ai: float, hw: Hardware, threads: int) -> Literal["compute", "bandwidth"]:
    """`compute` when the DRAM bandwidth ceiling is at or above the compute peak."""
    if ai * hw.bw_at("dram", threads) >= hw.peak_at(threads):
        return "compute"
    return "bandwidth"


@dataclass(frozen=True)
class RooflinePoint:
    name: str
    ai: float
    achieved_gflops: float
    threads: int

    def pct_of_peak(self, hw: Hardware) -> float:
        """Achieved rate as a percentage (0-100) of the compute peak at this thread count."""
        return 100.0 * self.achieved_gflops / hw.peak_at(self.threads)

    def pct_of_attainable(self, hw: Hardware) -> float:
        """Achieved rate as a percentage (0-100) of the DRAM-level roofline at this AI."""
        return 100.0 * self.achieved_gflops / attainable_gflops(self.ai, hw, self.threads)
