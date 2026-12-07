"""The measured machine: peak FLOP rate and bandwidth per cache level, by thread count."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

LEVELS = ("l1", "l2", "dram")


def _interpolate(points: Mapping[int, float], x: float) -> float:
    """Piecewise-linear over the measured thread counts, clamped at both ends."""
    xs = sorted(points)
    if x <= xs[0]:
        return points[xs[0]]
    if x >= xs[-1]:
        return points[xs[-1]]
    for low, high in zip(xs, xs[1:], strict=False):
        if low <= x <= high:
            weight = (x - low) / (high - low)
            return points[low] + weight * (points[high] - points[low])
    raise AssertionError(f"{x} fell between no two measured points of {xs}")


@dataclass(frozen=True)
class MicroEfficiency:
    """How close a micro-kernel gets to the peak, by kernel name. Task 6 fills it."""

    by_kernel: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Hardware:
    peak_gflops: Mapping[int, float]
    bw_gbps: Mapping[str, Mapping[int, float]]
    l1d_bytes: int = 131072
    l2_bytes: int = 16777216
    line_bytes: int = 128

    def __post_init__(self) -> None:
        if not self.peak_gflops:
            raise ValueError("peak_gflops must hold at least one measured thread count")
        for level, series in self.bw_gbps.items():
            if not series:
                raise ValueError(f"bw_gbps[{level!r}] must hold at least one thread count")

    def peak_at(self, threads: int) -> float:
        return _interpolate(self.peak_gflops, threads)

    def bw_at(self, level: str, threads: int) -> float:
        if level not in self.bw_gbps:
            raise ValueError(f"unknown bandwidth level {level!r}; measured: {sorted(self.bw_gbps)}")
        return _interpolate(self.bw_gbps[level], threads)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Hardware:
        """Builds a Hardware from parsed JSON, whose mapping keys are strings."""
        extra = {k: int(data[k]) for k in ("l1d_bytes", "l2_bytes", "line_bytes") if k in data}
        return cls(
            peak_gflops={int(k): float(v) for k, v in data["peak_gflops"].items()},
            bw_gbps={
                level: {int(k): float(v) for k, v in series.items()}
                for level, series in data["bw_gbps"].items()
            },
            **extra,
        )
