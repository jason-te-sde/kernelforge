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


MicroKey = tuple[int, int, int, bool, bool]
EXP_KERNELS = ("exp_libm", "exp_neon_poly")


@dataclass(frozen=True)
class MicroEfficiency:
    """How close each micro-kernel configuration gets to the single-thread peak.

    The key is (mr, nr, k_unroll, pack_a, pack_b); the value is the measured GFLOP/s of that
    configuration with kc = 256 and every operand resident in L1, divided by `peak_at(1)`.
    `exp` holds the measured nanoseconds per element of each exponential, keyed by kernel name
    (`exp_libm`, `exp_neon_poly`), when the exponential has been measured.
    """

    by_config: Mapping[MicroKey, float] = field(default_factory=dict)
    exp: Mapping[str, float] = field(default_factory=dict)

    def lookup(self, mr: int, nr: int, k_unroll: int, pack_a: bool, pack_b: bool) -> float:
        key = (mr, nr, k_unroll, bool(pack_a), bool(pack_b))
        if key not in self.by_config:
            raise ValueError(
                f"no micro-kernel timing for mr={mr} nr={nr} k_unroll={k_unroll} "
                f"pack_a={pack_a} pack_b={pack_b}"
            )
        return self.by_config[key]

    def exp_ns(self, impl: str) -> float:
        """Nanoseconds per exp, single thread and an array resident in L1, of `impl`: `libm` or
        `neon_poly` (the schedule's `exp_impl`; `exp_libm` and `exp_neon_poly` are accepted too).

        Raises ValueError when the measurement is missing: nothing falls back to a default.
        """
        name = impl if impl.startswith("exp_") else f"exp_{impl}"
        if name not in EXP_KERNELS:
            raise ValueError(f"unknown exp implementation {impl!r}: one of {sorted(EXP_KERNELS)}")
        if name not in self.exp:
            raise ValueError(
                f"microkernel.json has no 'exp' row {name!r}: run `kf exp-throughput` in a "
                "quiet measurement window to measure it"
            )
        value = self.exp[name]
        if not value > 0.0:
            raise ValueError(f"the measured {name} time must be positive, got {value}")
        return value

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], hw: Hardware) -> MicroEfficiency:
        """Reads the object that `kf-microkernel` prints, dividing by the one-thread peak.

        The `exp` key, merged in by `kf exp-throughput`, is read when present.
        """
        peak = hw.peak_at(1)
        table: dict[MicroKey, float] = {}
        for row in data["results"]:
            key = (
                int(row["mr"]),
                int(row["nr"]),
                int(row["k_unroll"]),
                bool(row["pack_a"]),
                bool(row["pack_b"]),
            )
            table[key] = float(row["gflops"]) / peak
        exp = {
            name: float(value)
            for name, value in data.get("exp", {}).get("ns_per_element", {}).items()
        }
        return cls(by_config=table, exp=exp)
