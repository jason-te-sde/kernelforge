"""The cost model: predicted seconds of a schedule from its traffic, the measured ceilings and the
measured micro-kernel efficiencies, plus a two-coefficient refit on observed times.

The model reads only what changes bytes or FLOPs. It ignores `prefetch`, `prefetch_distance` and
`inner_order` (rule R15), so schedules differing only in those predict equal times and the search
breaks the tie by schedule hash.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from kernelforge.model.hardware import Hardware, MicroEfficiency
from kernelforge.model.traffic_attention import traffic_attention
from kernelforge.model.traffic_gemm import Traffic, gemm_traffic
from kernelforge.model.traffic_moe import traffic_moe
from kernelforge.problems import AttentionProblem, GemmProblem, MoeProblem
from kernelforge.schedule.types import (
    AttentionSchedule,
    GemmSchedule,
    MoeSchedule,
    UnfusedAttentionSchedule,
)
from kernelforge.schedule.validate import ValidatedSchedule

COEFF_BOUNDS = (0.1, 10.0)
LOG_BOUNDS = (math.log(COEFF_BOUNDS[0]), math.log(COEFF_BOUNDS[1]))
MIN_OBSERVATIONS = 3


@dataclass(frozen=True)
class Coeffs:
    """Multipliers on the compute rate and on every bandwidth; 1.0 trusts the measured ceilings."""

    compute: float = 1.0
    bandwidth: float = 1.0


@dataclass(frozen=True)
class Prediction:
    seconds: float
    bound: Literal["compute", "dram", "l2"]
    traffic: Traffic


def terms(
    vs: ValidatedSchedule,
    hw: Hardware,
    eff: MicroEfficiency,
    expert_counts: Sequence[int] | None = None,
) -> tuple[float, float, float, Traffic]:
    """(t_compute, t_dram, t_l2, traffic) at unit coefficients."""
    s, p = vs.schedule, vs.problem
    if isinstance(s, GemmSchedule) and isinstance(p, GemmProblem):
        traffic = gemm_traffic(s, p, hw)
        efficiency = eff.lookup(s.mr, s.nr, s.k_unroll, s.pack_a, s.pack_b)
        threads = s.threads
        exp_ns = 0.0
    elif isinstance(s, AttentionSchedule) and isinstance(p, AttentionProblem):
        traffic = traffic_attention(s, p, hw)
        efficiency = eff.lookup(s.mr, s.nr, s.k_unroll, False, True)  # Q raw, packed K and V
        threads = s.threads
        exp_ns = eff.exp_ns(s.exp_impl)
    elif isinstance(s, UnfusedAttentionSchedule) and isinstance(p, AttentionProblem):
        traffic = traffic_attention(s, p, hw)
        g = s.gemm
        efficiency = eff.lookup(g.mr, g.nr, g.k_unroll, g.pack_a, g.pack_b)
        threads = s.threads
        exp_ns = eff.exp_ns("libm")
    elif isinstance(s, MoeSchedule) and isinstance(p, MoeProblem):
        if expert_counts is None:
            raise ValueError(
                "a MoE schedule needs expert_counts: the tokens each expert receives, from "
                "kernelforge.evaluator.routing.moe_expert_counts"
            )
        traffic = traffic_moe(s, p, hw, expert_counts)
        efficiency = eff.lookup(s.mr, s.nr, s.k_unroll, True, True)
        threads = s.threads
        exp_ns = 0.0
    else:
        raise ValueError(f"no cost model for a {s.kind!r} schedule yet")
    t_compute = traffic.flops / (hw.peak_at(threads) * 1e9 * efficiency)
    t_compute += traffic.exp_count * exp_ns * 1e-9 / threads
    t_dram = traffic.dram_bytes / (hw.bw_at("dram", threads) * 1e9)
    t_l2 = (traffic.l2_bytes + traffic.pack_bytes) / (hw.bw_at("l2", threads) * 1e9)
    return t_compute, t_dram, t_l2, traffic


def predict(
    vs: ValidatedSchedule,
    hw: Hardware,
    eff: MicroEfficiency,
    coeffs: Coeffs = Coeffs(),  # noqa: B008 - frozen, so a shared default is safe
    expert_counts: Sequence[int] | None = None,
) -> Prediction:
    """seconds = imbalance * max(t_compute, t_dram, t_l2), each term scaled by its coefficient."""
    t_compute, t_dram, t_l2, traffic = terms(vs, hw, eff, expert_counts)
    scaled = {
        "compute": t_compute / coeffs.compute,
        "dram": t_dram / coeffs.bandwidth,
        "l2": t_l2 / coeffs.bandwidth,
    }
    bound = max(scaled, key=lambda name: scaled[name])  # ties go to the first: compute, dram, l2
    return Prediction(traffic.imbalance * scaled[bound], bound, traffic)  # type: ignore[arg-type]


def refit(
    observations: Sequence[tuple[ValidatedSchedule, float]],
    hw: Hardware,
    eff: MicroEfficiency,
    expert_counts: Sequence[int] | None = None,
) -> Coeffs:
    """Coefficients minimising the squared log error against measured seconds.

    Deterministic: L-BFGS-B from (0, 0) over (log compute, log bandwidth), each in [log 0.1,
    log 10]. With fewer than three observations the answer is the default.
    """
    if len(observations) < MIN_OBSERVATIONS:
        return Coeffs()
    rows = []
    for vs, seconds in observations:
        if not seconds > 0.0:
            raise ValueError(f"measured time must be positive, got {seconds}")
        t_compute, t_dram, t_l2, traffic = terms(vs, hw, eff, expert_counts)
        rows.append((math.log(seconds), t_compute, t_dram, t_l2, traffic.imbalance))
    log_meas = np.array([r[0] for r in rows])
    tc = np.array([r[1] for r in rows])
    td = np.array([r[2] for r in rows])
    tl = np.array([r[3] for r in rows])
    imbalance = np.array([r[4] for r in rows])

    def loss(x: np.ndarray) -> float:
        c1, c2 = math.exp(x[0]), math.exp(x[1])
        pred = imbalance * np.maximum(tc / c1, np.maximum(td, tl) / c2)
        return float(np.sum((log_meas - np.log(pred)) ** 2))

    result = minimize(
        loss,
        x0=np.zeros(2),
        method="L-BFGS-B",
        bounds=[LOG_BOUNDS, LOG_BOUNDS],
        options={"ftol": 1e-15, "gtol": 1e-10},
    )
    low, high = COEFF_BOUNDS
    return Coeffs(
        min(high, max(low, math.exp(result.x[0]))), min(high, max(low, math.exp(result.x[1])))
    )
