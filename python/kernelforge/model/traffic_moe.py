"""Memory traffic and work of a MoE schedule, mirroring what the generator emits.

Each expert's two products are GEMMs with M equal to the number of tokens it received, so their
traffic is `gemm_traffic` of a one-task schedule with the same blocking: packed A and B, and an
item loop with the K loop innermost (`ic_jc_pc`). Around them the model adds what the kernel
moves on top of the products:

- gating reads X once: T d floats;
- every (token, slot) entry's result goes through the slot buffer, written and read back:
  2 T k d floats, the combine of the second product;
- without `fuse_gelu`, H makes a round trip through its own pass: 2 T k d_ff floats;
- without `fuse_combine`, Y makes a round trip through its own pass: 2 T k d floats.

The gather of X rows into expert order, the routing arrays, the logits of an unfused gating and
the write of y are small against the weights and are not modelled. Nor is the L2 share each task
has when several run at once: the products are modelled one task at a time.

The imbalance follows the partition. Each product is a phase between two barriers, so the time is
the busiest task's work in the first plus in the second: `by_expert` gives expert e to task
e mod T, `by_tiles` gives each task a contiguous run of the (expert, m block, n block) items.
"""

from __future__ import annotations

from collections.abc import Sequence

from kernelforge.model.hardware import Hardware
from kernelforge.model.traffic_gemm import (
    FLOAT_BYTES,
    GELU_FLOPS,
    Traffic,
    block_extents,
    gemm_traffic,
)
from kernelforge.problems import GemmProblem, MoeProblem
from kernelforge.schedule.types import GemmSchedule, MoeSchedule


def _ceil_div(x: int, y: int) -> int:
    return -(-x // y)


def _product_schedule(s: MoeSchedule) -> GemmSchedule:
    """The one-task GEMM schedule with the blocking of `s`'s products."""
    return GemmSchedule(
        mr=s.mr,
        nr=s.nr,
        kc=s.kc,
        mc=s.mc,
        nc=s.nc,
        outer_order="ic_jc_pc",
        inner_order="jr_ir",
        pack_a=True,
        pack_b=True,
        k_unroll=s.k_unroll,
        prefetch="off",
        prefetch_distance=1,
        threads=1,
        partition="rows",
        fuse_epilogue=False,
    )


def _phase_loads(
    s: MoeSchedule, counts: Sequence[int], n: int, k_dim: int, mc: int, nc: int
) -> list[float]:
    """The FLOPs each task computes in one product (output columns n, inner dimension k_dim)."""
    loads = [0.0] * s.threads
    if s.partition == "by_expert":
        for expert, count in enumerate(counts):
            loads[expert % s.threads] += 2.0 * count * n * k_dim
        return loads
    items: list[float] = []
    for count in counts:
        for ic in range(0, count, mc):
            rows = min(mc, count - ic)
            for jc in range(0, n, nc):
                items.append(2.0 * rows * min(nc, n - jc) * k_dim)
    chunk = _ceil_div(len(items), s.threads) if items else 0
    for task in range(s.threads):
        loads[task] = sum(items[task * chunk : (task + 1) * chunk])
    return loads


def traffic_moe(
    s: MoeSchedule, p: MoeProblem, hw: Hardware, expert_counts: Sequence[int]
) -> Traffic:
    """Work and bytes of MoE schedule `s` on problem `p` when expert e receives
    `expert_counts[e]` of the T k (token, slot) entries."""
    if not isinstance(p, MoeProblem):
        raise TypeError(f"traffic_moe needs a MoeProblem, got {type(p).__name__}")
    if len(expert_counts) != p.experts:
        raise ValueError(
            f"expert_counts must hold one count per expert ({p.experts}), got {len(expert_counts)}"
        )
    if any(c < 0 for c in expert_counts):
        raise ValueError(f"expert_counts has a negative entry: {list(expert_counts)}")
    entries = p.tokens * p.top_k
    if sum(expert_counts) != entries:
        raise ValueError(
            f"expert_counts must sum to tokens * top_k = {entries}, got {sum(expert_counts)}"
        )
    d, f = p.d_model, p.d_ff

    gemm = _product_schedule(s)
    mc, nc = block_extents(gemm)
    one: dict[int, tuple[Traffic, Traffic]] = {}
    flops = dram = l2 = pack = 0.0
    for count in expert_counts:
        if count == 0:
            continue
        if count not in one:
            one[count] = (
                gemm_traffic(gemm, GemmProblem(count, f, d, "none"), hw),
                gemm_traffic(gemm, GemmProblem(count, d, f, "none"), hw),
            )
        for part in one[count]:
            flops += part.flops
            dram += part.dram_bytes
            l2 += part.l2_bytes
            pack += part.pack_bytes

    flops += 2.0 * p.tokens * d * p.experts  # gating
    flops += entries * f * GELU_FLOPS
    dram += FLOAT_BYTES * p.tokens * d  # gating reads X once
    dram += 2 * FLOAT_BYTES * entries * d  # the slot rows are written and read back
    if not s.fuse_gelu:
        dram += 2 * FLOAT_BYTES * entries * f
    if not s.fuse_combine:
        dram += 2 * FLOAT_BYTES * entries * d

    first = _phase_loads(s, expert_counts, f, d, mc, nc)
    second = _phase_loads(s, expert_counts, d, f, mc, nc)
    product_flops = sum(first) + sum(second)
    imbalance = (max(first) + max(second)) / (product_flops / s.threads)

    non_empty = sum(1 for c in expert_counts if c > 0)
    compulsory = FLOAT_BYTES * (2 * p.tokens * d + non_empty * 2 * d * f)
    return Traffic(
        flops=flops,
        dram_bytes=dram,
        l2_bytes=l2,
        pack_bytes=pack,
        imbalance=imbalance,
        compulsory_bytes=float(compulsory),
        exp_count=float(entries * f),
    )
