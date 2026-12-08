"""Memory traffic and work of a GEMM schedule, mirroring what the generator emits.

The model follows the generated loop nest: one task per thread, each owning a block of C chosen
by the partition (rows or columns rounded up to whole micro-tiles), each packing its own A and B
blocks (rule R7). Block sizes are the effective ones the generator uses: mc and nc rounded down
to a multiple of mr and nr, at least one tile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from kernelforge.model.hardware import Hardware
from kernelforge.problems import GemmProblem
from kernelforge.schedule.types import GemmSchedule

FLOAT_BYTES = 4
# Part of a task's share of the L2 that a reused operand may occupy before it is evicted.
L2_FRACTION = 0.75
# L2 is shared by the cores of a cluster: at most four tasks split it.
L2_SHARERS = 4
GELU_FLOPS = 20


@dataclass(frozen=True)
class Traffic:
    flops: float
    dram_bytes: float
    l2_bytes: float
    pack_bytes: float
    imbalance: float
    compulsory_bytes: float
    exp_count: float = 0.0


def _ceil_div(x: int, y: int) -> int:
    return -(-x // y)


def _round_up(x: int, y: int) -> int:
    return _ceil_div(x, y) * y


def task_grid(partition: str, threads: int) -> tuple[int, int]:
    """The task grid (rows, columns): gr is the largest divisor of T with gr <= sqrt(T)."""
    if partition == "rows":
        return threads, 1
    if partition == "cols":
        return 1, threads
    rows = max(d for d in range(1, math.isqrt(threads) + 1) if threads % d == 0)
    return rows, threads // rows


def task_extents(s: GemmSchedule, p: GemmProblem) -> list[tuple[int, int]]:
    """The (rows, columns) of C that each task computes; (0, 0)-sized blocks are empty tasks."""
    grid_rows, grid_cols = task_grid(s.partition, s.threads)
    row_chunk = _round_up(_ceil_div(p.m, grid_rows), s.mr)
    col_chunk = _round_up(_ceil_div(p.n, grid_cols), s.nr)
    extents = []
    for t in range(s.threads):
        ti, tj = divmod(t, grid_cols)
        row0 = min(p.m, ti * row_chunk)
        col0 = min(p.n, tj * col_chunk)
        extents.append((min(p.m, row0 + row_chunk) - row0, min(p.n, col0 + col_chunk) - col0))
    return extents


def block_extents(s: GemmSchedule) -> tuple[int, int]:
    """The mc and nc the generator uses (ruling P14)."""
    return max(s.mr, s.mc - s.mc % s.mr), max(s.nr, s.nc - s.nc % s.nr)


@dataclass(frozen=True)
class _Task:
    flops: float
    dram: float
    l2: float
    pack: float
    exp: float


def _task(s: GemmSchedule, p: GemmProblem, hw: Hardware, mt: int, nt: int) -> _Task:
    mc, nc = block_extents(s)
    k = p.k
    trips = {"jc": _ceil_div(nt, nc), "pc": _ceil_div(k, s.kc), "ic": _ceil_div(mt, mc)}
    order = s.outer_order.split("_")
    cap = L2_FRACTION * hw.l2_bytes / min(s.threads, L2_SHARERS)

    a_blk = mc * s.kc * FLOAT_BYTES
    b_blk = s.kc * nc * FLOAT_BYTES
    c_blk = mc * nc * FLOAT_BYTES
    a_t = mt * k * FLOAT_BYTES
    b_t = k * nt * FLOAT_BYTES
    c_t = mt * nt * FLOAT_BYTES

    def reuses(block_bytes: int, irrelevant: str) -> bool:
        inner = order[order.index(irrelevant) + 1 :]
        footprint = block_bytes * math.prod(trips[loop] for loop in inner)
        return footprint <= cap

    dram_a = a_t if reuses(a_blk, "jc") else a_t * trips["jc"]
    dram_b = b_t if reuses(b_blk, "ic") else b_t * trips["ic"]
    dram_c = c_t if reuses(c_blk, "pc") else c_t * (2 * trips["pc"] - 1)
    dram = float(dram_a + dram_b + dram_c)

    flops = 2.0 * mt * nt * k
    exp = 0.0
    if p.epilogue != "none":
        dram += FLOAT_BYTES * nt  # the bias row
        flops += mt * nt
        if not s.fuse_epilogue:
            dram += 2 * c_t  # C is written, read back and written again
    if p.epilogue == "bias_gelu":
        flops += mt * nt * GELU_FLOPS
        exp = float(mt * nt)

    l2 = FLOAT_BYTES * mt * nt * k * (1 / s.nr + 1 / s.mr) + 8.0 * mt * nt * trips["pc"]

    def executions(loops: tuple[str, str]) -> int:
        innermost = max(order.index(loop) for loop in loops)
        return math.prod(trips[loop] for loop in order[: innermost + 1])

    pack = 2.0 * (
        (executions(("ic", "pc")) * a_blk if s.pack_a else 0)
        + (executions(("jc", "pc")) * b_blk if s.pack_b else 0)
    )
    return _Task(flops, dram, l2, pack, exp)


def gemm_traffic(s: GemmSchedule, p: GemmProblem, hw: Hardware) -> Traffic:
    """Work and bytes of schedule `s` on problem `p`, summed over its tasks."""
    cache: dict[tuple[int, int], _Task] = {}
    tasks = []
    for mt, nt in task_extents(s, p):
        if mt == 0 or nt == 0:
            tasks.append(_Task(0.0, 0.0, 0.0, 0.0, 0.0))
            continue
        if (mt, nt) not in cache:
            cache[(mt, nt)] = _task(s, p, hw, mt, nt)
        tasks.append(cache[(mt, nt)])
    total_flops = sum(t.flops for t in tasks)
    compulsory = FLOAT_BYTES * (p.m * p.k + p.k * p.n + p.m * p.n)
    if p.epilogue != "none":
        compulsory += FLOAT_BYTES * p.n
    return Traffic(
        flops=total_flops,
        dram_bytes=sum(t.dram for t in tasks),
        l2_bytes=sum(t.l2 for t in tasks),
        pack_bytes=sum(t.pack for t in tasks),
        imbalance=max(t.flops for t in tasks) / (total_flops / len(tasks)),
        compulsory_bytes=float(compulsory),
        exp_count=sum(t.exp for t in tasks),
    )
