"""Memory traffic and work of an attention schedule, mirroring what the generators emit.

Fused: the task of each (head, q block) unit walks the key/value blocks the causal mask leaves,
so its work is the number of score entries of the blocks it touches; the partition decides which
tasks get which units, and the imbalance is the busiest task over the mean. Unfused: two GEMMs per
head, whose imbalance the GEMM model gives, and the head's L x L scores written and read back.
"""

from __future__ import annotations

from kernelforge.model.hardware import Hardware
from kernelforge.model.traffic_gemm import (
    FLOAT_BYTES,
    L2_FRACTION,
    L2_SHARERS,
    Traffic,
    gemm_traffic,
)
from kernelforge.problems import AttentionProblem, GemmProblem
from kernelforge.schedule.types import AttentionSchedule, UnfusedAttentionSchedule


def _ceil_div(x: int, y: int) -> int:
    return -(-x // y)


# The work of a head depends on four numbers and the search asks for it thousands of times.
_UNIT_WORK: dict[tuple[int, int, int, bool], tuple[int, ...]] = {}


def _unit_work(br: int, bc: int, length: int, causal: bool) -> tuple[int, ...]:
    """Per q block of a head: the score entries computed (whole blocks, masked or not)."""
    key = (br, bc, length, causal)
    if key in _UNIT_WORK:
        return _UNIT_WORK[key]
    work = []
    for qb in range(_ceil_div(length, br)):
        i0 = qb * br
        rows = min(br, length - i0)
        kv_end = min(length, i0 + rows) if causal else length
        columns = sum(min(bc, length - j0) for j0 in range(0, kv_end, bc))
        work.append(rows * columns)
    _UNIT_WORK[key] = tuple(work)
    return _UNIT_WORK[key]


def _task_units(s: AttentionSchedule, heads: int, q_blocks: int) -> list[list[tuple[int, int]]]:
    """The (head, q block) units of each task, as the generated kernel assigns them."""
    tasks: list[list[tuple[int, int]]] = [[] for _ in range(s.threads)]
    if s.partition == "heads":
        for h in range(heads):
            tasks[h % s.threads] += [(h, qb) for qb in range(q_blocks)]
    elif s.partition == "q_blocks":
        chunk = _ceil_div(q_blocks, s.threads)
        for t in range(s.threads):
            first = min(q_blocks, t * chunk)
            last = min(q_blocks, first + chunk)
            tasks[t] = [(h, qb) for h in range(heads) for qb in range(first, last)]
    else:
        total = heads * q_blocks
        chunk = _ceil_div(total, s.threads)
        for t in range(s.threads):
            first = min(total, t * chunk)
            last = min(total, first + chunk)
            tasks[t] = [(u // q_blocks, u % q_blocks) for u in range(first, last)]
    return tasks


def _fused(s: AttentionSchedule, p: AttentionProblem, hw: Hardware) -> Traffic:
    work = _unit_work(s.br, s.bc, p.seq_len, p.causal)
    tasks = _task_units(s, p.heads, len(work))
    weights = [sum(work[qb] for _, qb in units) for units in tasks]
    imbalance = max(weights) / (sum(weights) / len(weights))

    d = p.head_dim
    flops = 4.0 * p.heads * p.seq_len**2 * d
    exp_count = float(p.heads * p.seq_len**2)
    if p.causal:
        flops /= 2
        exp_count /= 2

    cap = L2_FRACTION * hw.l2_bytes / min(s.threads, L2_SHARERS)
    kv_bytes = 2 * p.seq_len * d * FLOAT_BYTES
    kv_reads = 1 if kv_bytes <= cap else _ceil_div(p.seq_len, s.br)
    qo_bytes = 2 * p.seq_len * d * FLOAT_BYTES
    dram = p.heads * (qo_bytes + kv_reads * kv_bytes)

    # Every q block reads the K and V rows it touches into L1 and packs them (read and write).
    kv_columns = 0
    pair_rows = 0
    for qb, entries in enumerate(work):
        rows = min(s.br, p.seq_len - qb * s.br)
        kv_columns += entries // rows
        pair_rows += rows
    kv_block_bytes = 2 * kv_columns * d * FLOAT_BYTES * p.heads
    return Traffic(
        flops=flops,
        dram_bytes=float(dram),
        l2_bytes=float(kv_block_bytes + pair_rows * d * FLOAT_BYTES * p.heads),
        pack_bytes=2.0 * kv_block_bytes,
        imbalance=imbalance,
        compulsory_bytes=float(2 * qo_bytes * p.heads),
        exp_count=exp_count,
    )


def _unfused(s: UnfusedAttentionSchedule, p: AttentionProblem, hw: Hardware) -> Traffic:
    length, d = p.seq_len, p.head_dim
    scores = gemm_traffic(
        s.gemm.model_copy(update={"pack_a": True, "pack_b": True}),
        GemmProblem(length, length, d, "none"),
        hw,
    )
    output = gemm_traffic(s.gemm, GemmProblem(length, d, length, "none"), hw)
    # Per head each product's busiest task over its mean task, weighted by its work.
    busiest = scores.flops * scores.imbalance + output.flops * output.imbalance
    imbalance = busiest / (scores.flops + output.flops)
    exp_count = float(p.heads * length * length)
    if p.causal:
        exp_count /= 2  # the softmax pass skips masked scores, the products do not skip anything
    qkvo = 4 * length * d * FLOAT_BYTES
    score_matrix = 2 * length * length * FLOAT_BYTES  # written by S = Q K^T, read by P V
    return Traffic(
        flops=p.heads * (scores.flops + output.flops),
        dram_bytes=float(p.heads * (qkvo + score_matrix)),
        l2_bytes=p.heads * (scores.l2_bytes + output.l2_bytes),
        pack_bytes=p.heads * (scores.pack_bytes + output.pack_bytes),
        imbalance=imbalance,
        compulsory_bytes=float(p.heads * qkvo),
        exp_count=exp_count,
    )


def traffic_attention(
    s: AttentionSchedule | UnfusedAttentionSchedule, p: AttentionProblem, hw: Hardware
) -> Traffic:
    """Work and bytes of attention schedule `s` on problem `p`, summed over its tasks.

    FLOPs are 4 h L^2 d, halved under a causal mask for the fused kind (it skips masked blocks);
    the unfused products are computed in full. The exponentials count separately, in `exp_count`.
    """
    if not isinstance(p, AttentionProblem):
        raise TypeError(f"traffic_attention needs an AttentionProblem, got {type(p).__name__}")
    if isinstance(s, AttentionSchedule):
        return _fused(s, p, hw)
    if isinstance(s, UnfusedAttentionSchedule):
        return _unfused(s, p, hw)
    raise TypeError(f"not an attention schedule: {type(s).__name__}")
