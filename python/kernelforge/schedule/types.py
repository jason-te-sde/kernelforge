"""The schedule models. Every field is a closed set of values: the models are strict and frozen."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

OuterOrder = Literal["jc_pc_ic", "jc_ic_pc", "pc_jc_ic", "pc_ic_jc", "ic_jc_pc", "ic_pc_jc"]
InnerOrder = Literal["jr_ir", "ir_jr"]
Prefetch = Literal["off", "a", "b", "ab"]
GemmPartition = Literal["rows", "cols", "tiles2d"]
AttentionPartition = Literal["heads", "q_blocks", "heads_x_q_blocks"]
ExpImpl = Literal["libm", "neon_poly"]
MoePartition = Literal["by_expert", "by_tiles"]


class _Schedule(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class GemmSchedule(_Schedule):
    """A Goto-style GEMM: jc/pc/ic blocking around a jr/ir loop over an mr x nr micro-kernel.

    `outer_order` lists jc, pc and ic outermost first. `prefetch_distance` counts packed k steps
    ahead of the micro-kernel's current step.
    """

    kind: Literal["gemm"] = "gemm"
    mr: Literal[4, 8, 12, 16]
    nr: Literal[4, 8, 12, 16]
    kc: Literal[64, 128, 192, 256, 384, 512]
    mc: Literal[32, 64, 96, 128, 192, 256]
    nc: Literal[256, 512, 1024, 2048, 4096]
    outer_order: OuterOrder
    inner_order: InnerOrder
    pack_a: bool
    pack_b: bool
    k_unroll: Literal[1, 2, 4, 8]
    prefetch: Prefetch
    prefetch_distance: Literal[1, 2, 4]
    threads: Literal[1, 2, 4, 6, 8]
    partition: GemmPartition
    fuse_epilogue: bool


class AttentionSchedule(_Schedule):
    """Fused FlashAttention-style forward pass: Q in blocks of `br` rows against K and V in blocks
    of `bc` rows, with a running row maximum and sum, so the L x L score matrix is never stored.

    `mr` x `nr` is the register tile of the Q K^T and P V products. `partition` assigns work to the
    `threads` tasks: whole heads, the q blocks of each head, or every (head, q block) pair.
    """

    kind: Literal["attention"] = "attention"
    br: Literal[8, 16, 32, 64, 128]
    bc: Literal[16, 32, 64, 128, 256]
    mr: Literal[4, 8, 12, 16]
    nr: Literal[4, 8, 12, 16]
    exp_impl: ExpImpl
    k_unroll: Literal[1, 2, 4]
    kv_prefetch: bool
    threads: Literal[1, 2, 4, 6, 8]
    partition: AttentionPartition


class UnfusedAttentionSchedule(_Schedule):
    """The unfused baseline: one head at a time, S = Q K^T by a GEMM, a softmax pass over the
    rows of S, then O = P V by a GEMM. `gemm` gives both products their blocking and the number of
    tasks; its `fuse_epilogue` carries no meaning and is always true.
    """

    kind: Literal["attention_unfused"] = "attention_unfused"
    gemm: GemmSchedule

    @property
    def threads(self) -> int:
        return self.gemm.threads


class MoeSchedule(_Schedule):
    """A mixture-of-experts layer: gating with top-k, a counting-sort routing, two grouped GEMMs
    (X_e W1_e, GELU, H_e W2_e) and a combine that sums each token's k slots in slot order.

    `mr`, `nr`, `kc`, `mc`, `nc` and `k_unroll` are the GEMM parameters of both products; both
    operands are always packed, and an item is an mc x nc block of one expert's output with the K
    loop inside it. `partition` assigns work to the `threads` tasks: whole experts (expert e to
    task e mod threads) or the flat list of every (expert, m block, n block) item split into
    contiguous runs. `fuse_gating`: one pass per token computes the logits and the top-k softmax,
    instead of a pass that writes the logits and another that reads them back. `fuse_gelu`: the
    GELU runs in the epilogue of the first product, else as a pass of its own. `fuse_combine`: the
    second product's epilogue writes the weighted row straight to its slot row, else a pass scales
    and scatters it.
    """

    kind: Literal["moe"] = "moe"
    mr: Literal[4, 8, 12, 16]
    nr: Literal[4, 8, 12, 16]
    kc: Literal[64, 128, 192, 256, 384, 512]
    mc: Literal[32, 64, 96, 128, 192, 256]
    nc: Literal[256, 512, 1024, 2048, 4096]
    k_unroll: Literal[1, 2, 4, 8]
    threads: Literal[1, 2, 4, 6, 8]
    partition: MoePartition
    fuse_gating: bool
    fuse_gelu: bool
    fuse_combine: bool


Schedule = GemmSchedule | AttentionSchedule | UnfusedAttentionSchedule | MoeSchedule
