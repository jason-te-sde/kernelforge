"""The schedule models. Every field is a closed set of values: the models are strict and frozen."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

OuterOrder = Literal["jc_pc_ic", "jc_ic_pc", "pc_jc_ic", "pc_ic_jc", "ic_jc_pc", "ic_pc_jc"]
InnerOrder = Literal["jr_ir", "ir_jr"]
Prefetch = Literal["off", "a", "b", "ab"]
GemmPartition = Literal["rows", "cols", "tiles2d"]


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


Schedule = GemmSchedule
