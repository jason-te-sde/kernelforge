"""Turns a validated schedule into the C++ source of a kernel."""

from __future__ import annotations

from kernelforge.codegen.neon.attention import generate_attention
from kernelforge.codegen.neon.attention_unfused import generate_attention_unfused
from kernelforge.codegen.neon.common import GENERATOR_VERSIONS, KNOWN_FLAWS, check_flaw
from kernelforge.codegen.neon.gemm import generate_gemm
from kernelforge.codegen.neon.moe import generate_moe
from kernelforge.schedule.validate import ValidatedSchedule


def generate(vs: ValidatedSchedule, flaw: str | None = None) -> str:
    """The source of the kernel for `vs`, optionally with a deliberate flaw (see KNOWN_FLAWS)."""
    check_flaw(flaw)
    kind = vs.schedule.kind
    if kind == "gemm":
        return generate_gemm(vs, flaw)
    if kind == "attention":
        return generate_attention(vs, flaw)
    if kind == "attention_unfused":
        return generate_attention_unfused(vs, flaw)
    if kind == "moe":
        return generate_moe(vs, flaw)
    raise ValueError(f"no generator for kind {kind!r}")


__all__ = ["GENERATOR_VERSIONS", "KNOWN_FLAWS", "generate"]
