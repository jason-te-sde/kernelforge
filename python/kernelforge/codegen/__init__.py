"""Turns a validated schedule into the C++ source of a kernel."""

from __future__ import annotations

from kernelforge.codegen.neon.common import GENERATOR_VERSIONS, KNOWN_FLAWS, check_flaw
from kernelforge.codegen.neon.gemm import generate_gemm
from kernelforge.schedule.validate import ValidatedSchedule


def generate(vs: ValidatedSchedule, flaw: str | None = None) -> str:
    """The source of the kernel for `vs`, optionally with a deliberate flaw (see KNOWN_FLAWS)."""
    check_flaw(flaw)
    kind = vs.schedule.kind
    if kind == "gemm":
        return generate_gemm(vs, flaw)
    raise ValueError(f"no generator for kind {kind!r}")


__all__ = ["GENERATOR_VERSIONS", "KNOWN_FLAWS", "generate"]
