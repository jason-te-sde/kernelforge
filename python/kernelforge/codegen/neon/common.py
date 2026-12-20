"""Pieces shared by the NEON emitters: the file banner, the ABI exports and text helpers."""

from __future__ import annotations

import textwrap

# Bump a kind's entry only when the semantics of what that kind's generator emits change: a
# measurement is keyed by it, so a bump invalidates that kind's measurements and no other's.
GENERATOR_VERSIONS: dict[str, str] = {
    "gemm": "1",
    "attention": "1",
    "attention_unfused": "1",
    "moe": "1",
}

# The prefetch parameter as the kernel headers take it: bit 0 prefetches A, bit 1 prefetches B.
PREFETCH_BITS = {"off": 0, "a": 1, "b": 2, "ab": 3}

# Flaws a generated driver can carry. Those that live in a header are switched on by the compiler
# flag alone; the generator emits the other two itself (see gemm.py).
KNOWN_FLAWS = (
    "gemm_drop_k_tail",
    "gemm_edge_tile_skip",
    "pack_b_stride_slip",
    "partition_overlap",
    "gelu_wrong_constant",
    "softmax_no_rescale",
    "causal_off_by_one",
    "moe_drop_overflow_tokens",
    "topk_unstable_tie",
)


def check_flaw(flaw: str | None) -> None:
    if flaw is not None and flaw not in KNOWN_FLAWS:
        raise ValueError(f"unknown flaw {flaw!r}: expected one of {', '.join(KNOWN_FLAWS)}")


def check_kind_flaw(flaw: str | None, applicable: tuple[str, ...], kind: str) -> None:
    """Rejects an unknown flaw, and a known one that `kind`'s kernel does not contain: it would
    leave the kernel correct under a banner that says it is wrong."""
    check_flaw(flaw)
    if flaw is not None and flaw not in applicable:
        raise ValueError(
            f"flaw {flaw!r} is not in a {kind} kernel: expected one of {', '.join(applicable)}"
        )


def block(text: str) -> str:
    """A static piece of emitted code: dedented, with the surrounding blank lines removed."""
    return textwrap.dedent(text).strip("\n")


def indent(text: str, levels: int) -> str:
    """`text` indented by two spaces per level; blank lines stay empty."""
    pad = "  " * levels
    return "\n".join(pad + line if line else line for line in text.split("\n"))


def info_block(op: str, schedule_hash: str, generator_version: str) -> str:
    """The kf_kernel_info_v1 export: the schedule hash and generator version a result is keyed by."""
    return block(
        f"""
        const kf_kernel_info kInfo = {{
            KF_ABI_VERSION,
            {op},
            "{schedule_hash}",
            "{generator_version}",
        }};
        """
    )


def exports(workspace_bytes: str, reads_args: bool = True) -> str:
    """The two exports every kernel has besides the entry point; `workspace_bytes` is the C++
    expression of the workspace size, which reads `args` (the problem's shape) when `reads_args`."""
    parameter = "const kf_args* args" if reads_args else "const kf_args*"
    signature = f'extern "C" int64_t kf_workspace_bytes_v1({parameter})'
    one_line = f"{signature} {{ return {workspace_bytes}; }}"
    # clang-format keeps a short body on the signature's line and breaks a long one.
    workspace = (
        one_line if len(one_line) <= 100 else f"{signature} {{\n  return {workspace_bytes};\n}}"
    )
    return (
        'extern "C" const kf_kernel_info* kf_kernel_info_v1(void) { return &kInfo; }\n\n'
        + workspace
    )


EXPORTS = exports("kWorkspaceBytes", reads_args=False)
