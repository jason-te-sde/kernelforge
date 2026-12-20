"""Emits the translation unit of a GEMM schedule.

The unit follows the Goto algorithm. Each of T = `threads` tasks owns a block of C (rows, columns
or a grid of tiles) and runs the three cache-blocking loops (jc over N, pc over K, ic over M) in
the schedule's order around a jr/ir loop over the mr x nr micro-kernel. Each task packs its own A
and B blocks into a private slice of the workspace (rule R7). B is packed immediately inside the
inner-most of {jc, pc} and A immediately inside the inner-most of {ic, pc}, so every loop order
packs a block exactly when both of its coordinates are known.

Everything that varies with the schedule is a constant in the parameter block or a few lines
chosen here (a packed or an unpacked operand, fused or separate epilogue), so the emitted code
reads as straight C++ with no template or macro tricks.
"""

from __future__ import annotations

import math

from kernelforge.codegen.neon.common import (
    EXPORTS,
    GENERATOR_VERSIONS,
    PREFETCH_BITS,
    block,
    check_flaw,
    indent,
    info_block,
)
from kernelforge.schedule.types import GemmSchedule
from kernelforge.schedule.validate import ValidatedSchedule

LOOP_HEADERS = {
    "jc": block(
        """
        for (int64_t jc = blk.col0; jc < blk.col1; jc += kNc) {
          const int64_t nc = std::min(kNc, blk.col1 - jc);
        """
    ),
    "ic": block(
        """
        for (int64_t ic = blk.row0; ic < blk.row1; ic += kMc) {
          const int64_t mc = std::min(kMc, blk.row1 - ic);
        """
    ),
}

PC_HEADER = block(
    """
    for (int64_t pc = 0; pc < g.k; pc += kKc) {
      const int64_t kc = std::min(kKc, g.k - pc);
      const bool first = pc == 0;
      const bool last = pc + kc == g.k;
    """
)

# The flaw: the last partial kc block skips its final k step. Full blocks are untouched.
PC_HEADER_DROP_K_TAIL = block(
    """
    for (int64_t pc = 0; pc < g.k; pc += kKc) {
      const int64_t kc_block = std::min(kKc, g.k - pc);
      // Flaw gemm_drop_k_tail: the last partial block loses its final k step.
      const int64_t kc = kc_block < kKc ? kc_block - 1 : kc_block;
      const bool first = pc == 0;
      const bool last = pc + kc_block == g.k;
    """
)

PACK_A = "k::pack_a<kMr>(mc, kc, g.a + ic * g.k + pc, g.k, a_blk);"
PACK_B = "k::pack_b<kNr>(kc, nc, g.b + pc * g.n + jc, g.n, b_blk);"
# S = Q K^T reads B = K^T from K as stored: bt is the n x k matrix with leading dimension k.
PACK_B_TRANSPOSED = "k::pack_b_transposed<kNr>(kc, nc, g.b + jc * g.k + pc, g.k, b_blk);"
RAW_A = "const float* a_blk = g.a + ic * g.k + pc;"
RAW_B = "const float* b_blk = g.b + pc * g.n + jc;"


def grid(partition: str, threads: int) -> tuple[int, int]:
    """The task grid (rows, columns): gr is the largest divisor of T with gr <= sqrt(T)."""
    if partition == "rows":
        return threads, 1
    if partition == "cols":
        return 1, threads
    rows = max(d for d in range(1, math.isqrt(threads) + 1) if threads % d == 0)
    return rows, threads // rows


def _bool(value: bool) -> str:
    return "true" if value else "false"


def _includes() -> str:
    return block(
        """
        #include <algorithm>
        #include <cstdint>

        #pragma GCC visibility push(default)
        #include "kf/abi.h"
        #pragma GCC visibility pop

        #include "kf/kernels/edge.h"
        #include "kf/kernels/epilogue.h"
        #include "kf/kernels/gemm_micro.h"
        #include "kf/kernels/pack.h"
        """
    )


def block_extents(s: GemmSchedule) -> tuple[int, int]:
    """The mc and nc the kernel uses: rounded down to a multiple of mr and nr (at least one tile),
    so that a partial tile only occurs at the edge of the matrix, never inside a block."""
    return max(s.mr, s.mc - s.mc % s.mr), max(s.nr, s.nc - s.nc % s.nr)


def _parameters(s: GemmSchedule) -> str:
    rows, cols = grid(s.partition, s.threads)
    mc_eff, nc_eff = block_extents(s)
    a_bytes = "round_up(round_up(kMc, kMr) * kKc * kFloat, kAlign)" if s.pack_a else "0"
    b_bytes = "round_up(kKc * round_up(kNc, kNr) * kFloat, kAlign)" if s.pack_b else "0"
    float_size = (
        "constexpr int64_t kFloat = sizeof(float);\n        " if s.pack_a or s.pack_b else ""
    )
    return block(
        f"""
        constexpr int kMr = {s.mr};
        constexpr int kNr = {s.nr};
        constexpr int kKu = {s.k_unroll};
        constexpr int kPf = {PREFETCH_BITS[s.prefetch]};
        constexpr int64_t kPfDistance = {s.prefetch_distance};
        constexpr int64_t kKc = {s.kc};
        constexpr int64_t kMc = {mc_eff};
        constexpr int64_t kNc = {nc_eff};
        constexpr int64_t kThreads = {s.threads};
        constexpr int64_t kGridRows = {rows};
        constexpr int64_t kGridCols = {cols};
        constexpr bool kPackA = {_bool(s.pack_a)};
        constexpr bool kPackB = {_bool(s.pack_b)};

        {float_size}constexpr int64_t kAlign = 128;

        constexpr int64_t ceil_div(int64_t x, int64_t y) {{ return (x + y - 1) / y; }}
        constexpr int64_t round_up(int64_t x, int64_t y) {{ return ceil_div(x, y) * y; }}

        // Each task packs into its own slice of the workspace: its A block, then its B block.
        constexpr int64_t kABytes = {a_bytes};
        constexpr int64_t kBBytes = {b_bytes};
        constexpr int64_t kTaskBytes = kABytes + kBBytes;
        constexpr int64_t kWorkspaceBytes = kTaskBytes == 0 ? 0 : kThreads * kTaskBytes + kAlign;
        """
    )


def schedule_comment(s: GemmSchedule) -> str:
    lines = [
        f"mr={s.mr} nr={s.nr} k_unroll={s.k_unroll} prefetch={s.prefetch}"
        f" distance={s.prefetch_distance}",
        f"kc={s.kc} mc={block_extents(s)[0]} nc={block_extents(s)[1]} outer={s.outer_order} inner={s.inner_order}",
        f"pack_a={_bool(s.pack_a)} pack_b={_bool(s.pack_b)} threads={s.threads}"
        f" partition={s.partition} fuse_epilogue={_bool(s.fuse_epilogue)}",
    ]
    return "\n".join("//   " + line for line in lines)


def _task_block(flaw: str | None) -> str:
    if flaw == "partition_overlap":
        end = block(
            """
            // Flaw partition_overlap: a task also computes the first panel of its neighbour.
            const int64_t overlap = ti + 1 < kGridRows ? kMr : 0;
            return {row0, std::min(m, row0 + row_chunk + overlap), col0, std::min(n, col0 + col_chunk)};
            """
        )
    else:
        end = block(
            """
            return {row0, std::min(m, row0 + row_chunk), col0, std::min(n, col0 + col_chunk)};
            """
        )
    head = block(
        """
        struct Block {
          int64_t row0, row1, col0, col1;
        };

        // The part of C that task t computes: an empty block when there is no work for it.
        Block task_block(int64_t m, int64_t n, int64_t t) noexcept {
          const int64_t ti = t / kGridCols;
          const int64_t tj = t % kGridCols;
          const int64_t row_chunk = round_up(ceil_div(m, kGridRows), kMr);
          const int64_t col_chunk = round_up(ceil_div(n, kGridCols), kNr);
          const int64_t row0 = std::min(m, ti * row_chunk);
          const int64_t col0 = std::min(n, tj * col_chunk);
        """
    )
    return head + "\n" + indent(end, 1) + "\n}"


def _kernels(s: GemmSchedule) -> str:
    out = [
        block(
            """
            namespace k = kf::k;

            // Applies the problem's epilogue to the m x n tile of C at column `col`.
            void apply_epilogue(const kf_gemm_args& g, float* c, int64_t col, int64_t m, int64_t n) noexcept {
              switch (g.epilogue) {
                case KF_EPI_NONE:
                  break;
                case KF_EPI_BIAS:
                  for (int64_t i = 0; i < m; ++i) {
                    k::epilogue_row<KF_EPI_BIAS>(c + i * g.n, g.bias + col, n);
                  }
                  break;
                case KF_EPI_BIAS_GELU:
                  for (int64_t i = 0; i < m; ++i) {
                    k::epilogue_row<KF_EPI_BIAS_GELU>(c + i * g.n, g.bias + col, n);
                  }
                  break;
              }
            }

            // One cache block: the extent and position of an mc x nc x kc block, its operands
            // (packed panels or the matrices themselves), and where it sits in the K loop.
            struct CacheBlock {
              int64_t ic, jc, pc, mc, nc, kc;
              const float* a;
              const float* b;
              bool first, last;
            };

            inline void micro(const kf_gemm_args& g, int64_t kc, const float* a, const float* b, float* c,
                              bool accumulate) noexcept {
              k::micro_kernel<kMr, kNr, kKu, kPackA, kPackB, kPf>(kc, a, g.k, b, g.n, c, g.n, accumulate,
                                                                  kPfDistance);
            }
            """
        )
    ]
    if s.pack_a and s.pack_b:
        out.append(
            block(
                """
                inline void micro_partial(const kf_gemm_args& g, int64_t m, int64_t n, int64_t kc, const float* a,
                                          const float* b, float* c, bool accumulate) noexcept {
                  k::micro_kernel_partial<kMr, kNr, kKu, true, true, kPf>(m, n, kc, a, g.k, b, g.n, c, g.n,
                                                                          accumulate, kPfDistance);
                }
                """
            )
        )

    a_ptr = (
        "const float* a = blk.a + (ir / kMr) * kMr * blk.kc;"
        if s.pack_a
        else "const float* a = blk.a + ir * g.k;"
    )
    b_ptr = (
        "const float* b = blk.b + (jr / kNr) * kNr * blk.kc;"
        if s.pack_b
        else "const float* b = blk.b + jr;"
    )
    if s.pack_a and s.pack_b:
        partial = "micro_partial(g, m, n, blk.kc, a, b, c, accumulate);"
    else:
        partial = block(
            """
            const float* a_raw = g.a + row * g.k + blk.pc;
            const float* b_raw = g.b + blk.pc * g.n + col;
            k::edge_tile(m, n, blk.kc, a_raw, g.k, b_raw, g.n, c, g.n, accumulate);
            """
        )
    tile = [
        "// One mr x nr tile of C, or a partial tile at the edge of the block.",
        "void tile(const kf_gemm_args& g, const CacheBlock& blk, int64_t ir, int64_t jr) noexcept {",
        "  const int64_t m = std::min<int64_t>(kMr, blk.mc - ir);",
        "  const int64_t n = std::min<int64_t>(kNr, blk.nc - jr);",
        "  const int64_t row = blk.ic + ir;",
        "  const int64_t col = blk.jc + jr;",
        "  float* c = g.c + row * g.n + col;",
        "  const bool accumulate = !blk.first;",
        "  " + a_ptr,
        "  " + b_ptr,
        "  if (m == kMr && n == kNr) {",
        "    micro(g, blk.kc, a, b, c, accumulate);",
        "  } else {",
        indent(partial, 2),
        "  }",
    ]
    if s.fuse_epilogue:
        tile += [
            "  if (blk.last) {",
            "    apply_epilogue(g, c, col, m, n);",
            "  }",
        ]
    tile.append("}")
    out.append("\n".join(tile))

    outer, inner = ("jr", "ir") if s.inner_order == "jr_ir" else ("ir", "jr")
    extent = {"jr": ("nc", "kNr"), "ir": ("mc", "kMr")}
    out.append(
        block(
            f"""
            void macro_kernel(const kf_gemm_args& g, const CacheBlock& blk) noexcept {{
              for (int64_t {outer} = 0; {outer} < blk.{extent[outer][0]}; {outer} += {extent[outer][1]}) {{
                for (int64_t {inner} = 0; {inner} < blk.{extent[inner][0]}; {inner} += {extent[inner][1]}) {{
                  tile(g, blk, ir, jr);
                }}
              }}
            }}
            """
        )
    )
    return "\n\n".join(out)


def _run_block(s: GemmSchedule, flaw: str | None, transposed_b: bool = False) -> str:
    order = s.outer_order.split("_")
    depth_of = {name: i for i, name in enumerate(order)}
    pack_b_at = max(depth_of["jc"], depth_of["pc"])
    pack_a_at = max(depth_of["ic"], depth_of["pc"])
    packing = s.pack_a or s.pack_b

    lines: list[str] = []
    for depth, name in enumerate(order):
        header = LOOP_HEADERS.get(name)
        if name == "pc":
            header = PC_HEADER_DROP_K_TAIL if flaw == "gemm_drop_k_tail" else PC_HEADER
        assert header is not None
        lines.append(indent(header, depth + 1))
        if s.pack_b and depth == pack_b_at:
            lines.append(indent(PACK_B_TRANSPOSED if transposed_b else PACK_B, depth + 2))
        if s.pack_a and depth == pack_a_at:
            lines.append(indent(PACK_A, depth + 2))
    body = 4
    if not s.pack_a:
        lines.append(indent(RAW_A, body))
    if not s.pack_b:
        lines.append(indent(RAW_B, body))
    lines.append(
        indent("macro_kernel(g, {ic, jc, pc, mc, nc, kc, a_blk, b_blk, first, last});", body)
    )
    for depth in range(2, -1, -1):
        lines.append(indent("}", depth + 1))

    signature = (
        "void run_block(const kf_gemm_args& g, const Block& blk, float* workspace) noexcept {"
        if packing
        else "void run_block(const kf_gemm_args& g, const Block& blk) noexcept {"
    )
    head = [signature]
    if s.pack_a:
        head.append("  float* a_blk = workspace;")
    if s.pack_b:
        head.append("  float* b_blk = workspace + kABytes / kFloat;")
    return "\n".join(head + lines + ["}"])


def _driver(s: GemmSchedule) -> str:
    task_call = (
        "run_block(g, blk, job.workspace + t * kTaskBytes / kFloat);"
        if (s.pack_a or s.pack_b)
        else "run_block(g, blk);"
    )
    parts = [
        block(
            """
            struct Job {
              const kf_gemm_args* g;
              float* workspace;
            };

            void run_task(void* ctx, int64_t t) noexcept {
              const Job& job = *static_cast<const Job*>(ctx);
              const kf_gemm_args& g = *job.g;
              const Block blk = task_block(g.m, g.n, t);
              if (blk.row0 >= blk.row1 || blk.col0 >= blk.col1) {
                return;
              }
            """
        )
        + "\n"
        + indent(task_call, 1)
        + "\n}"
    ]
    if not s.fuse_epilogue:
        parts.append(
            block(
                """
                // The epilogue as a separate pass over rows, on the same number of tasks.
                void run_epilogue_task(void* ctx, int64_t t) noexcept {
                  const kf_gemm_args& g = *static_cast<const Job*>(ctx)->g;
                  const int64_t chunk = ceil_div(g.m, kThreads);
                  const int64_t row1 = std::min(g.m, (t + 1) * chunk);
                  for (int64_t row = std::min(g.m, t * chunk); row < row1; ++row) {
                    apply_epilogue(g, g.c + row * g.n, 0, 1, g.n);
                  }
                }
                """
            )
        )
    parts.append(
        block(
            """
            float* aligned(void* workspace) noexcept {
              const uintptr_t mask = static_cast<uintptr_t>(kAlign) - 1;
              return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(workspace) + mask) & ~mask);
            }
            """
        )
    )
    return "\n\n".join(parts)


def _entry(s: GemmSchedule) -> str:
    lines = [
        'extern "C" int kf_kernel_v1(const kf_args* args, kf_pool* pool, const kf_pool_api* api) {',
        "  if (args == nullptr || api == nullptr || args->op != KF_OP_GEMM) {",
        "    return 1;",
        "  }",
        "  if (args->workspace_bytes < kWorkspaceBytes) {",
        "    return 2;",
        "  }",
        "  Job job{&args->u.gemm, aligned(args->workspace)};",
        "  api->parallel_for(pool, kThreads, run_task, &job);",
    ]
    if not s.fuse_epilogue:
        lines += [
            "  if (args->u.gemm.epilogue != KF_EPI_NONE) {",
            "    api->parallel_for(pool, kThreads, run_epilogue_task, &job);",
            "  }",
        ]
    lines += ["  return 0;", "}"]
    return "\n".join(lines)


def gemm_sections(s: GemmSchedule, transposed_b: bool = False) -> list[str]:
    """The parameter block, task partition, micro-kernel glue, loop nest and driver of `s`, in
    order, for a translation unit that embeds a GEMM as a building block (the unfused attention).

    With `transposed_b`, B is read as the transpose of the matrix `b` points at, which holds n
    rows of k floats; that product needs `pack_b` on. `s` must also pack A: a partial tile of
    unpacked operands is computed from raw row-major B, which a transposed B is not.
    """
    if transposed_b and not (s.pack_a and s.pack_b):
        raise ValueError("a transposed B needs pack_a and pack_b: partial tiles read packed panels")
    return [
        _parameters(s),
        _task_block(None),
        _kernels(s),
        _run_block(s, None, transposed_b),
        _driver(s),
    ]


def generate_gemm(vs: ValidatedSchedule, flaw: str | None = None) -> str:
    """The source text of the kernel for a validated GEMM schedule.

    `flaw` emits a deliberate bug: "gemm_drop_k_tail" (the last partial kc block loses a k step)
    or "partition_overlap" (adjacent row tasks overlap by one mr panel, so it needs
    partition="rows" and more than one thread). Other known flaw names change the compile flags
    only, not the text.
    """
    check_flaw(flaw)
    s = vs.schedule
    assert isinstance(s, GemmSchedule)
    if flaw == "partition_overlap" and (s.partition != "rows" or s.threads < 2):
        raise ValueError(
            "flaw partition_overlap needs partition='rows' and threads >= 2, "
            f"got partition={s.partition!r}, threads={s.threads}"
        )
    banner = [
        "// Emitted by kernelforge for the GEMM schedule",
        f"// {vs.hash}.",
        "//",
        "// Schedule:",
    ]
    banner.append(schedule_comment(s))
    if flaw is not None:
        banner += ["//", f"// DELIBERATE FLAW: {flaw}. This kernel is wrong on purpose."]
    sections = [
        "\n".join(banner),
        _includes(),
        "namespace {",
        _parameters(s),
        info_block("KF_OP_GEMM", vs.hash, GENERATOR_VERSIONS["gemm"]),
        _task_block(flaw),
        _kernels(s),
        _run_block(s, flaw),
        _driver(s),
        "}  // namespace",
        _entry(s),
        EXPORTS,
    ]
    return "\n\n".join(sections) + "\n"
