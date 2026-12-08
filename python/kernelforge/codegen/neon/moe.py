"""Emits the translation unit of a MoE schedule.

The kernel runs five phases, each a `parallel_for` over the schedule's `threads` tasks (a barrier
separates them), so that nothing a phase reads is still being written:

    1. gating      logits = x W_gate + bias, then the top-k and the softmax over the k chosen
                   logits. With `fuse_gating` one pass does both per token; otherwise a pass
                   writes the logits to the workspace and another reads them back.
    2. routing     a counting sort of the (token, slot) entries by expert, stable by token index,
                   on one task: per-expert offsets and a permutation.
    3. products    the rows of x are gathered into expert order, then H_e = X_e W1_e and, with
                   `fuse_gelu`, GELU in the epilogue of each tile (else a pass of its own).
    4.             Y_e = H_e W2_e. With `fuse_combine` the epilogue of each tile writes w * row to
                   the row of the slot buffer that belongs to (token, slot); otherwise Y_e goes to
                   a buffer and a pass scales and scatters it.
    5. combine     y[t] = slot[t, 0] + slot[t, 1] + ..., summed in slot order.

Every output element is produced by one task with an operation order that does not depend on the
task count (no split-K, a fixed slot order), so y is bit-identical for any `threads` and either
partition (rule R5).

A product is cut into items: an mc x nc block of one expert's output, with the whole K loop inside
it. `by_expert` gives expert e to task e mod T; `by_tiles` lists every item of every expert and
gives each task a contiguous run. Each task packs its own A and B blocks (rule R7) into a private
slice of the workspace; with `fuse_combine` it also holds the block of C there until the K loop is
done, so the scaled scatter writes each slot row once.
"""

from __future__ import annotations

from kernelforge.codegen.neon.common import (
    GENERATOR_VERSIONS,
    block,
    check_kind_flaw,
    exports,
    indent,
    info_block,
)
from kernelforge.schedule.types import MoeSchedule
from kernelforge.schedule.validate import ValidatedSchedule

# The flaws that break this kernel: the two in moe.h and topk.h, and the two header flaws of the
# pack and GELU blocks it includes. The GEMM driver's own flaws and the softmax ones are not in it.
FLAWS = (
    "moe_drop_overflow_tokens",
    "topk_unstable_tie",
    "gelu_wrong_constant",
    "pack_b_stride_slip",
)

# The top-k values the kernel is built for: the entry point picks a template instance by top_k.
TOP_K_INSTANCES = (1, 2, 3, 4)

INCLUDES = block(
    """
    #include <algorithm>
    #include <cstdint>

    #pragma GCC visibility push(default)
    #include "kf/abi.h"
    #pragma GCC visibility pop

    #include "kf/kernels/edge.h"
    #include "kf/kernels/gemm_micro.h"
    #include "kf/kernels/moe.h"
    #include "kf/kernels/pack.h"
    #include "kf/kernels/topk.h"
    """
)


def _block_extents(s: MoeSchedule) -> tuple[int, int]:
    """The mc and nc the kernel uses: rounded down to a multiple of mr and nr (at least one
    tile), so a partial tile only occurs at the edge of an expert's block."""
    return max(s.mr, s.mc - s.mc % s.mr), max(s.nr, s.nc - s.nc % s.nr)


def _bool(value: bool) -> str:
    return "true" if value else "false"


def schedule_comment(s: MoeSchedule) -> str:
    mc, nc = _block_extents(s)
    lines = [
        f"mr={s.mr} nr={s.nr} k_unroll={s.k_unroll} kc={s.kc} mc={mc} nc={nc}",
        f"threads={s.threads} partition={s.partition}",
        f"fuse_gating={_bool(s.fuse_gating)} fuse_gelu={_bool(s.fuse_gelu)}"
        f" fuse_combine={_bool(s.fuse_combine)}",
    ]
    return "\n".join("//   " + line for line in lines)


def _parameters(s: MoeSchedule) -> str:
    mc, nc = _block_extents(s)
    lines = [
        "namespace k = kf::k;",
        "",
        f"constexpr int kMr = {s.mr};",
        f"constexpr int kNr = {s.nr};",
        f"constexpr int kKu = {s.k_unroll};",
        f"constexpr int64_t kKc = {s.kc};",
        f"constexpr int64_t kMc = {mc};",
        f"constexpr int64_t kNc = {nc};",
        f"constexpr int64_t kThreads = {s.threads};",
        "",
        "constexpr int64_t kAlign = 128;",
        "constexpr int64_t kFloat = static_cast<int64_t>(sizeof(float));",
        "constexpr int64_t kInt32 = static_cast<int64_t>(sizeof(int32_t));",
        "constexpr int64_t kInt64 = static_cast<int64_t>(sizeof(int64_t));",
        "",
        "constexpr int64_t ceil_div(int64_t x, int64_t y) { return (x + y - 1) / y; }",
        "constexpr int64_t round_up(int64_t x, int64_t y) { return ceil_div(x, y) * y; }",
        "",
        "// Each task packs into its own slice of the workspace: its A block, its B block and, with",
        "// the combine fused, the block of C it is accumulating.",
        "constexpr int64_t kABytes = round_up(round_up(kMc, kMr) * kKc * kFloat, kAlign);",
        "constexpr int64_t kBBytes = round_up(kKc * round_up(kNc, kNr) * kFloat, kAlign);",
    ]
    if s.fuse_combine:
        lines += [
            "constexpr int64_t kCBytes = round_up(kMc * kNc * kFloat, kAlign);",
            "constexpr int64_t kTaskBytes = kABytes + kBBytes + kCBytes;",
        ]
    else:
        lines.append("constexpr int64_t kTaskBytes = kABytes + kBBytes;")
    return "\n".join(lines)


def _layout(s: MoeSchedule) -> str:
    members = []
    if not s.fuse_gating:
        members.append("  float* logits;     // [tokens][experts]")
    members += [
        "  int64_t* offsets;  // [experts + 1]: expert e owns rows offsets[e] .. offsets[e + 1]",
        "  int32_t* perm;     // [tokens * top_k]: the entry token * top_k + slot of each row",
        "  float* xg;         // [tokens * top_k][d_model]: the rows of x grouped by expert",
        "  float* h;          // [tokens * top_k][d_ff]: H = GELU(X W1)",
    ]
    if not s.fuse_combine:
        members.append("  float* yb;         // [tokens * top_k][d_model]: Y = H W2, grouped")
    members += [
        "  float* slot;       // [tokens * top_k][d_model]: row token * top_k + slot",
        "  float* scratch;    // kThreads slices of kTaskBytes",
        "  int64_t bytes;     // the workspace the layout needs, alignment slack included",
    ]
    takes = []
    if not s.fuse_gating:
        takes.append("l.logits = take<float>(at, m.tokens * m.experts * kFloat);")
    takes += [
        "l.offsets = take<int64_t>(at, (m.experts + 1) * kInt64);",
        "l.perm = take<int32_t>(at, entries * kInt32);",
        "l.xg = take<float>(at, entries * m.d_model * kFloat);",
        "l.h = take<float>(at, entries * m.d_ff * kFloat);",
    ]
    if not s.fuse_combine:
        takes.append("l.yb = take<float>(at, entries * m.d_model * kFloat);")
    takes += [
        "l.slot = take<float>(at, entries * m.d_model * kFloat);",
        "l.scratch = take<float>(at, kThreads * kTaskBytes);",
    ]
    head = "\n".join(
        [
            "struct Layout {",
            *members,
            "};",
            "",
            "// The next section of the workspace: `bytes` long, rounded up to a multiple of kAlign.",
            "template <class T>",
            "T* take(uintptr_t& at, int64_t bytes) noexcept {",
            "  T* section = reinterpret_cast<T*>(at);",
            "  at += static_cast<uintptr_t>(round_up(bytes, kAlign));",
            "  return section;",
            "}",
            "",
            "// Lays the workspace sections out from `base`. The addresses are computed as integers so",
            "// that a size query can pass base = 0.",
            "Layout layout(const kf_moe_args& m, uintptr_t base) noexcept {",
            "  const int64_t entries = m.tokens * m.top_k;",
            "  const uintptr_t start = (base + kAlign - 1) & ~(static_cast<uintptr_t>(kAlign) - 1);",
            "  uintptr_t at = start;",
            "  Layout l{};",
        ]
    )
    tail = "\n".join(
        [
            "  l.bytes = static_cast<int64_t>(at - start) + kAlign;",
            "  return l;",
            "}",
        ]
    )
    return head + "\n" + indent("\n".join(takes), 1) + "\n" + tail


JOB = block(
    """
    struct Job {
      const kf_moe_args* m;
      Layout l;
    };

    // The part of [0, n) that task t takes when n items are split into kThreads runs.
    struct Range {
      int64_t first, last;
    };

    Range chunk_of(int64_t n, int64_t t) noexcept {
      const int64_t chunk = ceil_div(n, kThreads);
      return {std::min(n, t * chunk), std::min(n, (t + 1) * chunk)};
    }
    """
)


def _gating(s: MoeSchedule) -> str:
    if s.fuse_gating:
        return block(
            """
            // Phase 1, fused: one pass computes a token's logits and its top-k softmax.
            template <int K>
            void gate_task(void* ctx, int64_t t) noexcept {
              const Job& job = *static_cast<const Job*>(ctx);
              const kf_moe_args& m = *job.m;
              const Range tokens = chunk_of(m.tokens, t);
              float logits[k::kMaxExperts];
              for (int64_t i = tokens.first; i < tokens.last; ++i) {
                k::gate_logits(m.x + i * m.d_model, m.w_gate, m.gate_bias, m.d_model, m.experts, logits);
                k::topk_softmax<K>(logits, m.experts, m.topk_idx + i * K, m.topk_w + i * K);
              }
            }
            """
        )
    return block(
        """
        // Phase 1, unfused: a pass writes the logits and a second one selects from them.
        void logits_task(void* ctx, int64_t t) noexcept {
          const Job& job = *static_cast<const Job*>(ctx);
          const kf_moe_args& m = *job.m;
          const Range tokens = chunk_of(m.tokens, t);
          for (int64_t i = tokens.first; i < tokens.last; ++i) {
            k::gate_logits(m.x + i * m.d_model, m.w_gate, m.gate_bias, m.d_model, m.experts,
                           job.l.logits + i * m.experts);
          }
        }

        template <int K>
        void topk_task(void* ctx, int64_t t) noexcept {
          const Job& job = *static_cast<const Job*>(ctx);
          const kf_moe_args& m = *job.m;
          const Range tokens = chunk_of(m.tokens, t);
          for (int64_t i = tokens.first; i < tokens.last; ++i) {
            k::topk_softmax<K>(job.l.logits + i * m.experts, m.experts, m.topk_idx + i * K,
                               m.topk_w + i * K);
          }
        }
        """
    )


ROUTING = block(
    """
    // Phase 2: group the (token, slot) entries by expert. The entries an expert has no room for
    // (none, unless a flaw sets a capacity) leave their slot rows zero.
    void route_task(void* ctx, int64_t) noexcept {
      const Job& job = *static_cast<const Job*>(ctx);
      const kf_moe_args& m = *job.m;
      k::route(m.topk_idx, m.tokens, m.top_k, m.experts,
               k::route_capacity(m.tokens, m.top_k, m.experts), job.l.offsets, job.l.perm);
      const int64_t kept = job.l.offsets[m.experts];
      k::clear_rows(job.l.slot, m.d_model, job.l.perm + kept, m.tokens * m.top_k - kept);
    }

    // Phase 3a: copy the rows of x into expert order.
    void gather_task(void* ctx, int64_t t) noexcept {
      const Job& job = *static_cast<const Job*>(ctx);
      const kf_moe_args& m = *job.m;
      const Range rows = chunk_of(job.l.offsets[m.experts], t);
      for (int64_t r = rows.first; r < rows.last; ++r) {
        const float* source = m.x + (job.l.perm[r] / m.top_k) * m.d_model;
        std::copy(source, source + m.d_model, job.l.xg + r * m.d_model);
      }
    }
    """
)


def _items(s: MoeSchedule) -> str:
    head = block(
        """
        // An item: the rows row0 .. row0 + mc of expert e's A and C, and the columns col0 ..
        // col0 + nc of C. Its K loop runs inside one task.
        struct Item {
          int64_t e, row0, col0, mc, nc;
        };

        // Calls f for every item of a product with `n` output columns that task t owns.
        template <class F>
        void for_each_item(const int64_t* offsets, int64_t experts, int64_t n, int64_t t, F&& f) noexcept {
        """
    )
    if s.partition == "by_expert":
        body = block(
            """
            for (int64_t e = t; e < experts; e += kThreads) {
              const int64_t count = offsets[e + 1] - offsets[e];
              for (int64_t ic = 0; ic < count; ic += kMc) {
                for (int64_t jc = 0; jc < n; jc += kNc) {
                  f(Item{e, offsets[e] + ic, jc, std::min(kMc, count - ic), std::min(kNc, n - jc)});
                }
              }
            }
            """
        )
    else:
        body = block(
            """
            const int64_t n_tiles = ceil_div(n, kNc);
            int64_t total = 0;
            for (int64_t e = 0; e < experts; ++e) {
              total += ceil_div(offsets[e + 1] - offsets[e], kMc) * n_tiles;
            }
            const Range mine = chunk_of(total, t);
            int64_t base = 0;
            for (int64_t e = 0; e < experts && base < mine.last; ++e) {
              const int64_t count = offsets[e + 1] - offsets[e];
              const int64_t items = ceil_div(count, kMc) * n_tiles;
              for (int64_t i = std::max(mine.first, base); i < std::min(mine.last, base + items); ++i) {
                const int64_t ic = (i - base) / n_tiles * kMc;
                const int64_t jc = (i - base) % n_tiles * kNc;
                f(Item{e, offsets[e] + ic, jc, std::min(kMc, count - ic), std::min(kNc, n - jc)});
              }
              base += items;
            }
            """
        )
    return head + "\n" + indent(body, 1) + "\n}"


def _product(s: MoeSchedule) -> str:
    call = [
        "// One grouped product: C_e = A_e B_e for every expert. Rows offsets[e] .. offsets[e + 1] of A",
        "// and C belong to expert e, and B_e is the kdim x n matrix at b + e * b_stride.",
        "struct Product {",
        "  const Job* job;",
        "  const float* a;  // [rows][kdim]",
        "  int64_t kdim;",
        "  const float* b;",
        "  int64_t b_stride;",
        "  int64_t n;",
        "  float* c;  // [rows][n]",
    ]
    if s.fuse_gelu:
        call += ["  // Whether to apply GELU to each finished tile.", "  bool gelu;"]
    if s.fuse_combine:
        call += [
            "  // Whether to write w * row to the slot buffer instead of C.",
            "  bool scatter;",
        ]
    call.append("};")

    run = [
        "void run_item(const Product& p, const Item& it, float* scratch) noexcept {",
        "  float* a_blk = scratch;",
        "  float* b_blk = scratch + kABytes / kFloat;",
        "  const float* b = p.b + it.e * p.b_stride;",
    ]
    if s.fuse_combine:
        run += [
            "  float* c = p.scatter ? b_blk + kBBytes / kFloat : p.c + it.row0 * p.n + it.col0;",
            "  const int64_t ldc = p.scatter ? kNc : p.n;",
        ]
    else:
        run += [
            "  float* c = p.c + it.row0 * p.n + it.col0;",
            "  const int64_t ldc = p.n;",
        ]
    run += [
        "  for (int64_t pc = 0; pc < p.kdim; pc += kKc) {",
        "    const int64_t kc = std::min(kKc, p.kdim - pc);",
        "    const bool first = pc == 0;",
        *(["    const bool last = pc + kc == p.kdim;"] if s.fuse_gelu or s.fuse_combine else []),
        "    k::pack_b<kNr>(kc, it.nc, b + pc * p.n + it.col0, p.n, b_blk);",
        "    k::pack_a<kMr>(it.mc, kc, p.a + it.row0 * p.kdim + pc, p.kdim, a_blk);",
        "    for (int64_t jr = 0; jr < it.nc; jr += kNr) {",
        "      for (int64_t ir = 0; ir < it.mc; ir += kMr) {",
        "        const int64_t m = std::min<int64_t>(kMr, it.mc - ir);",
        "        const int64_t n = std::min<int64_t>(kNr, it.nc - jr);",
        "        const float* a_panel = a_blk + (ir / kMr) * kMr * kc;",
        "        const float* b_panel = b_blk + (jr / kNr) * kNr * kc;",
        "        float* tile = c + ir * ldc + jr;",
        "        if (m == kMr && n == kNr) {",
        "          k::micro_kernel<kMr, kNr, kKu, true, true, 0>(kc, a_panel, 0, b_panel, 0, tile, ldc,",
        "                                                        !first, 1);",
        "        } else {",
        "          k::micro_kernel_partial<kMr, kNr, kKu, true, true, 0>(m, n, kc, a_panel, 0, b_panel, 0,",
        "                                                                tile, ldc, !first, 1);",
        "        }",
    ]
    if s.fuse_gelu:
        run += [
            "        if (p.gelu && last) {",
            "          k::gelu_rows(tile, ldc, m, n);",
            "        }",
        ]
    if s.fuse_combine:
        run += [
            "        if (p.scatter && last) {",
            "          const Layout& l = p.job->l;",
            "          for (int64_t i = 0; i < m; ++i) {",
            "            const int64_t entry = l.perm[it.row0 + ir + i];",
            "            k::scale_row(l.slot + entry * p.n + it.col0 + jr, tile + i * ldc,",
            "                         p.job->m->topk_w[entry], n);",
            "          }",
            "        }",
        ]
    run += ["      }", "    }", "  }", "}"]

    task = block(
        """
        void product_task(void* ctx, int64_t t) noexcept {
          const Product& p = *static_cast<const Product*>(ctx);
          const Layout& l = p.job->l;
          float* scratch = l.scratch + t * (kTaskBytes / kFloat);
          for_each_item(l.offsets, p.job->m->experts, p.n, t,
                        [&](const Item& item) { run_item(p, item, scratch); });
        }
        """
    )
    return "\n".join(call) + "\n\n" + "\n".join(run) + "\n\n" + task


def _passes(s: MoeSchedule) -> str:
    parts = []
    if not s.fuse_gelu:
        parts.append(
            block(
                """
                // Phase 3b, unfused: GELU over H in a pass of its own.
                void gelu_task(void* ctx, int64_t t) noexcept {
                  const Job& job = *static_cast<const Job*>(ctx);
                  const kf_moe_args& m = *job.m;
                  const Range rows = chunk_of(job.l.offsets[m.experts], t);
                  k::gelu_rows(job.l.h + rows.first * m.d_ff, m.d_ff, rows.last - rows.first, m.d_ff);
                }
                """
            )
        )
    if not s.fuse_combine:
        parts.append(
            block(
                """
                // Phase 4b, unfused: scale each row of Y and write it to its slot row.
                void scatter_task(void* ctx, int64_t t) noexcept {
                  const Job& job = *static_cast<const Job*>(ctx);
                  const kf_moe_args& m = *job.m;
                  const Range rows = chunk_of(job.l.offsets[m.experts], t);
                  for (int64_t r = rows.first; r < rows.last; ++r) {
                    const int64_t entry = job.l.perm[r];
                    k::scale_row(job.l.slot + entry * m.d_model, job.l.yb + r * m.d_model, m.topk_w[entry],
                                 m.d_model);
                  }
                }
                """
            )
        )
    parts.append(
        block(
            """
            // Phase 5: y[t] is the sum of the token's slot rows, in slot order.
            void combine_task(void* ctx, int64_t t) noexcept {
              const Job& job = *static_cast<const Job*>(ctx);
              const kf_moe_args& m = *job.m;
              const Range tokens = chunk_of(m.tokens, t);
              for (int64_t i = tokens.first; i < tokens.last; ++i) {
                k::sum_slots(m.y + i * m.d_model, job.l.slot + i * m.top_k * m.d_model, m.top_k, m.d_model);
              }
            }
            """
        )
    )
    return "\n\n".join(parts)


def _entry(s: MoeSchedule) -> str:
    cases = []
    for top_k in TOP_K_INSTANCES:
        pick = f"gate_task<{top_k}>" if s.fuse_gating else f"topk_task<{top_k}>"
        cases += [f"    case {top_k}:", f"      select = {pick};", "      break;"]
    lines = [
        'extern "C" int kf_kernel_v1(const kf_args* args, kf_pool* pool, const kf_pool_api* api) {',
        "  if (args == nullptr || api == nullptr || args->op != KF_OP_MOE) {",
        "    return 1;",
        "  }",
        "  const kf_moe_args& m = args->u.moe;",
        "  if (m.tokens <= 0 || m.d_model <= 0 || m.d_ff <= 0 || m.experts <= 0 ||",
        "      m.experts > k::kMaxExperts || m.top_k <= 0 || m.top_k > m.experts) {",
        "    return 3;",
        "  }",
        "  // The top-k selection is a template instance per k.",
        "  kf_task_fn select = nullptr;",
        "  switch (m.top_k) {",
        *cases,
        "    default:",
        "      return 3;",
        "  }",
        "  if (args->workspace_bytes < layout(m, 0).bytes) {",
        "    return 2;",
        "  }",
        "  Job job{&m, layout(m, reinterpret_cast<uintptr_t>(args->workspace))};",
    ]
    if s.fuse_gating:
        lines.append("  api->parallel_for(pool, kThreads, select, &job);")
    else:
        lines += [
            "  api->parallel_for(pool, kThreads, logits_task, &job);",
            "  api->parallel_for(pool, kThreads, select, &job);",
        ]
    lines += [
        "  api->parallel_for(pool, 1, route_task, &job);",
        "  api->parallel_for(pool, kThreads, gather_task, &job);",
    ]
    flags_first = ", ".join(
        (["true"] if s.fuse_gelu else []) + (["false"] if s.fuse_combine else [])
    )
    flags_second = ", ".join(
        (["false"] if s.fuse_gelu else []) + (["true"] if s.fuse_combine else [])
    )
    suffix_first = f", {flags_first}" if flags_first else ""
    suffix_second = f", {flags_second}" if flags_second else ""
    second_c = "nullptr" if s.fuse_combine else "job.l.yb"
    lines += [
        "  Product first{&job, job.l.xg, m.d_model, m.w1, m.d_model * m.d_ff, m.d_ff, job.l.h"
        + suffix_first
        + "};",
        "  api->parallel_for(pool, kThreads, product_task, &first);",
    ]
    if not s.fuse_gelu:
        lines.append("  api->parallel_for(pool, kThreads, gelu_task, &job);")
    lines.append(
        "  Product second{&job, job.l.h, m.d_ff, m.w2, m.d_ff * m.d_model, m.d_model, "
        + second_c
        + suffix_second
        + "};"
    )
    lines.append("  api->parallel_for(pool, kThreads, product_task, &second);")
    if not s.fuse_combine:
        lines.append("  api->parallel_for(pool, kThreads, scatter_task, &job);")
    lines += [
        "  api->parallel_for(pool, kThreads, combine_task, &job);",
        "  return 0;",
        "}",
    ]
    return "\n".join(lines)


def generate_moe(vs: ValidatedSchedule, flaw: str | None = None) -> str:
    """The source text of the kernel for a validated MoE schedule.

    The flaws this kernel can carry live in headers (moe_drop_overflow_tokens in moe.h,
    topk_unstable_tie in topk.h, and the pack and GELU flaws of the blocks it includes) and are
    switched on by the compiler flag alone, so `flaw` does not change the text.
    """
    check_kind_flaw(flaw, FLAWS, "moe")
    s = vs.schedule
    assert isinstance(s, MoeSchedule)
    banner = [
        "// Emitted by kernelforge for the MoE schedule",
        f"// {vs.hash}.",
        "//",
        "// Schedule:",
        schedule_comment(s),
    ]
    if flaw is not None:
        banner += ["//", f"// DELIBERATE FLAW: {flaw}. This kernel is wrong on purpose."]
    sections = [
        "\n".join(banner),
        INCLUDES,
        "namespace {",
        _parameters(s),
        info_block("KF_OP_MOE", vs.hash, GENERATOR_VERSIONS["moe"]),
        _layout(s),
        JOB,
        _gating(s),
        ROUTING,
        _items(s),
        _product(s),
        _passes(s),
        "}  // namespace",
        _entry(s),
        exports("layout(args->u.moe, 0).bytes"),
    ]
    return "\n\n".join(sections) + "\n"
