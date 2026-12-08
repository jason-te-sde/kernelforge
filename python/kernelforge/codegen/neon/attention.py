"""Emits the translation unit of a fused attention schedule (FlashAttention-2 style forward).

Each of T = `threads` tasks owns a set of query blocks of `br` rows, chosen by the partition:
whole heads (head h goes to task h mod T), the q blocks of every head split into T contiguous
runs, or every (head, q block) pair split into T contiguous runs. For a q block the task walks the
key/value blocks of `bc` rows that are not fully masked and keeps, per row, the running maximum
m and sum l and an output accumulator, so the L x L score matrix is never stored:

    S = Q K^T (packed K^T panels, micro-kernel)     p = exp(scale * S - m_new)
    O_acc = O_acc * exp(m - m_new) + P V            O = O_acc / l

Partial register tiles at the edge of a block are computed by plain loops on the raw operands.
The workspace of a task holds S, O_acc, m, l and the packed K and V blocks; no task shares any of
it with another (rule R7).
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
from kernelforge.schedule.types import AttentionSchedule
from kernelforge.schedule.validate import ValidatedSchedule

INCLUDES = block(
    """
    #include <algorithm>
    #include <cmath>
    #include <cstdint>

    #pragma GCC visibility push(default)
    #include "kf/abi.h"
    #pragma GCC visibility pop

    #include "kf/kernels/gemm_micro.h"
    #include "kf/kernels/pack.h"
    #include "kf/kernels/softmax.h"
    """
)

HELPERS = block(
    """
    namespace k = kf::k;

    constexpr int64_t kAlign = 128;
    constexpr int64_t kFloat = static_cast<int64_t>(sizeof(float));

    constexpr int64_t ceil_div(int64_t x, int64_t y) { return (x + y - 1) / y; }
    constexpr int64_t round_up(int64_t x, int64_t y) { return ceil_div(x, y) * y; }

    // The floats one task needs: S (br x bc), O_acc (br x d), m and l (br each) and the packed K
    // and V blocks (bc x d each). Tasks start 128 bytes apart at least, so none shares a line.
    int64_t task_stride_bytes(int64_t d) noexcept {
      return round_up((kBr * kBc + kBr * d + 2 * kBr + 2 * kBc * d) * kFloat, kAlign);
    }

    int64_t workspace_bytes(const kf_attention_args& a) noexcept {
      return kThreads * task_stride_bytes(a.head_dim) + kAlign;
    }

    float* aligned(void* workspace) noexcept {
      const uintptr_t mask = static_cast<uintptr_t>(kAlign) - 1;
      return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(workspace) + mask) & ~mask);
    }
    """
)

PREFETCH = block(
    """
    // Asks for the first `rows` rows of a block, one request per 128-byte line.
    inline void prefetch_rows(const float* block, int64_t rows, int64_t d) noexcept {
      for (int64_t i = 0; i < rows * d; i += kAlign / kFloat) {
        __builtin_prefetch(block + i);
      }
    }
    """
)

SCORES = block(
    """
    // S[rows x cols] = Q[rows x d] K[cols x d]^T. Whole mr x nr tiles go through the micro-kernel
    // against K packed in panels of nr columns; the ragged edge is computed directly.
    void scores(const float* q, int64_t rows, const float* kb, int64_t cols, int64_t d, float* s,
                float* kpack) noexcept {
      const int64_t panels = cols / kNr;
      const int64_t full_rows = rows - rows % kMr;
      k::pack_b_transposed<kNr>(d, panels * kNr, kb, d, kpack);
      for (int64_t i = 0; i < full_rows; i += kMr) {
        for (int64_t p = 0; p < panels; ++p) {
          k::micro_kernel<kMr, kNr, kKu, false, true, 0>(d, q + i * d, d, kpack + p * kNr * d, kNr,
                                                         s + i * kBc + p * kNr, kBc, false, 1);
        }
      }
      for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = i < full_rows ? panels * kNr : 0; j < cols; ++j) {
          float sum = 0.0F;
          for (int64_t c = 0; c < d; ++c) {
            sum += q[i * d + c] * kb[j * d + c];
          }
          s[i * kBc + j] = sum;
        }
      }
    }
    """
)

PV = block(
    """
    // acc[rows x d] += P[rows x cols] V[cols x d], with V packed in panels of nr columns.
    void pv(const float* p, int64_t rows, int64_t cols, const float* vb, int64_t d, float* acc,
            float* vpack) noexcept {
      const int64_t panels = d / kNr;
      const int64_t full_rows = rows - rows % kMr;
      k::pack_b<kNr>(cols, panels * kNr, vb, d, vpack);
      for (int64_t i = 0; i < full_rows; i += kMr) {
        for (int64_t q = 0; q < panels; ++q) {
          k::micro_kernel<kMr, kNr, kKu, false, true, 0>(cols, p + i * kBc, kBc, vpack + q * kNr * cols,
                                                         kNr, acc + i * d + q * kNr, d, true, 1);
        }
      }
      for (int64_t i = 0; i < rows; ++i) {
        for (int64_t c = i < full_rows ? panels * kNr : 0; c < d; ++c) {
          float sum = 0.0F;
          for (int64_t j = 0; j < cols; ++j) {
            sum += p[i * kBc + j] * vb[j * d + c];
          }
          acc[i * d + c] += sum;
        }
      }
    }
    """
)

QBLOCK_HEAD = block(
    """
    // Rows [qb*br, qb*br + br) of head h against every key block that is not fully masked.
    void run_qblock(const kf_attention_args& a, int64_t h, int64_t qb, float* ws) noexcept {
      const int64_t length = a.seq_len;
      const int64_t d = a.head_dim;
      const int64_t i0 = qb * kBr;
      const int64_t rows = std::min(kBr, length - i0);
      const float* q = a.q + (h * length + i0) * d;
      const float* kmat = a.k + h * length * d;
      const float* vmat = a.v + h * length * d;
      float* s = ws;
      float* acc = s + kBr * kBc;
      float* row_m = acc + kBr * d;
      float* row_l = row_m + kBr;
      float* kpack = row_l + kBr;
      float* vpack = kpack + kBc * d;

      std::fill(acc, acc + rows * d, 0.0F);
      std::fill(row_m, row_m + rows, k::kNegInf);
      std::fill(row_l, row_l + rows, 0.0F);
      const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d)));
      const int64_t kv_end = a.causal != 0 ? std::min(length, i0 + rows) : length;
      for (int64_t j0 = 0; j0 < kv_end; j0 += kBc) {
        const int64_t cols = std::min(kBc, length - j0);
    """
)

# Inside the key-block loop (indented by the caller).
QBLOCK_PREFETCH = block(
    """
    if (j0 + kBc < kv_end) {
      const int64_t next_rows = std::min(kBc, length - (j0 + kBc));
      prefetch_rows(kmat + (j0 + kBc) * d, next_rows, d);
      prefetch_rows(vmat + (j0 + kBc) * d, next_rows, d);
    }
    """
)

QBLOCK_LOOP_BODY = block(
    """
    scores(q, rows, kmat + j0 * d, cols, d, s, kpack);
    for (int64_t r = 0; r < rows; ++r) {
      const int64_t valid = a.causal != 0 ? k::causal_valid(i0 + r, j0, cols) : cols;
      k::RowState state{row_m[r], row_l[r]};
      const float alpha = k::online_update<kPoly>(state, s + r * kBc, cols, valid, scale);
      row_m[r] = state.m;
      row_l[r] = state.l;
      for (int64_t c = 0; c < d; ++c) {
        acc[r * d + c] *= alpha;
      }
    }
    pv(s, rows, cols, vmat + j0 * d, d, acc, vpack);
    """
)

QBLOCK_TAIL = block(
    """
      }
      float* out = a.o + (h * length + i0) * d;
      for (int64_t r = 0; r < rows; ++r) {
        const float inverse = 1.0F / row_l[r];
        for (int64_t c = 0; c < d; ++c) {
          out[r * d + c] = acc[r * d + c] * inverse;
        }
      }
    }
    """
)

TASK_HEAD = block(
    """
    struct Job {
      const kf_attention_args* a;
      float* workspace;
    };

    void run_task(void* ctx, int64_t t) noexcept {
      const Job& job = *static_cast<const Job*>(ctx);
      const kf_attention_args& a = *job.a;
      float* ws = job.workspace + t * task_stride_bytes(a.head_dim) / kFloat;
      const int64_t q_blocks = ceil_div(a.seq_len, kBr);
    """
)

# What task t runs, per partition.
TASK_BODIES = {
    "heads": block(
        """
        for (int64_t h = t; h < a.heads; h += kThreads) {
          for (int64_t qb = 0; qb < q_blocks; ++qb) {
            run_qblock(a, h, qb, ws);
          }
        }
        """
    ),
    "q_blocks": block(
        """
        const int64_t chunk = ceil_div(q_blocks, kThreads);
        const int64_t first = std::min(q_blocks, t * chunk);
        const int64_t last = std::min(q_blocks, first + chunk);
        for (int64_t h = 0; h < a.heads; ++h) {
          for (int64_t qb = first; qb < last; ++qb) {
            run_qblock(a, h, qb, ws);
          }
        }
        """
    ),
    "heads_x_q_blocks": block(
        """
        const int64_t total = a.heads * q_blocks;
        const int64_t chunk = ceil_div(total, kThreads);
        const int64_t first = std::min(total, t * chunk);
        const int64_t last = std::min(total, first + chunk);
        for (int64_t u = first; u < last; ++u) {
          run_qblock(a, u / q_blocks, u % q_blocks, ws);
        }
        """
    ),
}

ENTRY = block(
    """
    extern "C" int kf_kernel_v1(const kf_args* args, kf_pool* pool, const kf_pool_api* api) {
      if (args == nullptr || api == nullptr || args->op != KF_OP_ATTENTION) {
        return 1;
      }
      if (args->workspace_bytes < workspace_bytes(args->u.attention)) {
        return 2;
      }
      Job job{&args->u.attention, aligned(args->workspace)};
      api->parallel_for(pool, kThreads, run_task, &job);
      return 0;
    }
    """
)


# The flaws that live in softmax.h and break this kernel.
FLAWS = ("softmax_no_rescale", "causal_off_by_one")


def _bool(value: bool) -> str:
    return "true" if value else "false"


def _parameters(s: AttentionSchedule) -> str:
    return block(
        f"""
        constexpr int kMr = {s.mr};
        constexpr int kNr = {s.nr};
        constexpr int kKu = {s.k_unroll};
        constexpr int64_t kBr = {s.br};
        constexpr int64_t kBc = {s.bc};
        constexpr int64_t kThreads = {s.threads};
        constexpr bool kPoly = {_bool(s.exp_impl == "neon_poly")};
        """
    )


def _schedule_comment(s: AttentionSchedule) -> str:
    lines = [
        f"br={s.br} bc={s.bc} mr={s.mr} nr={s.nr} k_unroll={s.k_unroll}",
        f"exp_impl={s.exp_impl} kv_prefetch={_bool(s.kv_prefetch)} threads={s.threads}"
        f" partition={s.partition}",
    ]
    return "\n".join("//   " + line for line in lines)


def _qblock(s: AttentionSchedule) -> str:
    parts = [QBLOCK_HEAD]
    if s.kv_prefetch:
        parts.append(indent(QBLOCK_PREFETCH, 2))
    parts += [indent(QBLOCK_LOOP_BODY, 2), QBLOCK_TAIL]
    return "\n".join(parts)


def _task(s: AttentionSchedule) -> str:
    return TASK_HEAD + "\n" + indent(TASK_BODIES[s.partition], 1) + "\n}"


def generate_attention(vs: ValidatedSchedule, flaw: str | None = None) -> str:
    """The source text of the kernel for a validated fused attention schedule.

    The two attention flaws, softmax_no_rescale and causal_off_by_one, live in the kernel
    headers and are switched on by the compiler flag alone, so `flaw` does not change the text.
    """
    check_kind_flaw(flaw, FLAWS, "attention")
    s = vs.schedule
    assert isinstance(s, AttentionSchedule)
    banner = [
        "// Emitted by kernelforge for the attention schedule",
        f"// {vs.hash}.",
        "//",
        "// Schedule:",
        _schedule_comment(s),
    ]
    if flaw is not None:
        banner += ["//", f"// DELIBERATE FLAW: {flaw}. This kernel is wrong on purpose."]
    sections = [
        "\n".join(banner),
        INCLUDES,
        "namespace {",
        _parameters(s),
        info_block("KF_OP_ATTENTION", vs.hash, GENERATOR_VERSIONS["attention"]),
        HELPERS,
    ]
    if s.kv_prefetch:
        sections.append(PREFETCH)
    sections += [SCORES, PV, _qblock(s), _task(s), "}  // namespace", ENTRY]
    sections.append(exports("workspace_bytes(args->u.attention)"))
    return "\n\n".join(sections) + "\n"
