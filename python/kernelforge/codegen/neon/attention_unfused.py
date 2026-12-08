"""Emits the translation unit of the unfused attention baseline (rule R6).

One head at a time: the L x L scores of the head are materialised in the workspace, then

    S = Q K^T         a GEMM built from the schedule's blocking (K^T is packed by
                      pack_b_transposed, so that product always packs both operands)
    P = softmax(S)    a NEON pass over the rows of S, one task per chunk of rows, exp through libm
    O = P V           the same GEMM, with the operands as the schedule says

Both products and the softmax pass run on the `threads` tasks of the GEMM schedule. The GEMM text
comes from the GEMM generator, each in its own namespace.
"""

from __future__ import annotations

from kernelforge.codegen.neon.common import (
    GENERATOR_VERSIONS,
    block,
    check_kind_flaw,
    exports,
    info_block,
)
from kernelforge.codegen.neon.gemm import gemm_sections, schedule_comment
from kernelforge.schedule.types import UnfusedAttentionSchedule
from kernelforge.schedule.validate import ValidatedSchedule

INCLUDES = block(
    """
    #include <algorithm>
    #include <cmath>
    #include <cstdint>

    #pragma GCC visibility push(default)
    #include "kf/abi.h"
    #pragma GCC visibility pop

    #include "kf/kernels/edge.h"
    #include "kf/kernels/epilogue.h"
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
    constexpr int64_t kThreads = scores_product::kThreads;

    constexpr int64_t ceil_div(int64_t x, int64_t y) { return (x + y - 1) / y; }
    constexpr int64_t round_up(int64_t x, int64_t y) { return ceil_div(x, y) * y; }

    // The workspace holds one head's scores, then the packing slices of the two products. Each
    // product's size includes its own alignment slack.
    int64_t scores_bytes(int64_t length) noexcept { return round_up(length * length * kFloat, kAlign); }

    int64_t workspace_bytes(const kf_attention_args& a) noexcept {
      return kAlign + scores_bytes(a.seq_len) + scores_product::kWorkspaceBytes +
             output_product::kWorkspaceBytes;
    }

    struct SoftmaxJob {
      float* s;
      int64_t length;
      float scale;
      bool causal;
    };

    // Rows [t*chunk, (t+1)*chunk) of the score matrix: scale, mask, subtract the maximum,
    // exponentiate with libm and normalise.
    void softmax_task(void* ctx, int64_t t) noexcept {
      const SoftmaxJob& job = *static_cast<const SoftmaxJob*>(ctx);
      const int64_t chunk = ceil_div(job.length, kThreads);
      const int64_t row1 = std::min(job.length, (t + 1) * chunk);
      for (int64_t row = std::min(job.length, t * chunk); row < row1; ++row) {
        const int64_t valid = job.causal ? k::causal_valid(row, 0, job.length) : job.length;
        k::softmax_row<false>(job.s + row * job.length, job.length, valid, job.scale);
      }
    }
    """
)

ENTRY = block(
    """
    extern "C" int kf_kernel_v1(const kf_args* args, kf_pool* pool, const kf_pool_api* api) {
      if (args == nullptr || api == nullptr || args->op != KF_OP_ATTENTION) {
        return 1;
      }
      const kf_attention_args& a = args->u.attention;
      if (args->workspace_bytes < workspace_bytes(a)) {
        return 2;
      }
      const int64_t length = a.seq_len;
      const int64_t d = a.head_dim;
      float* scores = scores_product::aligned(args->workspace);
      float* scores_workspace = scores + scores_bytes(length) / kFloat;
      float* output_workspace =
          output_product::aligned(scores_workspace + scores_product::kWorkspaceBytes / kFloat);
      SoftmaxJob softmax{scores, length, static_cast<float>(1.0 / std::sqrt(static_cast<double>(d))),
                         a.causal != 0};
      for (int64_t h = 0; h < a.heads; ++h) {
        const int64_t offset = h * length * d;
        const kf_gemm_args s_args{length,       length,       d,       KF_EPI_NONE,
                                  a.q + offset, a.k + offset, nullptr, scores};
        scores_product::Job s_job{&s_args, scores_workspace};
        api->parallel_for(pool, kThreads, scores_product::run_task, &s_job);
        api->parallel_for(pool, kThreads, softmax_task, &softmax);
        const kf_gemm_args o_args{length,       d,       length,      KF_EPI_NONE, scores,
                                  a.v + offset, nullptr, a.o + offset};
        output_product::Job o_job{&o_args, output_workspace};
        api->parallel_for(pool, kThreads, output_product::run_task, &o_job);
      }
      return 0;
    }
    """
)


# The one flaw that breaks this kernel: each row is one softmax block, so there is nothing to
# rescale.
FLAWS = ("causal_off_by_one",)


def _includes_and_products(s: UnfusedAttentionSchedule) -> list[str]:
    scores_schedule = s.gemm.model_copy(update={"pack_a": True, "pack_b": True})
    sections: list[str] = []
    for name, schedule, transposed in (
        ("scores_product", scores_schedule, True),
        ("output_product", s.gemm, False),
    ):
        sections.append(f"namespace {name} {{")
        sections += gemm_sections(schedule, transposed_b=transposed)
        sections.append(f"}}  // namespace {name}")
    return sections


def generate_attention_unfused(vs: ValidatedSchedule, flaw: str | None = None) -> str:
    """The source text of the kernel for a validated unfused attention schedule.

    The one flaw this kernel can carry, causal_off_by_one, lives in softmax.h and is switched on
    by the compiler flag alone, so `flaw` does not change the text.
    """
    check_kind_flaw(flaw, FLAWS, "attention_unfused")
    s = vs.schedule
    assert isinstance(s, UnfusedAttentionSchedule)
    banner = [
        "// Emitted by kernelforge for the unfused attention schedule",
        f"// {vs.hash}.",
        "//",
        "// GEMM schedule of both products:",
        schedule_comment(s.gemm),
    ]
    if flaw is not None:
        banner += ["//", f"// DELIBERATE FLAW: {flaw}. This kernel is wrong on purpose."]
    products = _includes_and_products(s)
    sections = [
        "\n".join(banner),
        INCLUDES,
        "namespace {",
        info_block("KF_OP_ATTENTION", vs.hash, GENERATOR_VERSIONS["attention_unfused"]),
        *products,
        HELPERS,
        "}  // namespace",
        ENTRY,
        exports("workspace_bytes(args->u.attention)"),
    ]
    return "\n\n".join(sections) + "\n"
