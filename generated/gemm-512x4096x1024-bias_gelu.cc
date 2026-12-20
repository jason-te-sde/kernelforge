// kernelforge best-known kernel
// problem: gemm_mlp (gemm-512x4096x1024-bias_gelu)
// schedule_hash: 0f089d8bc971028ec3163f34654438ec8f9ebd8cf26a1baa127d7927690118f3
// schedule: {"fuse_epilogue":false,"inner_order":"jr_ir","k_unroll":1,"kc":128,"kind":"gemm","mc":256,"mr":8,"nc":2048,"nr":8,"outer_order":"jc_ic_pc","pack_a":true,"pack_b":true,"partition":"rows","prefetch":"ab","prefetch_distance":4,"threads":8}

// Emitted by kernelforge for the GEMM schedule
// 0f089d8bc971028ec3163f34654438ec8f9ebd8cf26a1baa127d7927690118f3.
//
// Schedule:
//   mr=8 nr=8 k_unroll=1 prefetch=ab distance=4
//   kc=128 mc=256 nc=2048 outer=jc_ic_pc inner=jr_ir
//   pack_a=true pack_b=true threads=8 partition=rows fuse_epilogue=false

#include <algorithm>
#include <cstdint>

#pragma GCC visibility push(default)
#include "kf/abi.h"
#pragma GCC visibility pop

#include "kf/kernels/edge.h"
#include "kf/kernels/epilogue.h"
#include "kf/kernels/gemm_micro.h"
#include "kf/kernels/pack.h"

namespace {

constexpr int kMr = 8;
constexpr int kNr = 8;
constexpr int kKu = 1;
constexpr int kPf = 3;
constexpr int64_t kPfDistance = 4;
constexpr int64_t kKc = 128;
constexpr int64_t kMc = 256;
constexpr int64_t kNc = 2048;
constexpr int64_t kThreads = 8;
constexpr int64_t kGridRows = 8;
constexpr int64_t kGridCols = 1;
constexpr bool kPackA = true;
constexpr bool kPackB = true;

constexpr int64_t kFloat = sizeof(float);
constexpr int64_t kAlign = 128;

constexpr int64_t ceil_div(int64_t x, int64_t y) { return (x + y - 1) / y; }
constexpr int64_t round_up(int64_t x, int64_t y) { return ceil_div(x, y) * y; }

// Each task packs into its own slice of the workspace: its A block, then its B block.
constexpr int64_t kABytes = round_up(round_up(kMc, kMr) * kKc * kFloat, kAlign);
constexpr int64_t kBBytes = round_up(kKc * round_up(kNc, kNr) * kFloat, kAlign);
constexpr int64_t kTaskBytes = kABytes + kBBytes;
constexpr int64_t kWorkspaceBytes = kTaskBytes == 0 ? 0 : kThreads * kTaskBytes + kAlign;

const kf_kernel_info kInfo = {
    KF_ABI_VERSION,
    KF_OP_GEMM,
    "0f089d8bc971028ec3163f34654438ec8f9ebd8cf26a1baa127d7927690118f3",
    "1",
};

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
  return {row0, std::min(m, row0 + row_chunk), col0, std::min(n, col0 + col_chunk)};
}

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

inline void micro_partial(const kf_gemm_args& g, int64_t m, int64_t n, int64_t kc, const float* a,
                          const float* b, float* c, bool accumulate) noexcept {
  k::micro_kernel_partial<kMr, kNr, kKu, true, true, kPf>(m, n, kc, a, g.k, b, g.n, c, g.n,
                                                          accumulate, kPfDistance);
}

// One mr x nr tile of C, or a partial tile at the edge of the block.
void tile(const kf_gemm_args& g, const CacheBlock& blk, int64_t ir, int64_t jr) noexcept {
  const int64_t m = std::min<int64_t>(kMr, blk.mc - ir);
  const int64_t n = std::min<int64_t>(kNr, blk.nc - jr);
  const int64_t row = blk.ic + ir;
  const int64_t col = blk.jc + jr;
  float* c = g.c + row * g.n + col;
  const bool accumulate = !blk.first;
  const float* a = blk.a + (ir / kMr) * kMr * blk.kc;
  const float* b = blk.b + (jr / kNr) * kNr * blk.kc;
  if (m == kMr && n == kNr) {
    micro(g, blk.kc, a, b, c, accumulate);
  } else {
    micro_partial(g, m, n, blk.kc, a, b, c, accumulate);
  }
}

void macro_kernel(const kf_gemm_args& g, const CacheBlock& blk) noexcept {
  for (int64_t jr = 0; jr < blk.nc; jr += kNr) {
    for (int64_t ir = 0; ir < blk.mc; ir += kMr) {
      tile(g, blk, ir, jr);
    }
  }
}

void run_block(const kf_gemm_args& g, const Block& blk, float* workspace) noexcept {
  float* a_blk = workspace;
  float* b_blk = workspace + kABytes / kFloat;
  for (int64_t jc = blk.col0; jc < blk.col1; jc += kNc) {
    const int64_t nc = std::min(kNc, blk.col1 - jc);
    for (int64_t ic = blk.row0; ic < blk.row1; ic += kMc) {
      const int64_t mc = std::min(kMc, blk.row1 - ic);
      for (int64_t pc = 0; pc < g.k; pc += kKc) {
        const int64_t kc = std::min(kKc, g.k - pc);
        const bool first = pc == 0;
        const bool last = pc + kc == g.k;
        k::pack_b<kNr>(kc, nc, g.b + pc * g.n + jc, g.n, b_blk);
        k::pack_a<kMr>(mc, kc, g.a + ic * g.k + pc, g.k, a_blk);
        macro_kernel(g, {ic, jc, pc, mc, nc, kc, a_blk, b_blk, first, last});
      }
    }
  }
}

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
  run_block(g, blk, job.workspace + t * kTaskBytes / kFloat);
}

// The epilogue as a separate pass over rows, on the same number of tasks.
void run_epilogue_task(void* ctx, int64_t t) noexcept {
  const kf_gemm_args& g = *static_cast<const Job*>(ctx)->g;
  const int64_t chunk = ceil_div(g.m, kThreads);
  const int64_t row1 = std::min(g.m, (t + 1) * chunk);
  for (int64_t row = std::min(g.m, t * chunk); row < row1; ++row) {
    apply_epilogue(g, g.c + row * g.n, 0, 1, g.n);
  }
}

float* aligned(void* workspace) noexcept {
  const uintptr_t mask = static_cast<uintptr_t>(kAlign) - 1;
  return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(workspace) + mask) & ~mask);
}

}  // namespace

extern "C" int kf_kernel_v1(const kf_args* args, kf_pool* pool, const kf_pool_api* api) {
  if (args == nullptr || api == nullptr || args->op != KF_OP_GEMM) {
    return 1;
  }
  if (args->workspace_bytes < kWorkspaceBytes) {
    return 2;
  }
  Job job{&args->u.gemm, aligned(args->workspace)};
  api->parallel_for(pool, kThreads, run_task, &job);
  if (args->u.gemm.epilogue != KF_EPI_NONE) {
    api->parallel_for(pool, kThreads, run_epilogue_task, &job);
  }
  return 0;
}

extern "C" const kf_kernel_info* kf_kernel_info_v1(void) { return &kInfo; }

extern "C" int64_t kf_workspace_bytes_v1(const kf_args*) { return kWorkspaceBytes; }
