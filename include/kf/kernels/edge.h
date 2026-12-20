#ifndef KF_KERNELS_EDGE_H
#define KF_KERNELS_EDGE_H

#include <cstddef>
#include <cstdint>

#include "kf/kernels/flaws.h"
#include "kf/kernels/gemm_micro.h"

namespace kf::k {

// C[m x n] (+)= A[m x kc] * B[kc x n] for a partial tile of unpacked, row-major operands, in plain
// scalar code. accumulate=false overwrites C.
inline void edge_tile(int64_t m, int64_t n, int64_t kc, const float* a, int64_t lda, const float* b,
                      int64_t ldb, float* c, int64_t ldc, bool accumulate) noexcept {
#if defined(KF_FLAW_GEMM_EDGE_TILE_SKIP)
  // Flaw: a partial tile is dropped. The function does not know its caller's MR; 16 is the largest
  // of the valid micro shapes, so the flaw fires for every partial tile of every schedule.
  if (m < 16) {
    return;
  }
#endif
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      float sum = 0.0F;
      for (int64_t k = 0; k < kc; ++k) {
        sum += a[i * lda + k] * b[k * ldb + j];
      }
      c[i * ldc + j] = accumulate ? c[i * ldc + j] + sum : sum;
    }
  }
}

// A partial tile of packed operands: the full micro-kernel writes an MR x NR stack tile, and the
// valid m x n region is copied (or added) to C. The packed panels hold zeros beyond m and n, which
// is why both operands must be packed: unpacked partial tiles go through edge_tile.
template <int MR, int NR, int KU, bool PackedA, bool PackedB, int PF>
inline void micro_kernel_partial(int64_t m, int64_t n, int64_t kc, const float* a, int64_t lda,
                                 const float* b, int64_t ldb, float* c, int64_t ldc,
                                 bool accumulate, int64_t pf_distance) noexcept {
  static_assert(PackedA && PackedB, "a partial tile of unpacked operands goes through edge_tile");
  float tile[static_cast<std::size_t>(MR) * static_cast<std::size_t>(NR)];
  micro_kernel<MR, NR, KU, PackedA, PackedB, PF>(kc, a, lda, b, ldb, tile, NR, false, pf_distance);
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      const float v = tile[i * NR + j];
      c[i * ldc + j] = accumulate ? c[i * ldc + j] + v : v;
    }
  }
}

}  // namespace kf::k

#endif  // KF_KERNELS_EDGE_H
