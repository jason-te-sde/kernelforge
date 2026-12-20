#ifndef KF_KERNELS_PACK_H
#define KF_KERNELS_PACK_H

#include <algorithm>
#include <cstdint>

#include "kf/kernels/flaws.h"

namespace kf::k {

// Packs the mc x kc block of A (row-major, leading dimension lda) into ceil(mc/MR) panels of kc
// steps of MR contiguous floats, panel after panel: dst[p*MR*kc + k*MR + i] = A(p*MR + i, k). The
// rows of the last panel beyond mc are zero.
template <int MR>
inline void pack_a(int64_t mc, int64_t kc, const float* a, int64_t lda, float* dst) noexcept {
  for (int64_t row0 = 0; row0 < mc; row0 += MR) {
    const int64_t rows = std::min<int64_t>(MR, mc - row0);
    for (int64_t i = 0; i < MR; ++i) {
      for (int64_t k = 0; k < kc; ++k) {
        dst[k * MR + i] = i < rows ? a[(row0 + i) * lda + k] : 0.0F;
      }
    }
    dst += MR * kc;
  }
}

// Packs the kc x nc block of B (row-major, leading dimension ldb) into ceil(nc/NR) panels of kc
// steps of NR contiguous floats: dst[p*NR*kc + k*NR + j] = B(k, p*NR + j). The columns of the last
// panel beyond nc are zero.
template <int NR>
inline void pack_b(int64_t kc, int64_t nc, const float* b, int64_t ldb, float* dst) noexcept {
  for (int64_t col0 = 0; col0 < nc; col0 += NR) {
    const int64_t cols = std::min<int64_t>(NR, nc - col0);
    for (int64_t k = 0; k < kc; ++k) {
      int64_t row = k;
#if defined(KF_FLAW_PACK_B_STRIDE_SLIP)
      // Flaw: the last k of the panel reads the previous row (in bounds, wrong data).
      if (k == kc - 1 && k > 0) {
        row = k - 1;
      }
#endif
      const float* src = b + row * ldb + col0;
      for (int64_t j = 0; j < NR; ++j) {
        dst[k * NR + j] = j < cols ? src[j] : 0.0F;
      }
    }
    dst += NR * kc;
  }
}

// The same panels for B = transpose(bt), where bt is the nc x kc matrix stored row-major with
// leading dimension ldbt: B(k, j) = bt[j*ldbt + k].
template <int NR>
inline void pack_b_transposed(int64_t kc, int64_t nc, const float* bt, int64_t ldbt,
                              float* dst) noexcept {
  for (int64_t col0 = 0; col0 < nc; col0 += NR) {
    const int64_t cols = std::min<int64_t>(NR, nc - col0);
    for (int64_t j = 0; j < NR; ++j) {
      for (int64_t k = 0; k < kc; ++k) {
        dst[k * NR + j] = j < cols ? bt[(col0 + j) * ldbt + k] : 0.0F;
      }
    }
    dst += NR * kc;
  }
}

}  // namespace kf::k

#endif  // KF_KERNELS_PACK_H
