#ifndef KF_KERNELS_EPILOGUE_H
#define KF_KERNELS_EPILOGUE_H

#include <arm_neon.h>

#include <cstdint>

#include "kf/abi.h"
#include "kf/kernels/gelu.h"

namespace kf::k {

// Applies the epilogue to one row of C in place: c[j] = E(c[j], bias[j]) for j in [0, n). `bias`
// is not read for KF_EPI_NONE.
template <kf_epilogue E>
inline void epilogue_row(float* c, const float* bias, int64_t n) noexcept {
  if constexpr (E == KF_EPI_NONE) {
    (void)c;
    (void)bias;
    (void)n;
  } else {
    int64_t j = 0;
    for (; j + 4 <= n; j += 4) {
      float32x4_t v = vaddq_f32(vld1q_f32(c + j), vld1q_f32(bias + j));
      if constexpr (E == KF_EPI_BIAS_GELU) {
        v = gelu_tanh_v(v);
      }
      vst1q_f32(c + j, v);
    }
    for (; j < n; ++j) {
      float v = c[j] + bias[j];
      if constexpr (E == KF_EPI_BIAS_GELU) {
        v = gelu_tanh(v);
      }
      c[j] = v;
    }
  }
}

}  // namespace kf::k

#endif  // KF_KERNELS_EPILOGUE_H
