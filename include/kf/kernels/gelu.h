#ifndef KF_KERNELS_GELU_H
#define KF_KERNELS_GELU_H

#include <arm_neon.h>

#include <cmath>

#include "kf/kernels/exp.h"
#include "kf/kernels/flaws.h"

namespace kf::k {

// GELU with the tanh approximation: 0.5 x (1 + tanh(sqrt(2/pi) (x + c x^3))).
inline constexpr double kGeluSqrt2OverPi = 0.7978845608028654;
#if defined(KF_FLAW_GELU_WRONG_CONSTANT)
inline constexpr double kGeluCubic = 0.44715;  // flaw: the real constant is 0.044715
#else
inline constexpr double kGeluCubic = 0.044715;
#endif

// The scalar form, evaluated in double and rounded once, so that it is within half an ulp of the
// formula: it serves the scalar tail of a row.
inline float gelu_tanh(float x) noexcept {
  const double v = static_cast<double>(x);
  return static_cast<float>(0.5 * v *
                            (1.0 + std::tanh(kGeluSqrt2OverPi * (v + kGeluCubic * v * v * v))));
}

// Four lanes. tanh(y) is computed as 1 - 2 / (exp(2y) + 1), with exp_neon_poly for the exponential:
// exp overflowing to +inf gives tanh = 1 and exp underflowing to 0 gives tanh = -1, so the
// function is defined for every finite input.
inline float32x4_t gelu_tanh_v(float32x4_t x) noexcept {
  const float32x4_t x2 = vmulq_f32(x, x);
  const float32x4_t cubic =
      vmulq_f32(x, vmulq_f32(x2, vdupq_n_f32(static_cast<float>(kGeluCubic))));
  const float32x4_t y =
      vmulq_f32(vdupq_n_f32(static_cast<float>(kGeluSqrt2OverPi)), vaddq_f32(x, cubic));
  const float32x4_t e = exp_neon_poly(vaddq_f32(y, y));
  const float32x4_t t =
      vsubq_f32(vdupq_n_f32(1.0F), vdivq_f32(vdupq_n_f32(2.0F), vaddq_f32(e, vdupq_n_f32(1.0F))));
  return vmulq_f32(vmulq_f32(vdupq_n_f32(0.5F), x), vaddq_f32(vdupq_n_f32(1.0F), t));
}

}  // namespace kf::k

#endif  // KF_KERNELS_GELU_H
