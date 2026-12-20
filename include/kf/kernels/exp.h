#ifndef KF_KERNELS_EXP_H
#define KF_KERNELS_EXP_H

#include <arm_neon.h>

#include <cmath>
#include <cstdint>

namespace kf::k {

// exp(x) on four lanes: the Cephes expf scheme. x = n*ln2 + r with |r| <= ln2/2, where ln2 is
// split in two parts so that n*ln2 is exact, then exp(r) = 1 + r + r^2 * P(r) with a degree-5
// polynomial P, and the result is scaled by 2^n. The scale is applied as 2^(n/2) twice, so that
// n = 128 (inputs just below ln(FLT_MAX)) does not overflow the exponent field before the product
// does. The relative error is below 4.8e-7 (4 ulp) on [-87.3, 88.7]. Inputs above ln(FLT_MAX)
// give +inf and inputs below -103.97 give 0, as std::exp does.
inline float32x4_t exp_neon_poly(float32x4_t x) noexcept {
  constexpr float kLog2e = 1.44269504088896341F;
  constexpr float kLn2Hi = 0.693359375F;
  constexpr float kLn2Lo = -2.12194440e-4F;
  constexpr float kHiCut = 89.0F;    // beyond ln(FLT_MAX) = 88.7228; clamping keeps n <= 128
  constexpr float kLoCut = -104.0F;  // below this the result is below half the smallest denormal
  constexpr float kUnderflow = -103.9721F;

  const uint32x4_t underflow = vcltq_f32(x, vdupq_n_f32(kUnderflow));
  float32x4_t xc = vminq_f32(x, vdupq_n_f32(kHiCut));
  xc = vmaxq_f32(xc, vdupq_n_f32(kLoCut));

  const float32x4_t n = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5F), xc, vdupq_n_f32(kLog2e)));
  float32x4_t r = vfmsq_f32(xc, n, vdupq_n_f32(kLn2Hi));
  r = vfmsq_f32(r, n, vdupq_n_f32(kLn2Lo));

  float32x4_t p = vdupq_n_f32(1.9875691500e-4F);
  p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3F), p, r);
  p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3F), p, r);
  p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2F), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1F), p, r);
  p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1F), p, r);
  const float32x4_t r2 = vmulq_f32(r, r);
  const float32x4_t y = vaddq_f32(vfmaq_f32(r, p, r2), vdupq_n_f32(1.0F));

  const int32x4_t ni = vcvtq_s32_f32(n);
  const int32x4_t n1 = vshrq_n_s32(ni, 1);
  const int32x4_t n2 = vsubq_s32(ni, n1);
  const int32x4_t bias = vdupq_n_s32(127);
  const float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, bias), 23));
  const float32x4_t s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, bias), 23));
  const float32x4_t result = vmulq_f32(vmulq_f32(y, s1), s2);

  return vbslq_f32(underflow, vdupq_n_f32(0.0F), result);
}

// exp(x) lane by lane with std::exp: the reference the polynomial is traded against.
inline float32x4_t exp_libm(float32x4_t x) noexcept {
  float in[4];
  vst1q_f32(in, x);
  float out[4];
  for (int lane = 0; lane < 4; ++lane) {
    out[lane] = std::exp(in[lane]);
  }
  return vld1q_f32(out);
}

}  // namespace kf::k

#endif  // KF_KERNELS_EXP_H
