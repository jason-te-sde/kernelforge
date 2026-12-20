#ifndef KF_KERNELS_SOFTMAX_H
#define KF_KERNELS_SOFTMAX_H

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "kf/kernels/exp.h"
#include "kf/kernels/flaws.h"

namespace kf::k {

inline constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// The running state of one softmax row: the largest score seen so far and the sum of
// exp(score - m) over everything folded in. A caller that also keeps a weighted sum of values
// rescales it by the factor online_update returns.
struct RowState {
  float m = kNegInf;
  float l = 0.0F;
};

// exp on four lanes: the polynomial or lane-by-lane libm, chosen at compile time.
template <bool Poly>
inline float32x4_t exp_vec(float32x4_t x) noexcept {
  if constexpr (Poly) {
    return exp_neon_poly(x);
  } else {
    return exp_libm(x);
  }
}

template <bool Poly>
inline float exp_scalar(float x) noexcept {
  if constexpr (Poly) {
    return vgetq_lane_f32(exp_neon_poly(vdupq_n_f32(x)), 0);
  } else {
    return std::exp(x);
  }
}

// How many of the n columns col0 .. col0+n-1 row `row` may attend to under a causal mask: those
// with column <= row, as a prefix of the block.
inline int64_t causal_valid(int64_t row, int64_t col0, int64_t n) noexcept {
  int64_t visible = row - col0 + 1;
#if defined(KF_FLAW_CAUSAL_OFF_BY_ONE)
  visible += 1;  // Flaw: the mask lets column row+1 through.
#endif
  return std::clamp<int64_t>(visible, 0, n);
}

// Folds a block of one row's raw scores s[0..n) into `state`. Only the first `valid` columns
// count; the rest are masked. On return s holds p = exp(scale * s - m) for the valid columns and 0
// for the masked ones, with m the running maximum including this block, and the result is the
// factor alpha = exp(m_old - m) by which the caller must scale what it accumulated from earlier
// blocks (0 for the first block, 1 when the block has no valid column and nothing changed).
template <bool Poly>
inline float online_update(RowState& state, float* s, int64_t n, int64_t valid,
                           float scale) noexcept {
  if (valid <= 0) {
    std::fill(s, s + n, 0.0F);
    return 1.0F;
  }
  const float32x4_t vscale = vdupq_n_f32(scale);
  float32x4_t vmax = vdupq_n_f32(kNegInf);
  int64_t j = 0;
  for (; j + 4 <= valid; j += 4) {
    const float32x4_t x = vmulq_f32(vld1q_f32(s + j), vscale);
    vst1q_f32(s + j, x);
    vmax = vmaxq_f32(vmax, x);
  }
  float block_max = vmaxvq_f32(vmax);
  for (; j < valid; ++j) {
    s[j] *= scale;
    block_max = std::max(block_max, s[j]);
  }

  const float m_new = std::max(state.m, block_max);
  float alpha = exp_scalar<Poly>(state.m - m_new);
#if defined(KF_FLAW_SOFTMAX_NO_RESCALE)
  alpha = 1.0F;  // Flaw: the running sum and the caller's accumulator keep the old maximum.
#endif

  const float32x4_t vm = vdupq_n_f32(m_new);
  float32x4_t vsum = vdupq_n_f32(0.0F);
  j = 0;
  for (; j + 4 <= valid; j += 4) {
    const float32x4_t p = exp_vec<Poly>(vsubq_f32(vld1q_f32(s + j), vm));
    vst1q_f32(s + j, p);
    vsum = vaddq_f32(vsum, p);
  }
  if (j < valid) {
    // The last lanes: pad with -inf, whose exp is exactly 0, so the vector path serves the tail.
    float tail[4] = {kNegInf, kNegInf, kNegInf, kNegInf};
    std::copy(s + j, s + valid, tail);
    const float32x4_t p = exp_vec<Poly>(vsubq_f32(vld1q_f32(tail), vm));
    vst1q_f32(tail, p);
    std::copy(tail, tail + (valid - j), s + j);
    vsum = vaddq_f32(vsum, p);
  }
  std::fill(s + valid, s + n, 0.0F);

  state.l = state.l * alpha + vaddvq_f32(vsum);
  state.m = m_new;
  return alpha;
}

// The softmax of one whole row in place: scale, mask after `valid` columns, subtract the maximum,
// exponentiate and normalise. Masked entries become 0. `valid` must be at least 1.
template <bool Poly>
inline void softmax_row(float* s, int64_t n, int64_t valid, float scale) noexcept {
  RowState state;
  online_update<Poly>(state, s, n, valid, scale);
  const float32x4_t inv = vdupq_n_f32(1.0F / state.l);
  int64_t j = 0;
  for (; j + 4 <= n; j += 4) {
    vst1q_f32(s + j, vmulq_f32(vld1q_f32(s + j), inv));
  }
  for (; j < n; ++j) {
    s[j] *= 1.0F / state.l;
  }
}

}  // namespace kf::k

#endif  // KF_KERNELS_SOFTMAX_H
