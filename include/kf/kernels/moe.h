#ifndef KF_KERNELS_MOE_H
#define KF_KERNELS_MOE_H

#include <arm_neon.h>

#include <cstdint>
#include <limits>

#include "kf/kernels/flaws.h"
#include "kf/kernels/gelu.h"

namespace kf::k {

// logits[e] = bias[e] + sum_k x[k] * w_gate[k * experts + e] for one token: x has `d` elements and
// w_gate is [d][experts]. `bias` may be null. The sum runs over k in increasing order whatever the
// caller's partition, so the logits do not depend on the thread count, and it accumulates in
// double: the routing and the weights then agree with the fp64 reference to the rounding of the
// stored float, however long d is (an fp32 sum of 1024 terms is off by about 1e-6, which moves a
// softmax weight by that much).
inline void gate_logits(const float* x, const float* w_gate, const float* bias, int64_t d,
                        int64_t experts, float* logits) noexcept {
  int64_t e = 0;
  for (; e + 4 <= experts; e += 4) {
    float64x2_t low = vdupq_n_f64(0.0);
    float64x2_t high = vdupq_n_f64(0.0);
    if (bias != nullptr) {
      const float32x4_t b = vld1q_f32(bias + e);
      low = vcvt_f64_f32(vget_low_f32(b));
      high = vcvt_high_f64_f32(b);
    }
    for (int64_t k = 0; k < d; ++k) {
      const float32x4_t w = vld1q_f32(w_gate + k * experts + e);
      const double xk = static_cast<double>(x[k]);
      low = vfmaq_n_f64(low, vcvt_f64_f32(vget_low_f32(w)), xk);
      high = vfmaq_n_f64(high, vcvt_high_f64_f32(w), xk);
    }
    vst1q_f32(logits + e, vcombine_f32(vcvt_f32_f64(low), vcvt_f32_f64(high)));
  }
  for (; e < experts; ++e) {
    double acc = bias != nullptr ? static_cast<double>(bias[e]) : 0.0;
    for (int64_t k = 0; k < d; ++k) {
      acc += static_cast<double>(x[k]) * static_cast<double>(w_gate[k * experts + e]);
    }
    logits[e] = static_cast<float>(acc);
  }
}

// The most entries one expert may take. A normal build has no limit. The flaw build caps every
// expert at its fair share, ceil(tokens * top_k / experts), as a layer with capacity factor 1 does,
// and `route` then drops the rest.
inline int64_t route_capacity([[maybe_unused]] int64_t tokens, [[maybe_unused]] int64_t top_k,
                              [[maybe_unused]] int64_t experts) noexcept {
#if defined(KF_FLAW_MOE_DROP_OVERFLOW_TOKENS)
  return (tokens * top_k + experts - 1) / experts;  // Flaw: tokens beyond the share are dropped.
#else
  return std::numeric_limits<int64_t>::max();
#endif
}

// The most experts `route` handles: it keeps one cursor and one limit per expert on the stack.
inline constexpr int64_t kMaxExperts = 64;

// Groups the (token, slot) entries by expert with a counting sort that is stable by token index.
//
// Entry `tk = token * top_k + slot` goes to expert topk_idx[tk]. On return `perm` lists the
// entries expert by expert, in increasing tk within an expert, and expert e owns
// perm[offsets[e] .. offsets[e + 1]). An expert keeps at most `capacity` entries; the others
// follow the kept ones at the end of `perm`, and offsets[experts] is the number kept. `offsets`
// has experts + 1 elements, `perm` has tokens * top_k, and experts is at most kMaxExperts.
inline void route(const int32_t* topk_idx, int64_t tokens, int64_t top_k, int64_t experts,
                  int64_t capacity, int64_t* offsets, int32_t* perm) noexcept {
  const int64_t total = tokens * top_k;
  int64_t cursor[kMaxExperts];
  int64_t limit[kMaxExperts];
  for (int64_t e = 0; e < experts; ++e) {
    cursor[e] = 0;
  }
  for (int64_t tk = 0; tk < total; ++tk) {
    ++cursor[topk_idx[tk]];
  }
  int64_t kept = 0;
  for (int64_t e = 0; e < experts; ++e) {
    const int64_t count = cursor[e];
    offsets[e] = kept;
    cursor[e] = kept;
    kept += count < capacity ? count : capacity;
    limit[e] = kept;
  }
  offsets[experts] = kept;
  int64_t tail = kept;
  for (int64_t tk = 0; tk < total; ++tk) {
    const int64_t e = topk_idx[tk];
    perm[cursor[e] < limit[e] ? cursor[e]++ : tail++] = static_cast<int32_t>(tk);
  }
}

// Zeroes the rows of a [rows][d] buffer that the listed entries name. `route` leaves the dropped
// entries last in `perm`, and a dropped entry's output row is never computed.
inline void clear_rows(float* rows, int64_t d, const int32_t* entries, int64_t count) noexcept {
  for (int64_t i = 0; i < count; ++i) {
    float* row = rows + static_cast<int64_t>(entries[i]) * d;
    for (int64_t j = 0; j < d; ++j) {
      row[j] = 0.0F;
    }
  }
}

// dst[j] = w * src[j] for j in [0, n).
inline void scale_row(float* dst, const float* src, float w, int64_t n) noexcept {
  int64_t j = 0;
  for (; j + 4 <= n; j += 4) {
    vst1q_f32(dst + j, vmulq_n_f32(vld1q_f32(src + j), w));
  }
  for (; j < n; ++j) {
    dst[j] = w * src[j];
  }
}

// y[j] = slots[0][j] + slots[1][j] + ... + slots[top_k - 1][j], added in slot order. `slots` is
// [top_k][d]. The fixed order makes y independent of how the slots were produced (rule R5).
inline void sum_slots(float* y, const float* slots, int64_t top_k, int64_t d) noexcept {
  int64_t j = 0;
  for (; j + 4 <= d; j += 4) {
    float32x4_t acc = vld1q_f32(slots + j);
    for (int64_t s = 1; s < top_k; ++s) {
      acc = vaddq_f32(acc, vld1q_f32(slots + s * d + j));
    }
    vst1q_f32(y + j, acc);
  }
  for (; j < d; ++j) {
    float acc = slots[j];
    for (int64_t s = 1; s < top_k; ++s) {
      acc += slots[s * d + j];
    }
    y[j] = acc;
  }
}

// GELU in place over the m x n rectangle of C that starts at `c` (row stride ldc): the activation
// of the first expert product when it is fused into the GEMM's epilogue.
inline void gelu_rows(float* c, int64_t ldc, int64_t m, int64_t n) noexcept {
  for (int64_t i = 0; i < m; ++i) {
    float* row = c + i * ldc;
    int64_t j = 0;
    for (; j + 4 <= n; j += 4) {
      vst1q_f32(row + j, gelu_tanh_v(vld1q_f32(row + j)));
    }
    for (; j < n; ++j) {
      row[j] = gelu_tanh(row[j]);
    }
  }
}

}  // namespace kf::k

#endif  // KF_KERNELS_MOE_H
