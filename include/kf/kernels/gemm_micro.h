#ifndef KF_KERNELS_GEMM_MICRO_H
#define KF_KERNELS_GEMM_MICRO_H

#include <arm_neon.h>

#include <array>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "kf/kernels/flaws.h"

namespace kf::k {

// The (mr, nr) register tiles that fit the 32 NEON registers: mr*nr/4 accumulators, nr/4 vectors
// of B and ceil(mr/4) vectors of A must total at most 32.
inline constexpr std::array<std::pair<int, int>, 10> kValidMicroShapes = {
    {{4, 4}, {4, 8}, {4, 12}, {4, 16}, {8, 4}, {8, 8}, {8, 12}, {12, 4}, {12, 8}, {16, 4}}};

namespace detail {

// Calls f(std::integral_constant<int, I>{}) for I = 0 .. N-1, so that the body sees I as a
// compile-time constant (NEON lane operands must be) and the loop is fully unrolled.
template <int N, class F>
inline void static_for(F&& f) noexcept {
  [&]<int... I>(std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
  }(std::make_integer_sequence<int, N>{});
}

}  // namespace detail

// C[MR x NR] (+)= A[MR x kc] * B[kc x NR], with MR x NR/4 vector accumulators held in registers for
// the whole k loop and one NEON FMA per accumulator per k step.
//
//   PackedA: A is kc steps of MR contiguous floats (lda is ignored); otherwise row-major with lda.
//   PackedB: B is kc steps of NR contiguous floats (ldb is ignored); otherwise row-major with ldb.
//   KU:      the k loop is unrolled KU steps, with a remainder loop for the last kc % KU steps.
//   PF:      bit 0 prefetches A and bit 1 prefetches B, pf_distance k steps ahead.
//   accumulate=false overwrites C; true adds the product to it.
// C is row-major with ldc. MR must be a multiple of 4 when A is packed, and NR a multiple of 4.
template <int MR, int NR, int KU, bool PackedA, bool PackedB, int PF>
inline void micro_kernel(int64_t kc, const float* a, int64_t lda, const float* b, int64_t ldb,
                         float* c, int64_t ldc, bool accumulate, int64_t pf_distance) noexcept {
  static_assert(MR >= 1 && NR % 4 == 0 && NR >= 4, "NR must be a multiple of 4");
  static_assert(!PackedA || MR % 4 == 0, "a packed A panel is loaded as vectors of 4 rows");
  static_assert(KU >= 1, "KU must be positive");
  constexpr int kVecs = NR / 4;
  constexpr bool kPrefetchA = (static_cast<unsigned>(PF) & 1U) != 0U;
  constexpr bool kPrefetchB = (static_cast<unsigned>(PF) & 2U) != 0U;

  float32x4_t acc[MR][kVecs];
  detail::static_for<MR>([&](auto i) {
    detail::static_for<kVecs>(
        [&](auto j) { acc[decltype(i)::value][decltype(j)::value] = vdupq_n_f32(0.0F); });
  });

  auto step = [&](int64_t k) {
    const float* bp = PackedB ? b + k * NR : b + k * ldb;
    float32x4_t bv[kVecs];
    detail::static_for<kVecs>([&](auto j) {
      constexpr int64_t kJ = decltype(j)::value;
      bv[kJ] = vld1q_f32(bp + 4 * kJ);
    });

    if constexpr (PackedA) {
      const float* ap = a + k * MR;
      detail::static_for<MR / 4>([&](auto q) {
        constexpr int64_t kQ = decltype(q)::value;
        const float32x4_t av = vld1q_f32(ap + 4 * kQ);
        detail::static_for<4>([&](auto l) {
          constexpr int kLane = decltype(l)::value;
          detail::static_for<kVecs>([&](auto j) {
            constexpr int64_t kJ = decltype(j)::value;
            acc[kQ * 4 + kLane][kJ] = vfmaq_laneq_f32(acc[kQ * 4 + kLane][kJ], bv[kJ], av, kLane);
          });
        });
      });
    } else {
      detail::static_for<MR>([&](auto i) {
        constexpr int64_t kI = decltype(i)::value;
        const float32x4_t av = vdupq_n_f32(a[kI * lda + k]);
        detail::static_for<kVecs>([&](auto j) {
          constexpr int64_t kJ = decltype(j)::value;
          acc[kI][kJ] = vfmaq_f32(acc[kI][kJ], bv[kJ], av);
        });
      });
    }

    if constexpr (kPrefetchA) {
      if constexpr (PackedA) {
        __builtin_prefetch(a + (k + pf_distance) * MR);
      } else if ((k + pf_distance) % 16 == 0) {  // one cache line of a row holds 16 floats
        detail::static_for<MR>([&](auto i) {
          constexpr int64_t kI = decltype(i)::value;
          __builtin_prefetch(a + kI * lda + k + pf_distance);
        });
      }
    }
    if constexpr (kPrefetchB) {
      __builtin_prefetch(PackedB ? b + (k + pf_distance) * NR : b + (k + pf_distance) * ldb);
    }
  };

  const int64_t unrolled_end = kc - kc % KU;
  int64_t k = 0;
  for (; k < unrolled_end; k += KU) {
    detail::static_for<KU>([&](auto u) { step(k + decltype(u)::value); });
  }
  int64_t tail_end = kc;
#if defined(KF_FLAW_GEMM_DROP_K_TAIL)
  if (kc % KU != 0) {
    --tail_end;  // flaw: the last step of the remainder is skipped
  }
#endif
  for (; k < tail_end; ++k) {
    step(k);
  }

  detail::static_for<MR>([&](auto i) {
    constexpr int64_t kI = decltype(i)::value;
    detail::static_for<kVecs>([&](auto j) {
      constexpr int64_t kJ = decltype(j)::value;
      float* cp = c + kI * ldc + 4 * kJ;
      vst1q_f32(cp, accumulate ? vaddq_f32(acc[kI][kJ], vld1q_f32(cp)) : acc[kI][kJ]);
    });
  });
}

}  // namespace kf::k

#endif  // KF_KERNELS_GEMM_MICRO_H
