#ifndef KF_KERNELS_TOPK_H
#define KF_KERNELS_TOPK_H

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "kf/kernels/flaws.h"

namespace kf::k {

// The K largest of the `experts` logits of one token and the softmax over those K.
//
// `idx` receives the selected expert numbers, the largest logit first. Equal logits go to the
// lower expert number, so the choice does not depend on how the scan is organised. `w` receives
// exp(l_s - l_0) / sum_t exp(l_t - l_0) for the selected logits l_0 >= l_1 >= ...: the weights
// are computed in double and rounded once, and they sum to 1 whatever the logits' magnitude.
// Needs experts >= K; the caller checks.
template <int K>
inline void topk_softmax(const float* logits, int64_t experts, int32_t* idx, float* w) noexcept {
  static_assert(K >= 1 && K <= 8, "K selected experts live in a small stack array");
  for (int64_t s = 0; s < K; ++s) {
    int64_t best = -1;
    for (int64_t j = 0; j < experts; ++j) {
      bool taken = false;
      for (int64_t t = 0; t < s; ++t) {
        taken = taken || idx[t] == j;
      }
      if (taken) {
        continue;
      }
#if defined(KF_FLAW_TOPK_UNSTABLE_TIE)
      // Flaw: a later expert wins a tie.
      if (best < 0 || logits[j] >= logits[best]) {
        best = j;
      }
#else
      if (best < 0 || logits[j] > logits[best]) {
        best = j;
      }
#endif
    }
    idx[s] = static_cast<int32_t>(best);
  }
  const double top = static_cast<double>(logits[idx[0]]);
  double e[static_cast<std::size_t>(K)];
  double sum = 0.0;
  for (int64_t s = 0; s < K; ++s) {
    e[s] = std::exp(static_cast<double>(logits[idx[s]]) - top);
    sum += e[s];
  }
  for (int64_t s = 0; s < K; ++s) {
    w[s] = static_cast<float>(e[s] / sum);
  }
}

}  // namespace kf::k

#endif  // KF_KERNELS_TOPK_H
