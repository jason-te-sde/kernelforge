#include "runtime/reference.h"

#include <cmath>
#include <cstddef>
#include <string>

#include "runtime/error.h"

namespace kf {
namespace {

void check_desc(const GemmDesc& desc, size_t out_size, const char* out_name) {
  if (desc.m <= 0 || desc.n <= 0 || desc.k <= 0) {
    throw Error("gemm shape must be positive, got m=" + std::to_string(desc.m) +
                " n=" + std::to_string(desc.n) + " k=" + std::to_string(desc.k));
  }
  const size_t want = static_cast<size_t>(desc.m) * static_cast<size_t>(desc.n);
  if (out_size != want) {
    throw Error(std::string(out_name) + " has " + std::to_string(out_size) +
                " elements, but m*n is " + std::to_string(want));
  }
}

// out = A * B, or |A| * |B|, in double with the sum over k in increasing order.
template <bool Abs>
void product(const GemmDesc& desc, const float* a, const float* b, std::span<double> out) {
  const size_t n = static_cast<size_t>(desc.n);
  for (size_t i = 0; i < static_cast<size_t>(desc.m); ++i) {
    double* row = out.data() + i * n;
    for (size_t j = 0; j < n; ++j) row[j] = 0.0;
    for (size_t k = 0; k < static_cast<size_t>(desc.k); ++k) {
      double aik = static_cast<double>(a[i * static_cast<size_t>(desc.k) + k]);
      if constexpr (Abs) aik = std::fabs(aik);
      const float* brow = b + k * n;
      for (size_t j = 0; j < n; ++j) {
        const double bkj = static_cast<double>(brow[j]);
        row[j] += aik * (Abs ? std::fabs(bkj) : bkj);
      }
    }
  }
}

}  // namespace

void gemm_reference(const GemmDesc& desc, const float* a, const float* b, const float* bias,
                    std::span<double> c) {
  check_desc(desc, c.size(), "c");
  if (desc.epi != KF_EPI_NONE && bias == nullptr) {
    throw Error("bias is required for a bias epilogue but is null");
  }
  product<false>(desc, a, b, c);
  if (desc.epi == KF_EPI_NONE) return;
  const size_t n = static_cast<size_t>(desc.n);
  for (size_t i = 0; i < static_cast<size_t>(desc.m); ++i) {
    for (size_t j = 0; j < n; ++j) {
      double x = c[i * n + j] + static_cast<double>(bias[j]);
      if (desc.epi == KF_EPI_BIAS_GELU) {
        x = 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
      }
      c[i * n + j] = x;
    }
  }
}

void gemm_abs_product(const GemmDesc& desc, const float* a, const float* b, std::span<double> out) {
  check_desc(desc, out.size(), "out");
  product<true>(desc, a, b, out);
}

}  // namespace kf
