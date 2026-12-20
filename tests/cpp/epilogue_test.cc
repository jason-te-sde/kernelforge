#include "kf/kernels/epilogue.h"

#include <arm_neon.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "kf/abi.h"
#include "kf/kernels/gelu.h"
#include "runtime/inputs.h"

namespace {

double gelu_double(double x) {
  return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

// The scalar GELU is correctly rounded, so its error is half an ulp of the float result. That is
// below the brief's 2e-7 wherever |result| < 4, and above it from 4 up (half an ulp is 2.4e-7
// there), so the bound is 2e-7 or half an ulp, whichever is larger.
double scalar_allowed(double ref) {
  const float f = static_cast<float>(ref);
  const double ulp = static_cast<double>(std::nextafter(std::fabs(f), INFINITY) - std::fabs(f));
  return std::max(2e-7, 0.5 * ulp * 1.001);
}

TEST(EpilogueTest, GeluMatchesDoubleFormula) {
  double worst_scalar = 0.0;
  double worst_vector = 0.0;
  for (int i = -10000; i <= 10000; i += 4) {
    float x[4];
    for (int lane = 0; lane < 4; ++lane) x[lane] = static_cast<float>((i + lane) * 1e-3);
    float out[4];
    vst1q_f32(out, kf::k::gelu_tanh_v(vld1q_f32(x)));
    for (int lane = 0; lane < 4; ++lane) {
      const double ref = gelu_double(static_cast<double>(x[lane]));
      const double scalar_err = std::fabs(static_cast<double>(kf::k::gelu_tanh(x[lane])) - ref);
      const double vector_err = std::fabs(static_cast<double>(out[lane]) - ref);
      EXPECT_LE(scalar_err, scalar_allowed(ref)) << "scalar at x=" << x[lane];
      EXPECT_LE(vector_err, 2e-6) << "vector at x=" << x[lane];
      worst_scalar = std::max(worst_scalar, scalar_err);
      worst_vector = std::max(worst_vector, vector_err);
    }
  }
  EXPECT_LE(worst_scalar, 2.4e-7);  // half an ulp of a result in [4, 8)
  EXPECT_LE(worst_vector, 2e-6);
}

TEST(EpilogueTest, RowEpiloguesApplyBiasAndGelu) {
  const int64_t n = 11;  // two full vectors and a scalar tail
  std::vector<float> c(static_cast<size_t>(n));
  std::vector<float> bias(static_cast<size_t>(n));
  kf::fill_normal(c, 4, 1, 1.0);
  kf::fill_normal(bias, 4, 3, 1.0);

  std::vector<float> none = c;
  kf::k::epilogue_row<KF_EPI_NONE>(none.data(), bias.data(), n);
  EXPECT_EQ(none, c);

  std::vector<float> biased = c;
  kf::k::epilogue_row<KF_EPI_BIAS>(biased.data(), bias.data(), n);
  std::vector<float> gelu = c;
  kf::k::epilogue_row<KF_EPI_BIAS_GELU>(gelu.data(), bias.data(), n);
  for (size_t j = 0; j < static_cast<size_t>(n); ++j) {
    EXPECT_EQ(biased[j], c[j] + bias[j]);
    const double ref = gelu_double(static_cast<double>(c[j]) + static_cast<double>(bias[j]));
    EXPECT_NEAR(static_cast<double>(gelu[j]), ref, 2e-6) << "column " << j;
  }
}

}  // namespace
