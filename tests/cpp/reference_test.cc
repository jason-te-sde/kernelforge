#include "runtime/reference.h"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "runtime/error.h"

namespace {

TEST(ReferenceTest, HandComputed2x2x2) {
  const float a[] = {1, 2, 3, 4};
  const float b[] = {5, 6, 7, 8};
  std::vector<double> c(4);
  kf::gemm_reference({2, 2, 2, KF_EPI_NONE}, a, b, nullptr, c);
  EXPECT_EQ(c, (std::vector<double>{19, 22, 43, 50}));
}

TEST(ReferenceTest, BiasAndGeluAreAppliedInDouble) {
  const float a[] = {1, 2, 3, 4};
  const float b[] = {5, 6, 7, 8};
  const float bias[] = {-19, 0};
  std::vector<double> biased(4);
  kf::gemm_reference({2, 2, 2, KF_EPI_BIAS}, a, b, bias, biased);
  EXPECT_EQ(biased, (std::vector<double>{0, 22, 24, 50}));

  std::vector<double> gelu(4);
  kf::gemm_reference({2, 2, 2, KF_EPI_BIAS_GELU}, a, b, bias, gelu);
  for (size_t i = 0; i < 4; ++i) {
    const double x = biased[i];
    const double want =
        0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
    EXPECT_EQ(gelu[i], want);
  }
  EXPECT_EQ(gelu[0], 0.0);
}

TEST(ReferenceTest, AbsProductUsesMagnitudes) {
  const float a[] = {1, -2, 3, -4};
  const float b[] = {5, -6, -7, 8};
  std::vector<double> out(4);
  kf::gemm_abs_product({2, 2, 2, KF_EPI_NONE}, a, b, out);
  EXPECT_EQ(out, (std::vector<double>{19, 22, 43, 50}));
}

TEST(ReferenceTest, RejectsBadInputsByName) {
  const float a[] = {1, 2, 3, 4};
  std::vector<double> small(3);
  EXPECT_THROW(kf::gemm_reference({2, 2, 2, KF_EPI_NONE}, a, a, nullptr, small), kf::Error);
  std::vector<double> c(4);
  EXPECT_THROW(kf::gemm_reference({2, 2, 2, KF_EPI_BIAS}, a, a, nullptr, c), kf::Error);
  EXPECT_THROW(kf::gemm_reference({0, 2, 2, KF_EPI_NONE}, a, a, nullptr, c), kf::Error);
}

}  // namespace
