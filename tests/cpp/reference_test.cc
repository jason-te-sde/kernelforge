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

TEST(AttentionReferenceTest, HandComputedTwoRows) {
  // d = 1, so the scale is 1: scores are q_i * k_j.
  const float q[] = {1, 2};
  const float k[] = {0, 1};
  const float v[] = {10, 20};
  std::vector<double> o(2);
  kf::attention_reference({1, 2, 1, false}, q, k, v, o);
  const double e1 = std::exp(1.0);
  const double e2 = std::exp(2.0);
  EXPECT_NEAR(o[0], (10.0 + 20.0 * e1) / (1.0 + e1), 1e-13);
  EXPECT_NEAR(o[1], (10.0 + 20.0 * e2) / (1.0 + e2), 1e-13);

  kf::attention_reference({1, 2, 1, true}, q, k, v, o);
  EXPECT_EQ(o[0], 10.0);  // row 0 sees only column 0
  EXPECT_NEAR(o[1], (10.0 + 20.0 * e2) / (1.0 + e2), 1e-13);
}

TEST(AttentionReferenceTest, ScalesByOneOverRootD) {
  // d = 4, one head, two rows: row 0 of Q is all ones, so its scores are dot(k_j) / 2.
  const float q[] = {1, 1, 1, 1, 0, 0, 0, 0};
  const float k[] = {2, 2, 2, 2, 0, 0, 0, 0};
  const float v[] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<double> o(8);
  kf::attention_reference({1, 2, 4, false}, q, k, v, o);
  // Row 0 scores: 8/2 = 4 and 0; weights e^4/(1+e^4) and 1/(1+e^4); v rows are (1,0,0,0) and 0.
  EXPECT_NEAR(o[0], std::exp(4.0) / (1.0 + std::exp(4.0)), 1e-13);
}

TEST(AttentionReferenceTest, HeadsAreIndependent) {
  const float q[] = {1, 1};
  const float k[] = {0, 0};
  const float v[] = {3, 7};
  std::vector<double> o(2);
  kf::attention_reference({2, 1, 1, false}, q, k, v, o);
  EXPECT_EQ(o, (std::vector<double>{3, 7}));
}

TEST(AttentionReferenceTest, RejectsBadInputsByName) {
  const float x[] = {1, 2, 3, 4};
  std::vector<double> small(1);
  EXPECT_THROW(kf::attention_reference({1, 2, 2, false}, x, x, x, small), kf::Error);
  std::vector<double> o(4);
  EXPECT_THROW(kf::attention_reference({0, 2, 2, false}, x, x, x, o), kf::Error);
  EXPECT_THROW(kf::attention_reference({1, 2, 0, false}, x, x, x, o), kf::Error);
}

}  // namespace
