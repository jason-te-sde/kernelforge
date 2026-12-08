#include "runtime/reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "runtime/error.h"
#include "runtime/validation_run.h"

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

// Two tokens, two experts, k = 1, d = 1, d_ff = 1: the expert is the larger logit, and the
// output is w * gelu(x w1) w2 with w = 1.
TEST(MoeReferenceTest, HandComputedOneSlot) {
  const kf::MoeDesc desc{2, 1, 1, 2, 1, kf::MoeSkew::kNone};
  const float x[] = {2.0F, -1.0F};
  const float w_gate[] = {1.0F, -1.0F};  // logits: token 0 -> (2, -2), token 1 -> (-1, 1)
  const float w1[] = {1.0F, 0.5F};       // [expert][d][d_ff]
  const float w2[] = {3.0F, 4.0F};       // [expert][d_ff][d]
  const kf::MoeReference ref = kf::moe_reference(desc, x, w_gate, nullptr, w1, w2);
  ASSERT_EQ(ref.topk_idx, (std::vector<int32_t>{0, 1}));
  EXPECT_EQ(ref.topk_w, (std::vector<double>{1.0, 1.0}));
  const auto gelu = [](double v) {
    return 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
  };
  EXPECT_NEAR(ref.y[0], gelu(2.0) * 3.0, 1e-13);
  EXPECT_NEAR(ref.y[1], gelu(-0.5) * 4.0, 1e-13);
}

TEST(MoeReferenceTest, TiesGoToTheLowerIndexAndWeightsAreASoftmax) {
  const kf::MoeDesc desc{1, 1, 1, 4, 2, kf::MoeSkew::kNone};
  const float x[] = {1.0F};
  const float w_gate[] = {1.0F, 3.0F, 3.0F, 0.0F};
  const float w1[] = {1.0F, 1.0F, 1.0F, 1.0F};
  const float w2[] = {1.0F, 10.0F, 100.0F, 1000.0F};
  const kf::MoeReference ref = kf::moe_reference(desc, x, w_gate, nullptr, w1, w2);
  EXPECT_EQ(ref.topk_idx, (std::vector<int32_t>{1, 2}));
  EXPECT_NEAR(ref.topk_w[0], 0.5, 1e-15);
  EXPECT_NEAR(
      ref.y[0],
      0.5 * (10.0 + 100.0) * (0.5 * 1.0 * (1.0 + std::tanh(0.7978845608028654 * (1.0 + 0.044715)))),
      1e-12);
}

TEST(MoeReferenceTest, GateBiasShiftsTheRouting) {
  const kf::MoeDesc desc{1, 1, 1, 2, 1, kf::MoeSkew::kNone};
  const float x[] = {1.0F};
  const float w_gate[] = {1.0F, 0.9F};
  const float w1[] = {1.0F, 1.0F};
  const float w2[] = {1.0F, 2.0F};
  EXPECT_EQ(kf::moe_reference(desc, x, w_gate, nullptr, w1, w2).topk_idx[0], 0);
  const float bias[] = {0.0F, 0.5F};
  EXPECT_EQ(kf::moe_reference(desc, x, w_gate, bias, w1, w2).topk_idx[0], 1);
}

TEST(MoeReferenceTest, RejectsBadShapesByName) {
  const float x[] = {1.0F};
  EXPECT_THROW(kf::moe_reference({0, 1, 1, 2, 1, kf::MoeSkew::kNone}, x, x, nullptr, x, x),
               kf::Error);
  EXPECT_THROW(kf::moe_reference({1, 1, 1, 2, 3, kf::MoeSkew::kNone}, x, x, nullptr, x, x),
               kf::Error);  // top_k above the experts
}

TEST(MoeInputsTest, ScalingFollowsRuleR4AndTheGateBiasFollowsTheSkew) {
  const kf::MoeDesc desc{64, 256, 64, 8, 2, kf::MoeSkew::kHalfToOne};
  const kf::MoeInputs in = kf::make_moe_inputs(desc, 3);
  const auto stddev = [](const std::vector<float>& v) {
    double sum = 0.0;
    for (const float f : v) sum += double(f) * double(f);
    return std::sqrt(sum / double(v.size()));
  };
  EXPECT_NEAR(stddev(in.x), 1.0, 0.05);
  EXPECT_NEAR(stddev(in.w_gate), 1.0 / 16.0, 0.05 / 16.0);
  EXPECT_NEAR(stddev(in.w1), 1.0 / 16.0, 0.05 / 16.0);
  EXPECT_NEAR(stddev(in.w2), 1.0 / 8.0, 0.05 / 8.0);
  ASSERT_EQ(in.gate_bias.size(), 8U);
  EXPECT_EQ(in.gate_bias[0], 0.75F);
  for (size_t e = 1; e < 8; ++e) EXPECT_EQ(in.gate_bias[e], 0.0F);
  const kf::MoeInputs flat = kf::make_moe_inputs({64, 256, 64, 8, 2, kf::MoeSkew::kNone}, 3);
  for (const float b : flat.gate_bias) EXPECT_EQ(b, 0.0F);
}

// Every token's k-th and (k+1)-th logits (fp64) differ by at least the margin. A margin far above
// the natural spacing of the logits forces redraws, so the guard is exercised.
TEST(MoeInputsTest, MarginGuardRedrawsRowsThatAreTooClose) {
  const kf::MoeDesc desc{3000, 16, 8, 8, 2, kf::MoeSkew::kNone};
  const double margin = 0.05;
  const kf::MoeInputs in = kf::make_moe_inputs(desc, 11, margin);
  EXPECT_GT(in.redrawn_rows, 0);
  for (int64_t t = 0; t < desc.tokens; ++t) {
    std::vector<double> logits(8, 0.0);
    for (int64_t e = 0; e < 8; ++e) {
      for (int64_t k = 0; k < desc.d_model; ++k) {
        logits[size_t(e)] +=
            double(in.x[size_t(t * desc.d_model + k)]) * double(in.w_gate[size_t(k * 8 + e)]);
      }
    }
    std::sort(logits.begin(), logits.end(), std::greater<double>());
    // Every adjacent gap among the top k + 1 logits, not only the k-th: the slots are compared in
    // order, so two chosen experts too close to tell apart would reject a correct kernel.
    EXPECT_GE(logits[0] - logits[1], margin) << "token " << t;
    EXPECT_GE(logits[1] - logits[2], margin) << "token " << t;
  }
  // The default margin is 1e-3 and needs few or no redraws.
  EXPECT_EQ(kf::make_moe_inputs(desc, 11).x.size(), in.x.size());
}

TEST(MoeInputsTest, AnImpossibleMarginIsAnErrorNamingTheToken) {
  const kf::MoeDesc desc{4, 16, 8, 8, 2, kf::MoeSkew::kNone};
  try {
    kf::make_moe_inputs(desc, 1, 1e9);
    FAIL() << "expected kf::Error";
  } catch (const kf::Error& error) {
    EXPECT_NE(std::string(error.what()).find("token 0"), std::string::npos) << error.what();
    EXPECT_NE(std::string(error.what()).find("100"), std::string::npos) << error.what();
  }
}

TEST(MoeInputsTest, SameSeedSameInputsDifferentSeedDifferentInputs) {
  const kf::MoeDesc desc{16, 16, 8, 4, 2, kf::MoeSkew::kNone};
  const kf::MoeInputs a = kf::make_moe_inputs(desc, 5);
  const kf::MoeInputs b = kf::make_moe_inputs(desc, 5);
  const kf::MoeInputs c = kf::make_moe_inputs(desc, 6);
  EXPECT_EQ(a.x, b.x);
  EXPECT_EQ(a.w1, b.w1);
  EXPECT_NE(a.x, c.x);
  EXPECT_NE(a.w1, a.w2);
}

}  // namespace
