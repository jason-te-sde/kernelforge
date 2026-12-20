#include "kf/kernels/topk.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "kf/kernels/moe.h"

namespace {

TEST(TopkTest, TiesGoToLowerIndex) {
  const float logits[4] = {1.0F, 3.0F, 3.0F, 0.0F};
  int32_t idx[2];
  float w[2];
  kf::k::topk_softmax<2>(logits, 4, idx, w);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(idx[1], 2);
  EXPECT_FLOAT_EQ(w[0], 0.5F);
  EXPECT_FLOAT_EQ(w[1], 0.5F);
}

TEST(TopkTest, AFourWayTieTakesTheLowestIndicesInOrder) {
  const float logits[4] = {2.0F, 2.0F, 2.0F, 2.0F};
  int32_t idx[3];
  float w[3];
  kf::k::topk_softmax<3>(logits, 4, idx, w);
  EXPECT_EQ(idx[0], 0);
  EXPECT_EQ(idx[1], 1);
  EXPECT_EQ(idx[2], 2);
}

TEST(TopkTest, SelectionIsOrderedByValueDescending) {
  const float logits[6] = {-1.0F, 0.5F, 4.0F, -3.0F, 2.5F, 0.25F};
  int32_t idx[3];
  float w[3];
  kf::k::topk_softmax<3>(logits, 6, idx, w);
  EXPECT_EQ(idx[0], 2);
  EXPECT_EQ(idx[1], 4);
  EXPECT_EQ(idx[2], 1);
}

TEST(TopkTest, WeightsSoftmaxOverSelected) {
  const float logits[8] = {0.3F, -1.2F, 2.0F, 0.9F, -0.4F, 1.7F, 0.0F, 0.6F};
  int32_t idx[2];
  float w[2];
  kf::k::topk_softmax<2>(logits, 8, idx, w);
  ASSERT_EQ(idx[0], 2);
  ASSERT_EQ(idx[1], 5);
  const double a = std::exp(2.0 - 2.0);
  const double b = std::exp(static_cast<double>(1.7F) - static_cast<double>(2.0F));
  EXPECT_NEAR(w[0], a / (a + b), 1e-7);
  EXPECT_NEAR(w[1], b / (a + b), 1e-7);
  EXPECT_NEAR(static_cast<double>(w[0]) + static_cast<double>(w[1]), 1.0, 1e-7);
}

// The softmax is fp32 as well: the weights are the float computation, bit for bit, and a double
// one would differ in the last bit for some of these inputs.
TEST(TopkTest, SoftmaxIsComputedInSinglePrecision) {
  uint32_t state = 777;
  const auto next = [&state] {
    state = state * 1664525U + 1013904223U;
    return (static_cast<float>(state >> 8) / 8388608.0F - 1.0F) * 3.0F;
  };
  int64_t differs_from_double = 0;
  for (int trial = 0; trial < 200; ++trial) {
    float logits[8];
    for (float& v : logits) v = next();
    int32_t idx[3];
    float w[3];
    kf::k::topk_softmax<3>(logits, 8, idx, w);
    const float top = logits[idx[0]];
    float e[3];
    float sum = 0.0F;
    for (int s = 0; s < 3; ++s) {
      e[s] = std::exp(logits[idx[s]] - top);
      sum += e[s];
    }
    double de[3];
    double dsum = 0.0;
    for (int s = 0; s < 3; ++s) {
      de[s] = std::exp(double(logits[idx[s]]) - double(top));
      dsum += de[s];
    }
    for (int s = 0; s < 3; ++s) {
      EXPECT_EQ(w[s], e[s] / sum) << "trial " << trial << " slot " << s;
      differs_from_double += static_cast<float>(de[s] / dsum) != w[s] ? 1 : 0;
    }
  }
  EXPECT_GT(differs_from_double, 0) << "the data must tell an fp32 softmax from a double one";
}

TEST(TopkTest, OneExpertGetsWeightOne) {
  const float logits[3] = {0.1F, 5.0F, -2.0F};
  int32_t idx[1];
  float w[1];
  kf::k::topk_softmax<1>(logits, 3, idx, w);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(w[0], 1.0F);
}

TEST(TopkTest, LargeLogitsDoNotOverflow) {
  const float logits[3] = {900.0F, 901.0F, -900.0F};
  int32_t idx[2];
  float w[2];
  kf::k::topk_softmax<2>(logits, 3, idx, w);
  EXPECT_EQ(idx[0], 1);
  EXPECT_TRUE(std::isfinite(w[0]) && std::isfinite(w[1]));
  EXPECT_NEAR(w[0] + w[1], 1.0F, 1e-6F);
}

// The grouping of (token, slot) entries by expert, stable by token index.
TEST(RouteTest, CountingSortIsStable) {
  const int32_t idx[6] = {1, 0, 1, 2, 0, 1};  // three tokens, two slots each
  int64_t offsets[4];
  int32_t perm[6];
  kf::k::route(idx, 3, 2, 3, std::numeric_limits<int64_t>::max(), offsets, perm);
  EXPECT_EQ(offsets[0], 0);
  EXPECT_EQ(offsets[1], 2);
  EXPECT_EQ(offsets[2], 5);
  EXPECT_EQ(offsets[3], 6);
  const int32_t want[6] = {1, 4, 0, 2, 5, 3};
  for (int i = 0; i < 6; ++i) EXPECT_EQ(perm[i], want[i]) << i;
}

TEST(RouteTest, AnExpertWithNoTokensHasAnEmptyRange) {
  const int32_t idx[4] = {0, 2, 2, 0};
  int64_t offsets[5];
  int32_t perm[4];
  kf::k::route(idx, 2, 2, 4, std::numeric_limits<int64_t>::max(), offsets, perm);
  EXPECT_EQ(offsets[1] - offsets[0], 2);
  EXPECT_EQ(offsets[2] - offsets[1], 0);
  EXPECT_EQ(offsets[3] - offsets[2], 2);
  EXPECT_EQ(offsets[4] - offsets[3], 0);
}

// With a capacity the entries beyond it are not placed in an expert's range: they follow the kept
// entries, and offsets[experts] is the number kept.
TEST(RouteTest, CapacityMovesTheOverflowBehindTheKeptEntries) {
  const int32_t idx[6] = {1, 0, 1, 2, 0, 1};
  int64_t offsets[4];
  int32_t perm[6];
  kf::k::route(idx, 3, 2, 3, 2, offsets, perm);
  EXPECT_EQ(offsets[0], 0);
  EXPECT_EQ(offsets[1], 2);
  EXPECT_EQ(offsets[2], 4);
  EXPECT_EQ(offsets[3], 5);
  const int32_t want[6] = {1, 4, 0, 2, 3, 5};
  for (int i = 0; i < 6; ++i) EXPECT_EQ(perm[i], want[i]) << i;
}

TEST(RouteTest, ANormalBuildHasNoCapacity) {
  if (std::string(kf::k::kActiveFlaw) == "moe_drop_overflow_tokens") {
    GTEST_SKIP() << "the flaw build caps every expert";
  }
  EXPECT_EQ(kf::k::route_capacity(1024, 2, 8), std::numeric_limits<int64_t>::max());
}

TEST(MoeHelpersTest, DroppedRowsAreCleared) {
  std::vector<float> slot = {1, 2, 3, 4, 5, 6};  // three rows of two
  const int32_t dropped[1] = {1};
  kf::k::clear_rows(slot.data(), 2, dropped, 1);
  EXPECT_EQ(slot[2], 0.0F);
  EXPECT_EQ(slot[3], 0.0F);
  EXPECT_EQ(slot[0], 1.0F);
  EXPECT_EQ(slot[4], 5.0F);
}

TEST(MoeHelpersTest, SlotsAreSummedInSlotOrder) {
  // (1e8 + 1) - 1e8 is 0 in fp32, 1e8 - 1e8 + 1 is 1: the order is observable.
  const float slots[3 * 5] = {1e8F, 1e8F, 1e8F,  1e8F,  1e8F,  1.0F,  1.0F, 1.0F,
                              1.0F, 1.0F, -1e8F, -1e8F, -1e8F, -1e8F, -1e8F};
  float y[5];
  kf::k::sum_slots(y, slots, 3, 5);
  for (const float v : y) EXPECT_EQ(v, 0.0F);
}

TEST(MoeHelpersTest, ScaleRowHandlesTheTail) {
  const float src[7] = {1, 2, 3, 4, 5, 6, 7};
  float dst[7];
  kf::k::scale_row(dst, src, 0.5F, 7);
  for (int i = 0; i < 7; ++i) EXPECT_EQ(dst[i], 0.5F * src[i]);
}

TEST(MoeHelpersTest, GeluRowsActsOnTheGivenRectangleOnly) {
  std::vector<float> c(3 * 8, 1.0F);
  kf::k::gelu_rows(c.data(), 8, 2, 5);
  const float g = kf::k::gelu_tanh(1.0F);
  EXPECT_NEAR(c[0], g, 2e-6F);
  EXPECT_NEAR(c[8 + 4], g, 2e-6F);
  EXPECT_EQ(c[5], 1.0F);   // right of the rectangle
  EXPECT_EQ(c[16], 1.0F);  // below it
}

TEST(MoeHelpersTest, GateLogitsAddTheBiasToTheProduct) {
  constexpr int64_t kD = 5;
  constexpr int64_t kE = 6;  // not a multiple of the vector width
  std::vector<float> x(kD), wg(kD * kE), bias(kE);
  for (int64_t i = 0; i < kD; ++i) x[size_t(i)] = 0.25F * static_cast<float>(i + 1);
  for (int64_t i = 0; i < kD * kE; ++i) wg[size_t(i)] = std::sin(static_cast<float>(i));
  for (int64_t e = 0; e < kE; ++e) bias[size_t(e)] = 0.1F * static_cast<float>(e);
  std::vector<float> got(kE), plain(kE);
  kf::k::gate_logits(x.data(), wg.data(), bias.data(), kD, kE, got.data());
  kf::k::gate_logits(x.data(), wg.data(), nullptr, kD, kE, plain.data());
  for (int64_t e = 0; e < kE; ++e) {
    double want = 0.0;
    for (int64_t k = 0; k < kD; ++k) want += double(x[size_t(k)]) * double(wg[size_t(k * kE + e)]);
    EXPECT_NEAR(plain[size_t(e)], want, 1e-5);
    EXPECT_NEAR(got[size_t(e)], want + double(bias[size_t(e)]), 1e-5);
  }
}

// The gating accumulates in fp32, like every other path: the result is the sequential fused
// multiply-add loop, element for element. A double accumulator would differ in the last bit.
TEST(MoeHelpersTest, GateLogitsAccumulateInSinglePrecision) {
  constexpr int64_t kD = 1024;
  constexpr int64_t kE = 10;  // two vector groups and a scalar tail
  std::vector<float> x(kD), wg(kD * kE), bias(kE);
  uint32_t state = 12345;
  const auto next = [&state] {
    state = state * 1664525U + 1013904223U;
    return static_cast<float>(state >> 8) / 8388608.0F - 1.0F;
  };
  for (float& v : x) v = next();
  for (float& v : wg) v = next() / 32.0F;
  for (float& v : bias) v = next();
  std::vector<float> got(kE);
  kf::k::gate_logits(x.data(), wg.data(), bias.data(), kD, kE, got.data());
  int64_t differs_from_double = 0;
  for (int64_t e = 0; e < kE; ++e) {
    float acc = bias[size_t(e)];
    double exact = double(bias[size_t(e)]);
    for (int64_t k = 0; k < kD; ++k) {
      acc = std::fmaf(x[size_t(k)], wg[size_t(k * kE + e)], acc);
      exact += double(x[size_t(k)]) * double(wg[size_t(k * kE + e)]);
    }
    EXPECT_EQ(got[size_t(e)], acc) << "expert " << e;
    differs_from_double += static_cast<float>(exact) != acc ? 1 : 0;
  }
  EXPECT_GT(differs_from_double, 0) << "the data must tell an fp32 sum from a double one";
}

}  // namespace
