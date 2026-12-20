#include "kf/kernels/softmax.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

// Deterministic pseudo-random values in [-scale, scale], so that the test needs no generator.
std::vector<float> values(size_t count, uint32_t seed, double scale) {
  std::vector<float> out(count);
  uint32_t state = seed;
  for (float& value : out) {
    state = state * 1664525U + 1013904223U;
    value = static_cast<float>((static_cast<double>(state >> 8) / 8388608.0 - 1.0) * scale);
  }
  return out;
}

// sum_j softmax(scale * x)_j * v_j over the first `valid` entries, in double and in two passes.
double two_pass(const std::vector<float>& x, const std::vector<float>& v, double scale,
                int64_t valid) {
  double max = -std::numeric_limits<double>::infinity();
  for (int64_t j = 0; j < valid; ++j)
    max = std::max(max, scale * static_cast<double>(x[size_t(j)]));
  double sum = 0.0;
  double weighted = 0.0;
  for (int64_t j = 0; j < valid; ++j) {
    const double p = std::exp(scale * static_cast<double>(x[size_t(j)]) - max);
    sum += p;
    weighted += p * static_cast<double>(v[size_t(j)]);
  }
  return weighted / sum;
}

// The same sum with the online update, `block` columns at a time. `acc` is what a caller keeps
// beside the row state: the running p-weighted sum of v, rescaled whenever the maximum moves.
template <bool Poly>
double online(const std::vector<float>& x, const std::vector<float>& v, float scale, int64_t valid,
              int64_t block) {
  kf::k::RowState state;
  double acc = 0.0;
  for (int64_t start = 0; start < static_cast<int64_t>(x.size()); start += block) {
    const int64_t n = std::min<int64_t>(block, static_cast<int64_t>(x.size()) - start);
    std::vector<float> s(x.begin() + start, x.begin() + start + n);
    const int64_t block_valid = std::clamp<int64_t>(valid - start, 0, n);
    const float alpha = kf::k::online_update<Poly>(state, s.data(), n, block_valid, scale);
    acc *= static_cast<double>(alpha);
    for (int64_t j = 0; j < n; ++j) acc += static_cast<double>(s[size_t(j)] * v[size_t(start + j)]);
  }
  return acc / static_cast<double>(state.l);
}

TEST(SoftmaxTest, OnlineEqualsTwoPass) {
  const std::vector<float> x = values(200, 1, 6.0);
  const std::vector<float> v = values(200, 2, 1.0);
  constexpr float kScale = 0.125F;
  const double want = two_pass(x, v, static_cast<double>(kScale), 200);
  for (const int64_t block : {1, 3, 64}) {
    EXPECT_NEAR(online<false>(x, v, kScale, 200, block), want, 1e-6) << "libm, block " << block;
    EXPECT_NEAR(online<true>(x, v, kScale, 200, block), want, 1e-5) << "poly, block " << block;
  }
}

TEST(SoftmaxTest, OnlineEqualsTwoPassWhenTheMaximumArrivesLate) {
  // Increasing scores move the running maximum in every block, so every update must rescale.
  std::vector<float> x(130);
  for (size_t j = 0; j < x.size(); ++j) x[j] = static_cast<float>(j) * 0.2F;
  const std::vector<float> v = values(130, 3, 1.0);
  const double want = two_pass(x, v, 1.0, 130);
  for (const int64_t block : {1, 3, 64}) {
    EXPECT_NEAR(online<false>(x, v, 1.0F, 130, block), want, 1e-6) << "block " << block;
  }
}

TEST(SoftmaxTest, MaskedColumnsAreExcluded) {
  const std::vector<float> x = values(100, 4, 5.0);
  const std::vector<float> v = values(100, 5, 1.0);
  for (const int64_t valid : {1, 37, 64, 100}) {
    const double want = two_pass(x, v, 0.5, valid);
    for (const int64_t block : {1, 3, 64}) {
      EXPECT_NEAR(online<false>(x, v, 0.5F, valid, block), want, 1e-6)
          << "valid " << valid << " block " << block;
    }
  }
}

TEST(SoftmaxTest, ABlockWithNothingValidLeavesTheStateAndZeroesTheRow) {
  kf::k::RowState state;
  std::vector<float> s = {1.0F, 2.0F, 3.0F};
  EXPECT_EQ(kf::k::online_update<false>(state, s.data(), 3, 1, 1.0F),
            0.0F);  // first block: from -inf
  const kf::k::RowState before = state;
  std::vector<float> masked = {9.0F, 9.0F, 9.0F};
  EXPECT_EQ(kf::k::online_update<false>(state, masked.data(), 3, 0, 1.0F), 1.0F);
  EXPECT_EQ(state.m, before.m);
  EXPECT_EQ(state.l, before.l);
  EXPECT_EQ(masked, (std::vector<float>{0.0F, 0.0F, 0.0F}));
}

TEST(SoftmaxTest, SoftmaxRowNormalisesInPlace) {
  for (const int64_t n : {1, 3, 4, 17, 130}) {
    std::vector<float> row = values(size_t(n), 6, 4.0);
    const std::vector<float> original = row;
    kf::k::softmax_row<false>(row.data(), n, n, 0.25F);
    double max = -std::numeric_limits<double>::infinity();
    for (const float x : original) max = std::max(max, 0.25 * static_cast<double>(x));
    double sum = 0.0;
    for (const float x : original) sum += std::exp(0.25 * static_cast<double>(x) - max);
    for (int64_t j = 0; j < n; ++j) {
      EXPECT_NEAR(static_cast<double>(row[size_t(j)]),
                  std::exp(0.25 * static_cast<double>(original[size_t(j)]) - max) / sum, 1e-6)
          << "n " << n << " j " << j;
    }
  }
}

TEST(SoftmaxTest, CausalValidCountsTheColumnsUpToTheDiagonal) {
  // Row 5 sees columns 0..5. The block [4, 8) holds columns 4 and 5 of them; [8, 12) none.
  EXPECT_EQ(kf::k::causal_valid(5, 0, 16), 6);
  EXPECT_EQ(kf::k::causal_valid(5, 4, 4), 2);
  EXPECT_EQ(kf::k::causal_valid(5, 8, 4), 0);
  EXPECT_EQ(kf::k::causal_valid(20, 0, 4), 4);
}

}  // namespace
