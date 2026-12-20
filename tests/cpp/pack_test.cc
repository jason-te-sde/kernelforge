#include "kf/kernels/pack.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "runtime/inputs.h"

namespace {

TEST(PackTest, PackAZeroPadsPartialPanel) {
  constexpr int kMr = 8;
  const int64_t mc = 13;
  const int64_t kc = 5;
  const int64_t lda = kc + 2;
  std::vector<float> a(static_cast<size_t>(mc * lda));
  kf::fill_normal(a, 1, 1, 1.0);
  std::vector<float> dst(static_cast<size_t>(2 * kMr * kc), 99.0F);
  kf::k::pack_a<kMr>(mc, kc, a.data(), lda, dst.data());
  for (int64_t panel = 0; panel < 2; ++panel) {
    for (int64_t k = 0; k < kc; ++k) {
      for (int64_t i = 0; i < kMr; ++i) {
        const int64_t row = panel * kMr + i;
        const float got = dst[static_cast<size_t>(panel * kMr * kc + k * kMr + i)];
        if (row < mc) {
          EXPECT_EQ(got, a[static_cast<size_t>(row * lda + k)]);
        } else {
          EXPECT_EQ(got, 0.0F) << "row " << row << " of the padded panel, k=" << k;
        }
      }
    }
  }
}

TEST(PackTest, PackBZeroPadsPartialPanel) {
  constexpr int kNr = 8;
  const int64_t kc = 6;
  const int64_t nc = 11;
  const int64_t ldb = nc + 1;
  std::vector<float> b(static_cast<size_t>(kc * ldb));
  kf::fill_normal(b, 2, 2, 1.0);
  std::vector<float> dst(static_cast<size_t>(2 * kNr * kc), 99.0F);
  kf::k::pack_b<kNr>(kc, nc, b.data(), ldb, dst.data());
  for (int64_t panel = 0; panel < 2; ++panel) {
    for (int64_t k = 0; k < kc; ++k) {
      for (int64_t j = 0; j < kNr; ++j) {
        const int64_t col = panel * kNr + j;
        const float got = dst[static_cast<size_t>(panel * kNr * kc + k * kNr + j)];
        if (col < nc) {
          EXPECT_EQ(got, b[static_cast<size_t>(k * ldb + col)]);
        } else {
          EXPECT_EQ(got, 0.0F);
        }
      }
    }
  }
}

TEST(PackTest, PackBTransposedEqualsPackOfTranspose) {
  constexpr int kNr = 12;
  const int64_t kc = 11;
  const int64_t nc = 19;
  std::vector<float> b(static_cast<size_t>(kc * nc));
  kf::fill_normal(b, 3, 2, 1.0);
  // bt is nc x kc, with its own leading dimension.
  const int64_t ldbt = kc + 4;
  std::vector<float> bt(static_cast<size_t>(nc * ldbt), -1.0F);
  for (int64_t k = 0; k < kc; ++k) {
    for (int64_t j = 0; j < nc; ++j) {
      bt[static_cast<size_t>(j * ldbt + k)] = b[static_cast<size_t>(k * nc + j)];
    }
  }
  const size_t size = static_cast<size_t>(2 * kNr * kc);
  std::vector<float> want(size, 5.0F);
  std::vector<float> got(size, 6.0F);
  kf::k::pack_b<kNr>(kc, nc, b.data(), nc, want.data());
  kf::k::pack_b_transposed<kNr>(kc, nc, bt.data(), ldbt, got.data());
  EXPECT_EQ(got, want);
}

}  // namespace
