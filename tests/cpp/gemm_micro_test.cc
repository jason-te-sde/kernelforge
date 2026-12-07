#include "kf/kernels/gemm_micro.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "kf/kernels/edge.h"
#include "kf/kernels/pack.h"
#include "runtime/inputs.h"

namespace {

constexpr double kUnitRoundoff = 1.0 / 16777216.0;  // 2^-24

double gamma_of(int64_t n) {
  const double nu = static_cast<double>(n) * kUnitRoundoff;
  return nu / (1.0 - nu);
}

int64_t g_checked = 0;

// Runs one micro-kernel variant on one MR x NR tile and checks it against a double product. The
// operands sit inside larger buffers (odd leading dimensions, a canary border around C), so a
// kernel that ignores a leading dimension or writes outside its tile fails.
template <int MR, int NR, int KU, bool PackedA, bool PackedB, int PF>
void check_variant() {
  constexpr float kCanary = -7777.0F;
  for (const int64_t kc : {1, 7, 64}) {
    for (const bool accumulate : {false, true}) {
      const int64_t lda = kc + 3;
      const int64_t ldb = NR + 5;
      const int64_t ldc = NR + 2;
      std::vector<float> a(static_cast<size_t>(MR * lda));
      std::vector<float> b(static_cast<size_t>(kc * ldb));
      kf::fill_normal(a, 11, 1, 1.0);
      kf::fill_normal(b, 11, 2, 1.0 / std::sqrt(static_cast<double>(kc)));
      std::vector<float> c(static_cast<size_t>(MR * ldc), kCanary);
      std::vector<double> c0(static_cast<size_t>(MR * NR), 0.0);
      if (accumulate) {
        std::vector<float> init(static_cast<size_t>(MR * NR));
        kf::fill_normal(init, 11, 3, 1.0);
        for (int i = 0; i < MR; ++i) {
          for (int j = 0; j < NR; ++j) {
            c[static_cast<size_t>(i * ldc + j)] = init[static_cast<size_t>(i * NR + j)];
            c0[static_cast<size_t>(i * NR + j)] =
                static_cast<double>(init[static_cast<size_t>(i * NR + j)]);
          }
        }
      }

      std::vector<float> pa(static_cast<size_t>(MR * kc));
      std::vector<float> pb(static_cast<size_t>(NR * kc));
      for (int64_t k = 0; k < kc; ++k) {
        for (int i = 0; i < MR; ++i)
          pa[static_cast<size_t>(k * MR + i)] = a[static_cast<size_t>(i * lda + k)];
        for (int j = 0; j < NR; ++j)
          pb[static_cast<size_t>(k * NR + j)] = b[static_cast<size_t>(k * ldb + j)];
      }

      kf::k::micro_kernel<MR, NR, KU, PackedA, PackedB, PF>(kc, PackedA ? pa.data() : a.data(), lda,
                                                            PackedB ? pb.data() : b.data(), ldb,
                                                            c.data(), ldc, accumulate, 4);

      for (int i = 0; i < MR; ++i) {
        for (int j = 0; j < NR; ++j) {
          double ref = c0[static_cast<size_t>(i * NR + j)];
          double absprod = std::fabs(ref);
          for (int64_t k = 0; k < kc; ++k) {
            const double p = static_cast<double>(a[static_cast<size_t>(i * lda + k)]) *
                             static_cast<double>(b[static_cast<size_t>(k * ldb + j)]);
            ref += p;
            absprod += std::fabs(p);
          }
          const double got = static_cast<double>(c[static_cast<size_t>(i * ldc + j)]);
          ASSERT_LE(std::fabs(got - ref), 2.0 * gamma_of(kc + 1) * absprod)
              << "MR=" << MR << " NR=" << NR << " KU=" << KU << " PA=" << PackedA
              << " PB=" << PackedB << " PF=" << PF << " kc=" << kc << " acc=" << accumulate
              << " at (" << i << "," << j << ")";
        }
        for (int j = NR; j < ldc; ++j) {
          ASSERT_EQ(c[static_cast<size_t>(i * ldc + j)], kCanary)
              << "wrote outside the tile: MR=" << MR << " NR=" << NR << " row " << i;
        }
      }
      ++g_checked;
    }
  }
}

template <int MR, int NR, int KU, bool PA, bool PB>
void for_prefetch() {
  check_variant<MR, NR, KU, PA, PB, 0>();
  check_variant<MR, NR, KU, PA, PB, 3>();
}

template <int MR, int NR, int KU>
void for_packing() {
  for_prefetch<MR, NR, KU, false, false>();
  for_prefetch<MR, NR, KU, false, true>();
  for_prefetch<MR, NR, KU, true, false>();
  for_prefetch<MR, NR, KU, true, true>();
}

template <int MR, int NR>
void for_unroll() {
  for_packing<MR, NR, 1>();
  for_packing<MR, NR, 2>();
  for_packing<MR, NR, 4>();
  for_packing<MR, NR, 8>();
}

TEST(MicroKernelTest, ValidShapeListMatchesRegisterBudget) {
  std::set<std::pair<int, int>> from_budget;
  for (const int mr : {4, 8, 12, 16}) {
    for (const int nr : {4, 8, 12, 16}) {
      if (mr * nr / 4 + nr / 4 + (mr + 3) / 4 <= 32) from_budget.emplace(mr, nr);
    }
  }
  std::set<std::pair<int, int>> listed(kf::k::kValidMicroShapes.begin(),
                                       kf::k::kValidMicroShapes.end());
  EXPECT_EQ(from_budget, listed);
  EXPECT_EQ(listed.size(), 10U);
}

TEST(MicroKernelTest, MatchesNaiveForEveryVariant) {
  g_checked = 0;
  for_unroll<4, 4>();
  for_unroll<4, 8>();
  for_unroll<4, 12>();
  for_unroll<4, 16>();
  for_unroll<8, 4>();
  for_unroll<8, 8>();
  for_unroll<8, 12>();
  for_unroll<12, 4>();
  for_unroll<12, 8>();
  for_unroll<16, 4>();
  // 10 shapes x 4 unrolls x 4 packings x 2 prefetch masks x 3 kc x 2 accumulate modes.
  EXPECT_EQ(g_checked, 10 * 4 * 4 * 2 * 3 * 2);
}

TEST(MicroKernelTest, PartialTileCopiesOnlyTheValidRegion) {
  constexpr int kMr = 8;
  constexpr int kNr = 12;
  const int64_t m = 5;
  const int64_t n = 9;
  const int64_t kc = 20;
  std::vector<float> a(static_cast<size_t>(m * kc));
  std::vector<float> b(static_cast<size_t>(kc * n));
  kf::fill_normal(a, 5, 1, 1.0);
  kf::fill_normal(b, 5, 2, 1.0);
  std::vector<float> pa(static_cast<size_t>(kMr * kc));
  std::vector<float> pb(static_cast<size_t>(kNr * kc));
  kf::k::pack_a<kMr>(m, kc, a.data(), kc, pa.data());
  kf::k::pack_b<kNr>(kc, n, b.data(), n, pb.data());
  const int64_t ldc = 16;
  std::vector<float> c(static_cast<size_t>(kMr * ldc), 42.0F);
  kf::k::micro_kernel_partial<kMr, kNr, 4, true, true, 0>(m, n, kc, pa.data(), kc, pb.data(), n,
                                                          c.data(), ldc, false, 0);
  for (int64_t i = 0; i < kMr; ++i) {
    for (int64_t j = 0; j < ldc; ++j) {
      const float got = c[static_cast<size_t>(i * ldc + j)];
      if (i >= m || j >= n) {
        EXPECT_EQ(got, 42.0F) << "outside the valid region at (" << i << "," << j << ")";
        continue;
      }
      double ref = 0.0;
      for (int64_t k = 0; k < kc; ++k) {
        ref += static_cast<double>(a[static_cast<size_t>(i * kc + k)]) *
               static_cast<double>(b[static_cast<size_t>(k * n + j)]);
      }
      EXPECT_NEAR(static_cast<double>(got), ref, 1e-4);
    }
  }
}

TEST(EdgeTileTest, MatchesNaiveAndHonoursAccumulate) {
  const int64_t m = 3;
  const int64_t n = 5;
  const int64_t kc = 17;
  std::vector<float> a(static_cast<size_t>(m * kc));
  std::vector<float> b(static_cast<size_t>(kc * n));
  kf::fill_normal(a, 9, 1, 1.0);
  kf::fill_normal(b, 9, 2, 1.0);
  for (const bool accumulate : {false, true}) {
    std::vector<float> c(static_cast<size_t>(m * n), 3.0F);
    kf::k::edge_tile(m, n, kc, a.data(), kc, b.data(), n, c.data(), n, accumulate);
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        double ref = accumulate ? 3.0 : 0.0;
        for (int64_t k = 0; k < kc; ++k) {
          ref += static_cast<double>(a[static_cast<size_t>(i * kc + k)]) *
                 static_cast<double>(b[static_cast<size_t>(k * n + j)]);
        }
        EXPECT_NEAR(static_cast<double>(c[static_cast<size_t>(i * n + j)]), ref, 1e-4);
      }
    }
  }
}

}  // namespace
