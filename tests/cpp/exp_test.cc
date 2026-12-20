#include "kf/kernels/exp.h"

#include <arm_neon.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

float lane0(float32x4_t v) { return vgetq_lane_f32(v, 0); }

TEST(ExpTest, PolyMaxRelErrorAtMost4Ulp) {
  constexpr int kPoints = 1000000;
  constexpr double kLo = -87.3;
  constexpr double kHi = 88.7;
  double worst = 0.0;
  for (int i = 0; i < kPoints; i += 4) {
    float x[4];
    for (int lane = 0; lane < 4; ++lane) {
      x[lane] = static_cast<float>(kLo + (kHi - kLo) * (i + lane) / (kPoints - 1));
    }
    float out[4];
    vst1q_f32(out, kf::k::exp_neon_poly(vld1q_f32(x)));
    for (int lane = 0; lane < 4; ++lane) {
      const double ref = std::exp(static_cast<double>(x[lane]));
      const double rel = std::fabs(static_cast<double>(out[lane]) - ref) / ref;
      if (rel > worst) worst = rel;
    }
  }
  EXPECT_LE(worst, 4.8e-7);
}

TEST(ExpTest, UnderflowAndOverflowEdges) {
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_EQ(lane0(kf::k::exp_neon_poly(vdupq_n_f32(-inf))), 0.0F);
  EXPECT_EQ(lane0(kf::k::exp_neon_poly(vdupq_n_f32(inf))), inf);
  for (const float x : {-1000.0F, -200.0F, -110.0F}) {
    EXPECT_EQ(lane0(kf::k::exp_neon_poly(vdupq_n_f32(x))), 0.0F) << x;
    EXPECT_EQ(std::exp(x), 0.0F) << x;
  }
  for (const float x : {88.73F, 89.0F, 100.0F, 1000.0F}) {
    EXPECT_EQ(lane0(kf::k::exp_neon_poly(vdupq_n_f32(x))), inf) << x;
    EXPECT_EQ(std::exp(x), inf) << x;
  }
  // Just inside the range, the result is finite exactly where libm's is.
  for (const float x : {88.0F, 88.7F, 88.72F, -87.0F, -87.3F}) {
    const float got = lane0(kf::k::exp_neon_poly(vdupq_n_f32(x)));
    EXPECT_TRUE(std::isfinite(got)) << x;
    EXPECT_TRUE(std::isfinite(std::exp(x))) << x;
    EXPECT_NEAR(static_cast<double>(got) / static_cast<double>(std::exp(x)), 1.0, 4.8e-7) << x;
  }
}

TEST(ExpTest, LibmVariantIsLanewiseStdExp) {
  const float in[4] = {-3.5F, 0.0F, 1.25F, 10.0F};
  float out[4];
  vst1q_f32(out, kf::k::exp_libm(vld1q_f32(in)));
  for (int lane = 0; lane < 4; ++lane) EXPECT_EQ(out[lane], std::exp(in[lane]));
}

}  // namespace
