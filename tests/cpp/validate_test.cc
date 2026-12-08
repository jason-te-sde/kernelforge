#include "runtime/validate.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "kf/kernels/gemm_micro.h"
#include "runtime/error.h"
#include "runtime/inputs.h"
#include "runtime/reference.h"

namespace {

struct Problem {
  kf::GemmDesc desc;
  std::vector<float> a, b, bias;
  std::vector<double> ref, absprod;
};

// Inputs scaled as in rule R4.
Problem make_problem(int64_t m, int64_t n, int64_t k, kf_epilogue epi) {
  Problem p{{m, n, k, epi}, {}, {}, {}, {}, {}};
  p.a.resize(static_cast<size_t>(m * k));
  p.b.resize(static_cast<size_t>(k * n));
  p.bias.resize(static_cast<size_t>(n));
  kf::fill_normal(p.a, 7, 1, 1.0);
  kf::fill_normal(p.b, 7, 2, 1.0 / std::sqrt(static_cast<double>(k)));
  kf::fill_normal(p.bias, 7, 3, 1.0);
  p.ref.resize(static_cast<size_t>(m * n));
  p.absprod.resize(static_cast<size_t>(m * n));
  kf::gemm_reference(p.desc, p.a.data(), p.b.data(), p.bias.data(), p.ref);
  kf::gemm_abs_product(p.desc, p.a.data(), p.b.data(), p.absprod);
  return p;
}

std::vector<float> rounded(const std::vector<double>& ref) {
  std::vector<float> out(ref.size());
  for (size_t i = 0; i < ref.size(); ++i) out[i] = static_cast<float>(ref[i]);
  return out;
}

TEST(ValidateTest, ExactReferencePasses) {
  for (const kf_epilogue epi : {KF_EPI_NONE, KF_EPI_BIAS, KF_EPI_BIAS_GELU}) {
    const Problem p = make_problem(7, 13, 50, epi);
    const kf::Verdict v = kf::check_gemm(p.desc, rounded(p.ref), p.ref, p.absprod);
    EXPECT_TRUE(v.ok) << v.reason;
    EXPECT_TRUE(v.reason.empty());
    EXPECT_LE(v.max_ratio, 1.0);
  }
}

TEST(ValidateTest, NanOutputFails) {
  const Problem p = make_problem(4, 4, 8, KF_EPI_NONE);
  std::vector<float> got = rounded(p.ref);
  got[5] = std::numeric_limits<float>::quiet_NaN();
  const kf::Verdict v = kf::check_gemm(p.desc, got, p.ref, p.absprod);
  EXPECT_FALSE(v.ok);
  EXPECT_NE(v.reason.find("non-finite"), std::string::npos) << v.reason;
  EXPECT_NE(v.reason.find("at 5"), std::string::npos) << v.reason;
  EXPECT_EQ(v.worst_index, 5);
}

TEST(ValidateTest, UnwrittenOutputFails) {
  const Problem p = make_problem(4, 4, 8, KF_EPI_BIAS);
  const std::vector<float> got(p.ref.size(), std::numeric_limits<float>::quiet_NaN());
  const kf::Verdict v = kf::check_gemm(p.desc, got, p.ref, p.absprod);
  EXPECT_FALSE(v.ok);
  EXPECT_NE(v.reason.find("non-finite at 0"), std::string::npos) << v.reason;
}

TEST(ValidateTest, OneElementOverBoundFails) {
  for (const kf_epilogue epi : {KF_EPI_NONE, KF_EPI_BIAS_GELU}) {
    const Problem p = make_problem(9, 9, 64, epi);
    const size_t at = 40;
    const double bound = kf::gemm_error_bound(p.desc, p.absprod[at], p.ref[at]);
    // Walk the element away from the reference one float at a time: the last step inside the
    // bound passes, and the first step beyond it fails.
    std::vector<float> got = rounded(p.ref);
    float inside = got[at];
    while (std::fabs(static_cast<double>(got[at]) - p.ref[at]) <= bound) {
      inside = got[at];
      got[at] = std::nextafter(got[at], std::numeric_limits<float>::infinity());
    }
    std::vector<float> ok_got = rounded(p.ref);
    ok_got[at] = inside;
    EXPECT_TRUE(kf::check_gemm(p.desc, ok_got, p.ref, p.absprod).ok);
    const kf::Verdict v = kf::check_gemm(p.desc, got, p.ref, p.absprod);
    EXPECT_FALSE(v.ok);
    EXPECT_EQ(v.worst_index, static_cast<int64_t>(at));
    EXPECT_GT(v.max_ratio, 1.0);
    EXPECT_NE(v.reason.find("bound"), std::string::npos) << v.reason;
  }
}

// The no-alarm case: the same product summed in a different order (one k at a time against all
// k at once) is within the bound, so a correct kernel is never rejected for summation order.
TEST(ValidateTest, ReorderedSummationPasses) {
  constexpr int kMr = 8;
  constexpr int kNr = 12;
  const int64_t k = 300;
  const Problem p = make_problem(kMr, kNr, k, KF_EPI_NONE);

  std::vector<float> whole(static_cast<size_t>(kMr * kNr));
  kf::k::micro_kernel<kMr, kNr, 4, false, false, 0>(k, p.a.data(), k, p.b.data(), kNr, whole.data(),
                                                    kNr, false, 0);
  EXPECT_TRUE(kf::check_gemm(p.desc, whole, p.ref, p.absprod).ok);

  std::vector<float> stepwise(static_cast<size_t>(kMr * kNr));
  for (int64_t step = 0; step < k; ++step) {
    kf::k::micro_kernel<kMr, kNr, 1, false, false, 0>(
        1, p.a.data() + step, k, p.b.data() + step * kNr, kNr, stepwise.data(), kNr, step != 0, 0);
  }
  const kf::Verdict v = kf::check_gemm(p.desc, stepwise, p.ref, p.absprod);
  EXPECT_TRUE(v.ok) << v.reason;
}

TEST(ValidateTest, SizeMismatchThrows) {
  const Problem p = make_problem(2, 2, 2, KF_EPI_NONE);
  const std::vector<float> short_got(3);
  EXPECT_THROW(kf::check_gemm(p.desc, short_got, p.ref, p.absprod), kf::Error);
}

TEST(CheckAttentionTest, ExactReferencePasses) {
  const std::vector<double> ref = {0.5, -1.25, 3.0};
  const std::vector<float> got = rounded(ref);
  const kf::Verdict v = kf::check_attention({1, 3, 1, false}, got, ref, 1e-6);
  EXPECT_TRUE(v.ok) << v.reason;
  EXPECT_TRUE(v.reason.empty());
  EXPECT_EQ(v.max_abs_err, 0.0);
}

TEST(CheckAttentionTest, TheBoundIsInclusiveAndTheRatioIsAgainstTau) {
  const std::vector<double> ref = {1.0, 2.0};
  const std::vector<float> at_tau = {1.0F, 2.5F};
  const kf::Verdict at = kf::check_attention({1, 2, 1, false}, at_tau, ref, 0.5);
  EXPECT_TRUE(at.ok) << at.reason;
  EXPECT_EQ(at.max_abs_err, 0.5);
  EXPECT_EQ(at.max_ratio, 1.0);
  EXPECT_EQ(at.worst_index, 1);

  const std::vector<float> over = {1.0F, 2.75F};
  const kf::Verdict bad = kf::check_attention({1, 2, 1, false}, over, ref, 0.5);
  EXPECT_FALSE(bad.ok);
  EXPECT_EQ(bad.worst_index, 1);
  EXPECT_NE(bad.reason.find("1"), std::string::npos);
  EXPECT_EQ(bad.max_abs_err, 0.75);
}

TEST(CheckAttentionTest, NonFiniteOutputFailsAtItsIndex) {
  const std::vector<double> ref = {1.0, 2.0, 3.0};
  for (const float bad :
       {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    const std::vector<float> got = {1.0F, 2.0F, bad};
    const kf::Verdict v = kf::check_attention({1, 3, 1, false}, got, ref, 1.0);
    EXPECT_FALSE(v.ok);
    EXPECT_EQ(v.worst_index, 2);
    EXPECT_NE(v.reason.find("non-finite at 2"), std::string::npos) << v.reason;
  }
}

TEST(CheckAttentionTest, SizeMismatchAndBadTauThrow) {
  const std::vector<double> ref = {1.0, 2.0};
  const std::vector<float> got = {1.0F};
  EXPECT_THROW(kf::check_attention({1, 2, 1, false}, got, ref, 1.0), kf::Error);
  const std::vector<float> ok = {1.0F, 2.0F};
  EXPECT_THROW(kf::check_attention({1, 2, 1, false}, ok, ref, 0.0), kf::Error);
  EXPECT_THROW(kf::check_attention({1, 2, 1, false}, ok, ref, -1.0), kf::Error);
}

// check_moe: routing must match exactly, the weights to w_tau and the output to tau.
kf::MoeReference small_moe_reference() {
  kf::MoeReference ref;
  ref.topk_idx = {1, 2, 0, 3};
  ref.topk_w = {0.75, 0.25, 0.5, 0.5};
  ref.y = {1.0, -2.0, 3.0, 0.5, 4.0, -1.5};  // two tokens of three
  return ref;
}

const kf::MoeDesc kSmallMoe{2, 3, 4, 4, 2, kf::MoeSkew::kNone};

TEST(CheckMoeTest, ExactMatchPassesAndReportsTheRatio) {
  const kf::MoeReference ref = small_moe_reference();
  const std::vector<float> y = {1.0F, -2.0F, 3.0F, 0.5F, 4.0F, -1.5F};
  const std::vector<int32_t> idx = ref.topk_idx;
  const std::vector<float> w = {0.75F, 0.25F, 0.5F, 0.5F};
  const kf::Verdict v = kf::check_moe(kSmallMoe, y, idx, w, ref, 1e-5, 1e-6);
  EXPECT_TRUE(v.ok) << v.reason;
  EXPECT_EQ(v.max_abs_err, 0.0);
}

TEST(CheckMoeTest, ARoutingDifferenceNamesTheFirstTokenThatDiffers) {
  const kf::MoeReference ref = small_moe_reference();
  const std::vector<float> y = {1.0F, -2.0F, 3.0F, 0.5F, 4.0F, -1.5F};
  const std::vector<int32_t> idx = {1, 2, 0, 2};  // token 1 has the wrong second expert
  const std::vector<float> w = {0.75F, 0.25F, 0.5F, 0.5F};
  const kf::Verdict v = kf::check_moe(kSmallMoe, y, idx, w, ref, 1.0, 1e-6);
  EXPECT_FALSE(v.ok);
  EXPECT_NE(v.reason.find("token 1"), std::string::npos) << v.reason;
  // The other order of the same experts is also a difference.
  const std::vector<int32_t> swapped = {2, 1, 0, 3};
  const kf::Verdict s = kf::check_moe(kSmallMoe, y, swapped, w, ref, 1.0, 1e-6);
  EXPECT_FALSE(s.ok);
  EXPECT_NE(s.reason.find("token 0"), std::string::npos) << s.reason;
}

TEST(CheckMoeTest, WeightsAreHeldToTheirOwnTolerance) {
  const kf::MoeReference ref = small_moe_reference();
  const std::vector<float> y = {1.0F, -2.0F, 3.0F, 0.5F, 4.0F, -1.5F};
  const std::vector<float> off = {0.75F, 0.25F, 0.5F, 0.5F + 2e-6F};
  // Just above w_tau fails, naming the weight; just below passes and is reported.
  const kf::Verdict v = kf::check_moe(kSmallMoe, y, ref.topk_idx, off, ref, 1.0, 1.5e-6);
  EXPECT_TRUE(v.ok) << v.reason;
  EXPECT_NEAR(v.max_w_err, 2e-6, 2e-7);
  const kf::Verdict bad = kf::check_moe(kSmallMoe, y, ref.topk_idx, off, ref, 1.0, 1.9e-6 / 2);
  EXPECT_FALSE(bad.ok);
  EXPECT_NE(bad.reason.find("weight"), std::string::npos) << bad.reason;
  EXPECT_EQ(bad.worst_index, 3);
  // The output tolerance does not loosen it.
  EXPECT_FALSE(kf::check_moe(kSmallMoe, y, ref.topk_idx, off, ref, 100.0, 1e-6).ok);
}

TEST(CheckMoeTest, OutputErrorIsHeldToTau) {
  const kf::MoeReference ref = small_moe_reference();
  const std::vector<float> w = {0.75F, 0.25F, 0.5F, 0.5F};
  const std::vector<float> within = {1.0F, -2.0F, 3.0F, 0.5F, 4.0F, -1.5F + 0.25F};
  const kf::Verdict ok = kf::check_moe(kSmallMoe, within, ref.topk_idx, w, ref, 0.5, 1e-6);
  EXPECT_TRUE(ok.ok) << ok.reason;
  EXPECT_EQ(ok.max_abs_err, 0.25);
  EXPECT_EQ(ok.max_ratio, 0.5);
  const kf::Verdict bad = kf::check_moe(kSmallMoe, within, ref.topk_idx, w, ref, 0.1, 1e-6);
  EXPECT_FALSE(bad.ok);
  EXPECT_EQ(bad.worst_index, 5);
}

TEST(CheckMoeTest, NonFiniteValuesFail) {
  const kf::MoeReference ref = small_moe_reference();
  std::vector<float> y = {1.0F, -2.0F, 3.0F, 0.5F, 4.0F, -1.5F};
  const std::vector<float> w = {0.75F, 0.25F, 0.5F, 0.5F};
  y[3] = std::numeric_limits<float>::quiet_NaN();
  const kf::Verdict v = kf::check_moe(kSmallMoe, y, ref.topk_idx, w, ref, 1.0, 1e-6);
  EXPECT_FALSE(v.ok);
  EXPECT_NE(v.reason.find("non-finite"), std::string::npos) << v.reason;
  y[3] = 0.5F;
  std::vector<float> bad_w = w;
  bad_w[1] = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(kf::check_moe(kSmallMoe, y, ref.topk_idx, bad_w, ref, 1.0, 1e-6).ok);
}

TEST(CheckMoeTest, SizeMismatchAndBadTauThrow) {
  const kf::MoeReference ref = small_moe_reference();
  const std::vector<float> y = {1.0F, -2.0F, 3.0F, 0.5F, 4.0F, -1.5F};
  const std::vector<float> w = {0.75F, 0.25F, 0.5F, 0.5F};
  EXPECT_THROW(kf::check_moe(kSmallMoe, std::vector<float>(5), ref.topk_idx, w, ref, 1.0, 1e-6),
               kf::Error);
  EXPECT_THROW(kf::check_moe(kSmallMoe, y, std::vector<int32_t>(3), w, ref, 1.0, 1e-6), kf::Error);
  EXPECT_THROW(kf::check_moe(kSmallMoe, y, ref.topk_idx, w, ref, 0.0, 1e-6), kf::Error);
  EXPECT_THROW(kf::check_moe(kSmallMoe, y, ref.topk_idx, w, ref, 1.0, 0.0), kf::Error);
}

}  // namespace
