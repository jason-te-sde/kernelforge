#include "runtime/problem_json.h"

#include <gtest/gtest.h>

#include <string>

#include "runtime/error.h"

namespace {

TEST(ProblemJsonTest, ParsesAnAttentionProblemAndWritesItBack) {
  const std::string json =
      "{\"op\": \"attention\", \"heads\": 8, \"seq_len\": 2048, \"head_dim\": 64, "
      "\"causal\": false}";
  const kf::ProblemSpec spec = kf::parse_problem(json);
  EXPECT_EQ(spec.op, KF_OP_ATTENTION);
  EXPECT_EQ(spec.attention.heads, 8);
  EXPECT_EQ(spec.attention.seq_len, 2048);
  EXPECT_EQ(spec.attention.head_dim, 64);
  EXPECT_FALSE(spec.attention.causal);
  const kf::ProblemSpec again = kf::parse_problem(kf::problem_json(spec));
  EXPECT_EQ(kf::problem_id(again), kf::problem_id(spec));
}

TEST(ProblemJsonTest, AttentionIdMatchesThePythonOne) {
  kf::ProblemSpec spec = kf::parse_problem(
      "{\"op\":\"attention\",\"heads\":3,\"seq_len\":130,\"head_dim\":64,\"causal\":true}");
  EXPECT_EQ(kf::problem_id(spec), "attention-h3-l130-d64-causal");
  spec.attention.causal = false;
  EXPECT_EQ(kf::problem_id(spec), "attention-h3-l130-d64-noncausal");
}

TEST(ProblemJsonTest, AttentionValidationShapesKeepHeadDimAndMask) {
  const kf::ProblemSpec spec = kf::parse_problem(
      "{\"op\":\"attention\",\"heads\":8,\"seq_len\":2048,\"head_dim\":32,\"causal\":true}");
  const std::vector<kf::ProblemSpec> shapes = kf::validation_shapes(spec);
  ASSERT_EQ(shapes.size(), 3U);
  const int64_t heads[] = {1, 2, 3};
  const int64_t lengths[] = {1, 17, 130};
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(shapes[i].op, KF_OP_ATTENTION);
    EXPECT_EQ(shapes[i].attention.heads, heads[i]);
    EXPECT_EQ(shapes[i].attention.seq_len, lengths[i]);
    EXPECT_EQ(shapes[i].attention.head_dim, 32);
    EXPECT_TRUE(shapes[i].attention.causal);
  }
}

TEST(ProblemJsonTest, AttentionFieldsAreChecked) {
  EXPECT_THROW(kf::parse_problem("{\"op\":\"attention\",\"heads\":1,\"seq_len\":4,"
                                 "\"head_dim\":4}"),
               kf::Error);  // no causal
  EXPECT_THROW(kf::parse_problem("{\"op\":\"attention\",\"heads\":0,\"seq_len\":4,"
                                 "\"head_dim\":4,\"causal\":false}"),
               kf::Error);
  EXPECT_THROW(kf::parse_problem("{\"op\":\"attention\",\"heads\":1,\"seq_len\":4,"
                                 "\"head_dim\":4,\"causal\":maybe}"),
               kf::Error);
}

TEST(ProblemJsonTest, GemmStillParses) {
  const kf::ProblemSpec spec =
      kf::parse_problem("{\"op\":\"gemm\",\"m\":2,\"n\":3,\"k\":4,\"epilogue\":\"bias\"}");
  EXPECT_EQ(spec.op, KF_OP_GEMM);
  EXPECT_EQ(kf::problem_id(spec), "gemm-2x3x4-bias");
  EXPECT_THROW(kf::parse_problem("{\"op\":\"conv\"}"), kf::Error);
}

TEST(ProblemJsonTest, ParsesAMoeProblemAndWritesItBack) {
  const std::string json =
      "{\"op\":\"moe\",\"tokens\":1024,\"d_model\":1024,\"d_ff\":2048,\"experts\":8,"
      "\"top_k\":2,\"skew\":\"half_to_one\"}";
  const kf::ProblemSpec spec = kf::parse_problem(json);
  EXPECT_EQ(spec.op, KF_OP_MOE);
  EXPECT_EQ(spec.moe.tokens, 1024);
  EXPECT_EQ(spec.moe.d_model, 1024);
  EXPECT_EQ(spec.moe.d_ff, 2048);
  EXPECT_EQ(spec.moe.experts, 8);
  EXPECT_EQ(spec.moe.top_k, 2);
  EXPECT_EQ(spec.moe.skew, kf::MoeSkew::kHalfToOne);
  const kf::ProblemSpec again = kf::parse_problem(kf::problem_json(spec));
  EXPECT_EQ(kf::problem_id(again), kf::problem_id(spec));
  EXPECT_EQ(kf::problem_id(spec), "moe-t1024-d1024-f2048-e8-k2-half_to_one");
}

TEST(ProblemJsonTest, MoeValidationShapesKeepExpertsTopKAndSkew) {
  const kf::ProblemSpec spec = kf::parse_problem(
      "{\"op\":\"moe\",\"tokens\":1024,\"d_model\":1024,\"d_ff\":2048,\"experts\":8,"
      "\"top_k\":2,\"skew\":\"none\"}");
  const std::vector<kf::ProblemSpec> shapes = kf::validation_shapes(spec);
  ASSERT_EQ(shapes.size(), 3U);
  const int64_t tokens[] = {1, 7, 129};
  const int64_t d_model[] = {13, 18, 67};
  const int64_t d_ff[] = {19, 41, 300};
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(shapes[i].op, KF_OP_MOE);
    EXPECT_EQ(shapes[i].moe.tokens, tokens[i]);
    EXPECT_EQ(shapes[i].moe.d_model, d_model[i]);
    EXPECT_EQ(shapes[i].moe.d_ff, d_ff[i]);
    EXPECT_EQ(shapes[i].moe.experts, 8);
    EXPECT_EQ(shapes[i].moe.top_k, 2);
    EXPECT_EQ(shapes[i].moe.skew, kf::MoeSkew::kNone);
  }
}

TEST(ProblemJsonTest, MoeFieldsAreChecked) {
  const std::string base =
      "{\"op\":\"moe\",\"tokens\":4,\"d_model\":4,\"d_ff\":4,\"experts\":4,\"top_k\":2,";
  EXPECT_NO_THROW(kf::parse_problem(base + "\"skew\":\"none\"}"));
  EXPECT_THROW(kf::parse_problem(base + "\"skew\":\"lopsided\"}"), kf::Error);
  EXPECT_THROW(kf::parse_problem(base.substr(0, base.size() - 1) + "}"), kf::Error);  // no skew
  EXPECT_THROW(kf::parse_problem("{\"op\":\"moe\",\"tokens\":0,\"d_model\":4,\"d_ff\":4,"
                                 "\"experts\":4,\"top_k\":2,\"skew\":\"none\"}"),
               kf::Error);
  EXPECT_THROW(kf::parse_problem("{\"op\":\"moe\",\"tokens\":4,\"d_model\":4,\"d_ff\":4,"
                                 "\"experts\":2,\"top_k\":3,\"skew\":\"none\"}"),
               kf::Error);  // top_k above the experts
}

}  // namespace
