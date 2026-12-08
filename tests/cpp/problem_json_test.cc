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
  EXPECT_THROW(kf::parse_problem("{\"op\":\"moe\"}"), kf::Error);
}

}  // namespace
