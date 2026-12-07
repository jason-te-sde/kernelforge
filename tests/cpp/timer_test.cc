#include "runtime/timer.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "runtime/error.h"

namespace {

TEST(TimerTest, SummarizeMedianAndIqr) {
  const kf::TimingStats s = kf::summarize({5, 1, 3, 2, 4}, false);
  EXPECT_EQ(s.median_ns, 3);
  EXPECT_EQ(s.p25_ns, 2);
  EXPECT_EQ(s.p75_ns, 4);
  EXPECT_EQ(s.min_ns, 1);
  EXPECT_EQ(s.repeats, 5);
  EXPECT_FALSE(s.truncated);
  EXPECT_NEAR(s.cv, std::sqrt(2.0) / 3.0, 1e-12);
  EXPECT_EQ(s.samples_ns, (std::vector<int64_t>{5, 1, 3, 2, 4}));
}

TEST(TimerTest, SummarizeKeepsTruncatedFlag) { EXPECT_TRUE(kf::summarize({7}, true).truncated); }

TEST(TimerTest, SummarizeRejectsEmptySamples) { EXPECT_THROW(kf::summarize({}, false), kf::Error); }

TEST(TimerTest, NowIsMonotonic) {
  const int64_t a = kf::now_ns();
  const int64_t b = kf::now_ns();
  EXPECT_LE(a, b);
}

}  // namespace
