// Runs the built tools for a fraction of a second and checks that each prints one JSON object
// with a positive rate. The tool paths come from the environment, set by CTest.
#include <gtest/gtest.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

std::string run(const std::string& command) {
  std::string output;
  FILE* pipe = popen(command.c_str(), "r");
  if (pipe == nullptr) {
    return output;
  }
  std::array<char, 256> buffer{};
  while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
    output += buffer.data();
  }
  pclose(pipe);
  return output;
}

std::string tool_path(const char* variable) {
  const char* value = std::getenv(variable);
  // Quoted for the shell: the repository path may hold spaces.
  return value == nullptr ? std::string() : "'" + std::string(value) + "'";
}

// The number that follows `"key":` in a flat JSON object, or -1 when the key is missing.
double number_after(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\":";
  const size_t at = json.find(needle);
  if (at == std::string::npos) {
    return -1.0;
  }
  return std::strtod(json.c_str() + at + needle.size(), nullptr);
}

TEST(ToolsSmokeTest, PeakReportsPositiveGflops) {
  const std::string tool = tool_path("KF_PEAK_BIN");
  ASSERT_FALSE(tool.empty()) << "KF_PEAK_BIN is not set; run through ctest";
  const std::string out = run(tool + " --threads 1 --seconds 0.2");
  EXPECT_NE(out.find("\"tool\":\"kf-peak\""), std::string::npos) << out;
  EXPECT_EQ(number_after(out, "threads"), 1.0) << out;
  EXPECT_GT(number_after(out, "gflops"), 0.0) << out;
}

TEST(ToolsSmokeTest, StreamReadReportsPositiveBandwidth) {
  const std::string tool = tool_path("KF_STREAM_BIN");
  ASSERT_FALSE(tool.empty()) << "KF_STREAM_BIN is not set; run through ctest";
  const std::string out =
      run(tool + " --kernel read --bytes-per-array 1048576 --threads 1 --seconds 0.2");
  EXPECT_NE(out.find("\"tool\":\"kf-stream\""), std::string::npos) << out;
  EXPECT_NE(out.find("\"kernel\":\"read\""), std::string::npos) << out;
  EXPECT_GT(number_after(out, "gbps"), 0.0) << out;
}

TEST(ToolsSmokeTest, StreamTriadReportsPositiveBandwidth) {
  const std::string tool = tool_path("KF_STREAM_BIN");
  ASSERT_FALSE(tool.empty()) << "KF_STREAM_BIN is not set; run through ctest";
  const std::string out =
      run(tool + " --kernel triad --bytes-per-array 1048576 --threads 2 --seconds 0.2");
  EXPECT_NE(out.find("\"kernel\":\"triad\""), std::string::npos) << out;
  EXPECT_GT(number_after(out, "gbps"), 0.0) << out;
}

TEST(ToolsSmokeTest, MicrokernelTimesEveryCell) {
  const std::string tool = tool_path("KF_MICROKERNEL_BIN");
  ASSERT_FALSE(tool.empty()) << "KF_MICROKERNEL_BIN is not set; run through ctest";
  const std::string out = run(tool + " --seconds 0.005 --repeats 1");
  EXPECT_NE(out.find("\"tool\":\"kf-microkernel\""), std::string::npos) << out;
  size_t cells = 0;
  for (size_t at = out.find("\"gflops\":"); at != std::string::npos;
       at = out.find("\"gflops\":", at + 1)) {
    EXPECT_GT(std::strtod(out.c_str() + at + 9, nullptr), 0.0) << out;
    ++cells;
  }
  EXPECT_EQ(cells, 160U) << out;  // ten tiles x four unrolls x four packing choices
}

TEST(ToolsSmokeTest, MicrokernelExpModeTimesOnlyExp) {
  const std::string tool = tool_path("KF_MICROKERNEL_BIN");
  ASSERT_FALSE(tool.empty()) << "KF_MICROKERNEL_BIN is not set; run through ctest";
  const std::string out = run(tool + " --exp --seconds 0.01 --repeats 1");
  EXPECT_NE(out.find("\"tool\":\"kf-microkernel\""), std::string::npos) << out;
  EXPECT_NE(out.find("\"mode\":\"exp\""), std::string::npos) << out;
  EXPECT_GT(number_after(out, "exp_libm"), 0.0) << out;
  EXPECT_GT(number_after(out, "exp_neon_poly"), 0.0) << out;
  EXPECT_EQ(out.find("\"gflops\""), std::string::npos) << "the GEMM table must not be measured";
  EXPECT_EQ(number_after(out, "threads"), 1.0) << out;
}

TEST(ToolsSmokeTest, MicrokernelRejectsAnUnknownArgument) {
  const std::string tool = tool_path("KF_MICROKERNEL_BIN");
  ASSERT_FALSE(tool.empty());
  const std::string out = run(tool + " --bogus 1 2>&1; echo rc=$?");
  EXPECT_NE(out.find("rc=2"), std::string::npos) << out;
  EXPECT_NE(out.find("bogus"), std::string::npos) << out;
}

TEST(ToolsSmokeTest, StreamRejectsAnUnknownKernel) {
  const std::string tool = tool_path("KF_STREAM_BIN");
  ASSERT_FALSE(tool.empty());
  const std::string out = run(
      tool + " --kernel nope --bytes-per-array 1024 --threads 1 --seconds 0.1 2>&1; echo rc=$?");
  EXPECT_NE(out.find("rc=2"), std::string::npos) << out;
  EXPECT_NE(out.find("nope"), std::string::npos) << out;
}

#ifdef __APPLE__
// Without root the probe cannot open the counters; it must say so as JSON and exit 0.
TEST(ToolsSmokeTest, CountersProbeAnswersWithJsonEvenWithoutRoot) {
  const std::string tool = tool_path("KF_COUNTERS_PROBE_BIN");
  ASSERT_FALSE(tool.empty()) << "KF_COUNTERS_PROBE_BIN is not set; run through ctest";
  const std::string out = run(tool + " 2>/dev/null; echo rc=$?");
  EXPECT_NE(out.find("{\"available\":"), std::string::npos) << out;
  EXPECT_NE(out.find("rc=0"), std::string::npos) << out;
}
#endif

}  // namespace
