#include "runtime/inputs.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "runtime/error.h"
#include "runtime/npy.h"

namespace {

TEST(InputsTest, Splitmix64ReferenceValues) {
  uint64_t state = 0;
  EXPECT_EQ(kf::splitmix64(state), 0xE220A8397B1DCDAFull);
  EXPECT_EQ(kf::splitmix64(state), 0x6E789E6AA1B965F4ull);
  EXPECT_EQ(kf::splitmix64(state), 0x06C45D188009454Full);
}

TEST(InputsTest, SameSeedSameStreamIsIdentical) {
  std::vector<float> a(1024), b(1024);
  kf::fill_normal(a, 42, 3, 1.0);
  kf::fill_normal(b, 42, 3, 1.0);
  EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
}

TEST(InputsTest, DifferentStreamsDiffer) {
  std::vector<float> a(1024), b(1024);
  kf::fill_normal(a, 42, 3, 1.0);
  kf::fill_normal(b, 42, 4, 1.0);
  EXPECT_NE(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
}

TEST(InputsTest, OddLengthIsFilled) {
  std::vector<float> a(7, 123.0f);
  kf::fill_normal(a, 1, 0, 1.0);
  for (float v : a) EXPECT_NE(v, 123.0f);
}

TEST(InputsTest, MomentsAreNormal) {
  std::vector<float> a(1000000);
  kf::fill_normal(a, 7, 0, 2.0);
  double sum = 0;
  for (float v : a) sum += static_cast<double>(v);
  const double mean = sum / static_cast<double>(a.size());
  double ss = 0;
  for (float v : a) ss += (static_cast<double>(v) - mean) * (static_cast<double>(v) - mean);
  const double var = ss / static_cast<double>(a.size());
  EXPECT_LT(std::abs(mean), 0.01);
  EXPECT_LT(std::abs(var - 4.0), 0.04);
}

std::string read_all(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

TEST(NpyTest, WritesVersion1HeaderAndPayloadForFloat) {
  const auto path = std::filesystem::temp_directory_path() / "kf_npy_float_test.npy";
  const std::vector<float> data{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  kf::write_npy(path, data, {2, 3});
  const std::string bytes = read_all(path);
  std::filesystem::remove(path);
  ASSERT_GE(bytes.size(), 10u);
  EXPECT_EQ(bytes.substr(0, 8), std::string("\x93NUMPY\x01\x00", 8));
  const size_t header_len = static_cast<unsigned char>(bytes[8]) |
                            (static_cast<size_t>(static_cast<unsigned char>(bytes[9])) << 8);
  EXPECT_EQ((10 + header_len) % 64, 0u);
  const std::string header = bytes.substr(10, header_len);
  EXPECT_NE(header.find("'descr': '<f4'"), std::string::npos) << header;
  EXPECT_NE(header.find("'fortran_order': False"), std::string::npos) << header;
  EXPECT_NE(header.find("'shape': (2, 3)"), std::string::npos) << header;
  EXPECT_EQ(header.back(), '\n');
  ASSERT_EQ(bytes.size(), 10 + header_len + data.size() * sizeof(float));
  EXPECT_EQ(std::memcmp(bytes.data() + 10 + header_len, data.data(), data.size() * sizeof(float)),
            0);
}

TEST(NpyTest, DescriptorsForDoubleAndInt32AndOneDimShape) {
  const auto path = std::filesystem::temp_directory_path() / "kf_npy_other_test.npy";
  kf::write_npy(path, std::vector<double>{1.0, 2.0, 3.0}, {3});
  std::string header = read_all(path).substr(10, 118);
  EXPECT_NE(header.find("'descr': '<f8'"), std::string::npos) << header;
  EXPECT_NE(header.find("'shape': (3,)"), std::string::npos) << header;
  kf::write_npy(path, std::vector<int32_t>{1, 2}, {2, 1});
  header = read_all(path).substr(10, 118);
  EXPECT_NE(header.find("'descr': '<i4'"), std::string::npos) << header;
  std::filesystem::remove(path);
}

TEST(NpyTest, ShapeMustMatchElementCount) {
  const auto path = std::filesystem::temp_directory_path() / "kf_npy_bad_test.npy";
  EXPECT_THROW(kf::write_npy(path, std::vector<float>{1.0f, 2.0f}, {3}), kf::Error);
}

}  // namespace
