#include "runtime/loader.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <string>

#include "runtime/error.h"

namespace {

std::filesystem::path fake(const char* variable) {
  const char* path = std::getenv(variable);
  EXPECT_NE(path, nullptr) << variable << " is not set";
  return path != nullptr ? path : "";
}

std::string message_of(const std::filesystem::path& lib) {
  try {
    kf::LoadedKernel::open(lib);
  } catch (const kf::Error& error) {
    return error.what();
  }
  return "";
}

TEST(LoaderTest, LoadsAWellFormedLibrary) {
  const kf::LoadedKernel kernel = kf::LoadedKernel::open(fake("KF_FAKE_OK_LIB"));
  EXPECT_EQ(kernel.info().abi_version, KF_ABI_VERSION);
  EXPECT_STREQ(kernel.info().schedule_hash, "fake");
  kf_args args{};
  EXPECT_EQ(kernel.workspace_bytes(args), 0);
}

TEST(LoaderTest, RejectsAbiMismatch) {
  const std::string message = message_of(fake("KF_FAKE_ABI99_LIB"));
  EXPECT_NE(message.find("ABI version 99, expected 1"), std::string::npos) << message;
}

TEST(LoaderTest, RejectsAMissingSymbolNamingIt) {
  const std::string message = message_of(fake("KF_FAKE_NO_KERNEL_LIB"));
  EXPECT_NE(message.find("kf_kernel_v1"), std::string::npos) << message;
}

TEST(LoaderTest, RejectsAMissingFileNamingIt) {
  const std::string message = message_of("/nonexistent/kernel.so");
  EXPECT_NE(message.find("/nonexistent/kernel.so"), std::string::npos) << message;
}

}  // namespace
