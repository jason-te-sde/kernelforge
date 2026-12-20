#ifndef KF_RUNTIME_LOADER_H
#define KF_RUNTIME_LOADER_H

#include <atomic>
#include <cstdint>
#include <filesystem>

#include "kf/abi.h"
#include "runtime/thread_pool.h"

namespace kf {

// A generated kernel library opened with dlopen. The library is closed when the last owner is
// destroyed; the object can be moved but not copied.
class LoadedKernel {
 public:
  // Opens `path` (RTLD_NOW | RTLD_LOCAL) and resolves the three ABI symbols. Throws kf::Error,
  // naming the library, when it cannot be opened, lacks a symbol, or reports an ABI version other
  // than KF_ABI_VERSION.
  static LoadedKernel open(const std::filesystem::path& path);

  LoadedKernel(LoadedKernel&& other) noexcept;
  LoadedKernel& operator=(LoadedKernel&& other) noexcept;
  LoadedKernel(const LoadedKernel&) = delete;
  LoadedKernel& operator=(const LoadedKernel&) = delete;
  ~LoadedKernel();

  const kf_kernel_info& info() const { return *info_; }

  // Runs the kernel on `pool` and returns its status (0 = success).
  int run(kf_args& args, ThreadPool& pool) const;

  int64_t workspace_bytes(const kf_args& args) const;

  // The largest number of tasks the kernel has asked the pool to run in one parallel_for so far:
  // the kernel's thread count, which the ABI does not otherwise report.
  int64_t observed_tasks() const {
    return std::atomic_ref<int64_t>(observed_tasks_).load(std::memory_order_relaxed);
  }

 private:
  LoadedKernel() = default;

  void* handle_ = nullptr;
  decltype(&kf_kernel_v1) kernel_ = nullptr;
  decltype(&kf_workspace_bytes_v1) workspace_ = nullptr;
  const kf_kernel_info* info_ = nullptr;
  mutable int64_t observed_tasks_ = 0;
};

}  // namespace kf

#endif  // KF_RUNTIME_LOADER_H
