#include "runtime/loader.h"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <string>
#include <utility>

#include "runtime/error.h"

namespace kf {
namespace {

// Where the pool wrapper records the task counts of the kernel that is running on this thread.
thread_local int64_t* g_task_sink = nullptr;

int pool_workers(const kf_pool* pool) { return ThreadPool::api()->workers(pool); }

void pool_parallel_for(kf_pool* pool, int64_t num_tasks, kf_task_fn fn, void* ctx) {
  if (g_task_sink != nullptr) {
    // Two threads may run the same loaded kernel at once, and both record into it.
    std::atomic_ref<int64_t> sink(*g_task_sink);
    int64_t seen = sink.load(std::memory_order_relaxed);
    while (seen < num_tasks &&
           !sink.compare_exchange_weak(seen, num_tasks, std::memory_order_relaxed)) {
    }
  }
  ThreadPool::api()->parallel_for(pool, num_tasks, fn, ctx);
}

const kf_pool_api kRecordingApi = {pool_workers, pool_parallel_for};

template <class Fn>
Fn resolve(void* handle, const std::filesystem::path& path, const char* name) {
  void* symbol = dlsym(handle, name);
  if (symbol == nullptr) {
    const char* reason = dlerror();
    throw Error(path.string() + ": missing symbol " + name +
                (reason != nullptr ? std::string(" (") + reason + ")" : ""));
  }
  return reinterpret_cast<Fn>(symbol);
}

}  // namespace

LoadedKernel LoadedKernel::open(const std::filesystem::path& path) {
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* reason = dlerror();
    throw Error("cannot load kernel library " + path.string() + ": " +
                (reason != nullptr ? reason : "unknown error"));
  }
  LoadedKernel kernel;
  kernel.handle_ = handle;  // from here on the destructor closes it, including on a throw
  kernel.kernel_ = resolve<decltype(&kf_kernel_v1)>(handle, path, "kf_kernel_v1");
  kernel.workspace_ =
      resolve<decltype(&kf_workspace_bytes_v1)>(handle, path, "kf_workspace_bytes_v1");
  const auto info_fn = resolve<decltype(&kf_kernel_info_v1)>(handle, path, "kf_kernel_info_v1");
  kernel.info_ = info_fn();
  if (kernel.info_ == nullptr) {
    throw Error(path.string() + ": kf_kernel_info_v1 returned null");
  }
  if (kernel.info_->abi_version != KF_ABI_VERSION) {
    throw Error(path.string() + ": ABI version " + std::to_string(kernel.info_->abi_version) +
                ", expected " + std::to_string(KF_ABI_VERSION));
  }
  return kernel;
}

LoadedKernel::LoadedKernel(LoadedKernel&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      kernel_(other.kernel_),
      workspace_(other.workspace_),
      info_(other.info_),
      observed_tasks_(other.observed_tasks_) {}

LoadedKernel& LoadedKernel::operator=(LoadedKernel&& other) noexcept {
  if (this != &other) {
    if (handle_ != nullptr) dlclose(handle_);
    handle_ = std::exchange(other.handle_, nullptr);
    kernel_ = other.kernel_;
    workspace_ = other.workspace_;
    info_ = other.info_;
    observed_tasks_ = other.observed_tasks_;
  }
  return *this;
}

LoadedKernel::~LoadedKernel() {
  if (handle_ != nullptr) dlclose(handle_);
}

int LoadedKernel::run(kf_args& args, ThreadPool& pool) const {
  int64_t* const previous = std::exchange(g_task_sink, &observed_tasks_);
  const int status = kernel_(&args, pool.handle(), &kRecordingApi);
  g_task_sink = previous;
  return status;
}

int64_t LoadedKernel::workspace_bytes(const kf_args& args) const { return workspace_(&args); }

}  // namespace kf
