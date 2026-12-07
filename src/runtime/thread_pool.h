#ifndef KF_RUNTIME_THREAD_POOL_H
#define KF_RUNTIME_THREAD_POOL_H

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "kf/abi.h"

namespace kf {

// A fixed pool with static task assignment: task i runs on worker i % workers(), and the calling
// thread is worker 0. The static assignment makes the work of every thread, and so the result of
// a reduction that is split across tasks, independent of timing.
//
// Not thread-safe by design: parallel_for must be called from the thread that constructed the
// pool, and any other caller gets a kf::Error.
class ThreadPool {
 public:
  explicit ThreadPool(int workers);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int workers() const { return workers_; }

  // Runs fn(ctx, i) for every i in [0, num_tasks) and returns when all of them are done. Tasks
  // must not throw.
  void parallel_for(int64_t num_tasks, kf_task_fn fn, void* ctx);

  // The pool as the ABI sees it, and the function table that drives it.
  kf_pool* handle();
  static const kf_pool_api* api();

 private:
  void worker_loop(int index);
  void run_share(int index, int64_t num_tasks, kf_task_fn fn, void* ctx) const;

  const int workers_;
  const std::thread::id owner_;
  std::vector<std::thread> threads_;

  std::mutex mutex_;
  std::condition_variable work_ready_;
  std::condition_variable work_done_;
  uint64_t generation_ = 0;
  int pending_ = 0;
  bool stop_ = false;
  int64_t num_tasks_ = 0;
  kf_task_fn fn_ = nullptr;
  void* ctx_ = nullptr;
};

}  // namespace kf

#endif  // KF_RUNTIME_THREAD_POOL_H
