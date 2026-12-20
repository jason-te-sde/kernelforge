#include "runtime/thread_pool.h"

#include <string>

#include "runtime/error.h"
#include "runtime/qos.h"

namespace kf {

ThreadPool::ThreadPool(int workers) : workers_(workers), owner_(std::this_thread::get_id()) {
  if (workers < 1) {
    throw Error("ThreadPool: workers must be at least 1, got " + std::to_string(workers));
  }
  set_current_thread_interactive();
  threads_.reserve(static_cast<size_t>(workers - 1));
  for (int w = 1; w < workers; ++w) {
    threads_.emplace_back([this, w] { worker_loop(w); });
  }
}

ThreadPool::~ThreadPool() {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  work_ready_.notify_all();
  for (std::thread& t : threads_) t.join();
}

void ThreadPool::run_share(int index, int64_t num_tasks, kf_task_fn fn, void* ctx) const {
  for (int64_t i = index; i < num_tasks; i += workers_) fn(ctx, i);
}

void ThreadPool::worker_loop(int index) {
  set_current_thread_interactive();
  uint64_t seen = 0;
  for (;;) {
    int64_t num_tasks = 0;
    kf_task_fn fn = nullptr;
    void* ctx = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      work_ready_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_) return;
      seen = generation_;
      num_tasks = num_tasks_;
      fn = fn_;
      ctx = ctx_;
    }
    run_share(index, num_tasks, fn, ctx);
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      --pending_;
    }
    work_done_.notify_one();
  }
}

void ThreadPool::parallel_for(int64_t num_tasks, kf_task_fn fn, void* ctx) {
  if (std::this_thread::get_id() != owner_) {
    throw Error("ThreadPool::parallel_for called from a thread that is not its owner thread");
  }
  if (num_tasks <= 0) return;
  if (workers_ > 1) {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      num_tasks_ = num_tasks;
      fn_ = fn;
      ctx_ = ctx;
      pending_ = workers_ - 1;
      ++generation_;
    }
    work_ready_.notify_all();
  }
  run_share(0, num_tasks, fn, ctx);
  if (workers_ > 1) {
    std::unique_lock<std::mutex> lock(mutex_);
    work_done_.wait(lock, [&] { return pending_ == 0; });
  }
}

kf_pool* ThreadPool::handle() { return reinterpret_cast<kf_pool*>(this); }

const kf_pool_api* ThreadPool::api() {
  static const kf_pool_api table = {
      [](const kf_pool* pool) { return reinterpret_cast<const ThreadPool*>(pool)->workers(); },
      [](kf_pool* pool, int64_t num_tasks, kf_task_fn fn, void* ctx) {
        reinterpret_cast<ThreadPool*>(pool)->parallel_for(num_tasks, fn, ctx);
      }};
  return &table;
}

}  // namespace kf
