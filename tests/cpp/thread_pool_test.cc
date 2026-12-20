#include "runtime/thread_pool.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "runtime/error.h"

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace {

struct Counters {
  explicit Counters(int64_t n) : hits(static_cast<size_t>(n)) {}
  std::vector<std::atomic<int>> hits;
};

void count_task(void* ctx, int64_t i) {
  auto* c = static_cast<Counters*>(ctx);
  c->hits[static_cast<size_t>(i)].fetch_add(1);
}

TEST(ThreadPoolTest, RunsEveryTaskExactlyOnce) {
  for (int workers : {1, 2, 8}) {
    kf::ThreadPool pool(workers);
    EXPECT_EQ(pool.workers(), workers);
    for (int64_t num_tasks : {0, 1, 7, 1000}) {
      Counters counters(num_tasks);
      pool.parallel_for(num_tasks, &count_task, &counters);
      for (int64_t i = 0; i < num_tasks; ++i) {
        EXPECT_EQ(counters.hits[static_cast<size_t>(i)].load(), 1)
            << "workers=" << workers << " num_tasks=" << num_tasks << " task=" << i;
      }
    }
  }
}

TEST(ThreadPoolTest, AssignsTaskIToWorkerIModuloWorkers) {
  constexpr int kWorkers = 3;
  kf::ThreadPool pool(kWorkers);
  struct Seen {
    std::vector<std::thread::id> ids = std::vector<std::thread::id>(30);
  } seen;
  pool.parallel_for(
      30,
      [](void* ctx, int64_t i) {
        static_cast<Seen*>(ctx)->ids[static_cast<size_t>(i)] = std::this_thread::get_id();
      },
      &seen);
  for (size_t i = 0; i < 30; ++i) {
    EXPECT_EQ(seen.ids[i], seen.ids[i % kWorkers]) << "task " << i;
  }
  EXPECT_EQ(seen.ids[0], std::this_thread::get_id());
}

TEST(ThreadPoolTest, RejectsInvalidWorkerCount) {
  EXPECT_THROW(kf::ThreadPool(0), kf::Error);
  EXPECT_THROW(kf::ThreadPool(-3), kf::Error);
}

TEST(ThreadPoolTest, RejectsCallFromForeignThread) {
  kf::ThreadPool pool(2);
  std::string message;
  bool threw = false;
  std::thread foreign([&] {
    try {
      pool.parallel_for(4, [](void*, int64_t) {}, nullptr);
    } catch (const kf::Error& e) {
      threw = true;
      message = e.what();
    }
  });
  foreign.join();
  EXPECT_TRUE(threw);
  EXPECT_NE(message.find("owner thread"), std::string::npos) << message;
}

TEST(ThreadPoolTest, AbiTableDispatchesToThePool) {
  kf::ThreadPool pool(2);
  const kf_pool_api* api = kf::ThreadPool::api();
  EXPECT_EQ(api->workers(pool.handle()), 2);
  Counters counters(10);
  api->parallel_for(pool.handle(), 10, &count_task, &counters);
  for (const auto& h : counters.hits) EXPECT_EQ(h.load(), 1);
}

#ifdef __APPLE__
TEST(ThreadPoolTest, WorkersRunAtInteractiveQos) {
  kf::ThreadPool pool(4);
  std::atomic<int> interactive{0};
  pool.parallel_for(
      4,
      [](void* ctx, int64_t) {
        if (qos_class_self() == QOS_CLASS_USER_INTERACTIVE) {
          static_cast<std::atomic<int>*>(ctx)->fetch_add(1);
        }
      },
      &interactive);
  EXPECT_EQ(interactive.load(), 4);
}
#endif

}  // namespace
