// kf-peak --threads N --seconds S
//
// Measures the NEON fp32 FMA peak: each thread runs 24 independent vfmaq_f32 accumulator chains,
// so the loop is limited by FMA throughput and not by FMA latency. One iteration is 24 FMAs of 4
// lanes, 8 FLOPs each.
#include <arm_neon.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

#include "runtime/error.h"
#include "runtime/thread_pool.h"
#include "runtime/timer.h"
#include "tools/tool_args.h"

namespace {

constexpr int kChains = 24;
constexpr double kFlopsPerIteration = kChains * 8.0;
constexpr int64_t kItersPerClockCheck = 16384;

struct Slot {
  double seconds = 0.0;
  double iterations = 0.0;
  float sink = 0.0F;  // keeps the accumulators alive
  double target_seconds = 0.0;
};

void run_chains(void* ctx, int64_t index) {
  auto& slot = static_cast<std::vector<Slot>*>(ctx)->at(static_cast<size_t>(index));
  float32x4_t acc[kChains];
  for (int i = 0; i < kChains; ++i) {
    acc[i] = vdupq_n_f32(1.0F + 0.01F * static_cast<float>(i));
  }
  // The product a * b is tiny, so the accumulators stay near their start values.
  // Read through volatile so that the compiler cannot treat the operands as constants and fold
  // the loop away.
  volatile float a_in = 1.0F;
  volatile float b_in = 1e-9F;
  const float32x4_t a = vdupq_n_f32(a_in);
  const float32x4_t b = vdupq_n_f32(b_in);
  const int64_t budget_ns = static_cast<int64_t>(slot.target_seconds * 1e9);
  const int64_t start = kf::now_ns();
  int64_t end = start;
  int64_t chunks = 0;
  while (end - start < budget_ns) {
    for (int64_t it = 0; it < kItersPerClockCheck; ++it) {
      for (int i = 0; i < kChains; ++i) {
        acc[i] = vfmaq_f32(acc[i], a, b);
      }
    }
    ++chunks;
    end = kf::now_ns();
  }
  float32x4_t total = acc[0];
  for (int i = 1; i < kChains; ++i) {
    total = vaddq_f32(total, acc[i]);
  }
  slot.sink = vaddvq_f32(total);
  slot.seconds = static_cast<double>(end - start) * 1e-9;
  slot.iterations = static_cast<double>(chunks) * static_cast<double>(kItersPerClockCheck);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const kf::tools::Args args(argc, argv);
    const int64_t threads = args.integer("threads");
    const double seconds = args.number("seconds");
    if (threads < 1 || threads > 256) {
      throw kf::Error("--threads must be in [1, 256]");
    }
    if (!(seconds > 0.0)) {
      throw kf::Error("--seconds must be positive");
    }
    std::vector<Slot> slots(static_cast<size_t>(threads));
    for (Slot& slot : slots) {
      slot.target_seconds = seconds;
    }
    kf::ThreadPool pool(static_cast<int>(threads));
    pool.parallel_for(threads, &run_chains, &slots);
    // Each thread's rate over its own window, summed: the threads start within microseconds of
    // each other, and a thread that finishes early does not dilute the others.
    double gflops = 0.0;
    for (const Slot& slot : slots) {
      gflops += slot.iterations * kFlopsPerIteration / slot.seconds * 1e-9;
    }
    std::printf("{\"tool\":\"kf-peak\",\"threads\":%lld,\"seconds\":%.6g,\"gflops\":%.6g}\n",
                static_cast<long long>(threads), seconds, gflops);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "kf-peak: %s\n", e.what());
    return 2;
  }
}
