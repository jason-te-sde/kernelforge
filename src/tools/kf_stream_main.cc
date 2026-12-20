// kf-stream --kernel read|triad --bytes-per-array B --threads N --seconds S
//
// Streaming bandwidth. B is the size of each array in total, split evenly over the threads, so
// the working set is the same at every thread count. `read` sums one array and counts B bytes
// per pass. `triad` computes a = b + s * c and counts 3B bytes per pass; the write-allocate read
// of `a` is not counted.
#include <arm_neon.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "runtime/error.h"
#include "runtime/thread_pool.h"
#include "runtime/timer.h"
#include "tools/tool_args.h"

namespace {

constexpr size_t kAlign = 128;       // one cache line on Apple silicon
constexpr size_t kBlockFloats = 32;  // 128 bytes: one line per loop trip

struct Free {
  void operator()(float* p) const { std::free(p); }
};
using Buffer = std::unique_ptr<float, Free>;

Buffer allocate(size_t floats, float value) {
  void* raw = std::aligned_alloc(kAlign, floats * sizeof(float));
  if (raw == nullptr) {
    throw kf::Error("cannot allocate " + std::to_string(floats * sizeof(float)) + " bytes");
  }
  Buffer buffer(static_cast<float*>(raw));
  for (size_t i = 0; i < floats; ++i) {
    buffer.get()[i] = value;
  }
  return buffer;
}

struct Slot {
  Buffer a;
  Buffer b;
  Buffer c;
  size_t floats = 0;
  bool triad = false;
  double target_seconds = 0.0;
  double seconds = 0.0;
  double bytes = 0.0;
  float sink = 0.0F;
};

float read_pass(const float* x, size_t floats) {
  float32x4_t acc[8];
  for (auto& lane : acc) {
    lane = vdupq_n_f32(0.0F);
  }
  for (size_t i = 0; i < floats; i += kBlockFloats) {
    for (size_t k = 0; k < 8; ++k) {
      acc[k] = vaddq_f32(acc[k], vld1q_f32(x + i + 4 * k));
    }
  }
  float32x4_t total = acc[0];
  for (size_t k = 1; k < 8; ++k) {
    total = vaddq_f32(total, acc[k]);
  }
  return vaddvq_f32(total);
}

void triad_pass(float* a, const float* b, const float* c, size_t floats, float s) {
  const float32x4_t scale = vdupq_n_f32(s);
  for (size_t i = 0; i < floats; i += 4) {
    vst1q_f32(a + i, vfmaq_f32(vld1q_f32(b + i), vld1q_f32(c + i), scale));
  }
}

void run_stream(void* ctx, int64_t index) {
  Slot& slot = static_cast<std::vector<Slot>*>(ctx)->at(static_cast<size_t>(index));
  const int64_t budget_ns = static_cast<int64_t>(slot.target_seconds * 1e9);
  const int64_t start = kf::now_ns();
  int64_t end = start;
  int64_t passes = 0;
  float sink = 0.0F;
  while (end - start < budget_ns) {
    if (slot.triad) {
      triad_pass(slot.a.get(), slot.b.get(), slot.c.get(), slot.floats, 0.5F);
    } else {
      sink += read_pass(slot.b.get(), slot.floats);
    }
    ++passes;
    end = kf::now_ns();
  }
  slot.sink = sink;
  slot.seconds = static_cast<double>(end - start) * 1e-9;
  const double per_pass = static_cast<double>(slot.floats * sizeof(float));
  slot.bytes = static_cast<double>(passes) * per_pass * (slot.triad ? 3.0 : 1.0);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const kf::tools::Args args(argc, argv);
    const std::string kernel = args.text("kernel");
    const int64_t bytes_per_array = args.integer("bytes-per-array");
    const int64_t threads = args.integer("threads");
    const double seconds = args.number("seconds");
    if (kernel != "read" && kernel != "triad") {
      throw kf::Error("--kernel must be read or triad, got: " + kernel);
    }
    if (threads < 1 || threads > 256) {
      throw kf::Error("--threads must be in [1, 256]");
    }
    if (!(seconds > 0.0)) {
      throw kf::Error("--seconds must be positive");
    }
    // Every thread gets a whole number of 128-byte blocks, at least one.
    constexpr int64_t kBlockBytes = 128;  // kBlockFloats floats
    static_assert(kBlockBytes == kBlockFloats * sizeof(float));
    const int64_t block_bytes = kBlockBytes;
    const int64_t blocks_per_thread = bytes_per_array / block_bytes / threads;
    if (blocks_per_thread < 1) {
      throw kf::Error("--bytes-per-array " + std::to_string(bytes_per_array) +
                      " is too small for " + std::to_string(threads) + " threads");
    }
    const size_t floats = static_cast<size_t>(blocks_per_thread * block_bytes) / sizeof(float);
    const bool triad = kernel == "triad";

    std::vector<Slot> slots(static_cast<size_t>(threads));
    for (Slot& slot : slots) {
      slot.floats = floats;
      slot.triad = triad;
      slot.target_seconds = seconds;
      slot.b = allocate(floats, 1.0F);
      if (triad) {
        slot.a = allocate(floats, 0.0F);
        slot.c = allocate(floats, 2.0F);
      }
    }
    kf::ThreadPool pool(static_cast<int>(threads));
    pool.parallel_for(threads, &run_stream, &slots);
    double gbps = 0.0;
    for (const Slot& slot : slots) {
      gbps += slot.bytes / slot.seconds * 1e-9;
    }
    std::printf(
        "{\"tool\":\"kf-stream\",\"kernel\":\"%s\",\"bytes_per_array\":%lld,\"threads\":%lld,"
        "\"gbps\":%.6g}\n",
        kernel.c_str(), static_cast<long long>(bytes_per_array), static_cast<long long>(threads),
        gbps);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "kf-stream: %s\n", e.what());
    return 2;
  }
}
