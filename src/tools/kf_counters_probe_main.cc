// kf-counters-probe
//
// Checks whether hardware counters work on this machine. It needs root (the kperf interface is
// privileged) and is run by hand: `sudo build/release/src/tools/kf-counters-probe`. It prints one
// JSON object: {"available":true,"events":{...},"counts":{...}} or
// {"available":false,"reason":...}. Failure is an answer, not a crash, so the exit status is 0
// either way.
#include <arm_neon.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <string>
#include <vector>

#include "tools/counters_kperf.h"

namespace {

const char* kCycles = "FIXED_CYCLES";
const char* kInstructions = "FIXED_INSTRUCTIONS";
// The name of the L1D load-miss event differs between chip generations.
const char* const kL1dMissCandidates[] = {"L1D_CACHE_MISS_LD", "L1D_CACHE_MISS_LD_NONSPEC"};

std::string escape(const std::string& text) {
  std::string out;
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      out += '\\';
    }
    out += (c == '\n') ? ' ' : c;
  }
  return out;
}

void print_unavailable(const std::string& reason) {
  std::printf("{\"available\":false,\"reason\":\"%s\"}\n", escape(reason).c_str());
}

// 1e8 vector FMAs on 8 independent chains.
float fma_loop() {
  float32x4_t acc[8];
  for (int i = 0; i < 8; ++i) {
    acc[i] = vdupq_n_f32(1.0F + 0.01F * static_cast<float>(i));
  }
  volatile float a_in = 1.0F;  // volatile: the compiler must not fold the loop away
  volatile float b_in = 1e-9F;
  const float32x4_t a = vdupq_n_f32(a_in);
  const float32x4_t b = vdupq_n_f32(b_in);
  for (int64_t it = 0; it < 12'500'000; ++it) {
    for (int i = 0; i < 8; ++i) {
      acc[i] = vfmaq_f32(acc[i], a, b);
    }
  }
  float32x4_t total = acc[0];
  for (int i = 1; i < 8; ++i) {
    total = vaddq_f32(total, acc[i]);
  }
  return vaddvq_f32(total);
}

// One load per 128-byte line over a 64 MiB array, which no cache level holds.
float strided_read(const std::vector<float>& data) {
  constexpr size_t kStrideFloats = 32;
  float sum = 0.0F;
  for (int pass = 0; pass < 8; ++pass) {
    for (size_t i = 0; i < data.size(); i += kStrideFloats) {
      sum += data[i];
    }
  }
  return sum;
}

void print_counts(const std::map<std::string, uint64_t>& counts) {
  std::printf("{");
  bool first = true;
  for (const auto& entry : counts) {
    std::printf("%s\"%s\":%llu", first ? "" : ",", escape(entry.first).c_str(),
                static_cast<unsigned long long>(entry.second));
    first = false;
  }
  std::printf("}");
}

}  // namespace

int main() {
  try {
    std::string reasons;
    std::optional<kf::Counters> counters;
    std::string l1d_event;
    for (const char* candidate : kL1dMissCandidates) {
      std::string reason;
      counters = kf::Counters::open({kCycles, kInstructions, candidate}, &reason);
      if (counters) {
        l1d_event = candidate;
        break;
      }
      reasons += (reasons.empty() ? "" : "; ") + reason;
    }
    if (!counters) {
      print_unavailable(reasons);
      return 0;
    }
    const std::vector<float> data(16777216, 1.0F);  // 64 MiB

    counters->start();
    volatile float fma_sink = fma_loop();
    const std::map<std::string, uint64_t> fma_counts = counters->stop();

    counters->start();
    volatile float read_sink = strided_read(data);
    const std::map<std::string, uint64_t> read_counts = counters->stop();
    (void)fma_sink;
    (void)read_sink;

    std::printf(
        "{\"available\":true,\"events\":{\"cycles\":\"%s\",\"instructions\":\"%s\","
        "\"l1d_load_miss\":\"%s\"},\"counts\":{\"fma_loop\":",
        kCycles, kInstructions, l1d_event.c_str());
    print_counts(fma_counts);
    std::printf(",\"strided_read\":");
    print_counts(read_counts);
    std::printf("}}\n");
    return 0;
  } catch (const std::exception& e) {
    // No allocation here: the handler must not throw.
    std::printf("{\"available\":false,\"reason\":\"exception: %s\"}\n", e.what());
    return 0;
  } catch (...) {
    std::printf("{\"available\":false,\"reason\":\"unknown exception\"}\n");
    return 0;
  }
}
