// kf-microkernel [--exp] [--seconds S] [--repeats R]
//
// Without --exp it times every valid (mr, nr) register tile with every k-unroll in {1, 2, 4, 8} and
// every packed/unpacked combination of A and B on one thread, with kc = 256 and all data resident
// in L1. Prints one JSON object holding the median GFLOP/s of each cell. The cost model divides
// these by the single-thread FMA peak to get a micro-kernel efficiency.
//
// With --exp it measures only the exponential and skips the GEMM table: the time per element of
// exp_libm and exp_neon_poly over an array that stays in L1, on one thread, in ns. The attention
// cost model adds exp_count times this to its compute time. `kf exp-throughput` merges the output
// into results/hardware/microkernel.json under its own key.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "kf/kernels/gemm_micro.h"
#include "kf/kernels/softmax.h"
#include "runtime/error.h"
#include "runtime/qos.h"
#include "runtime/timer.h"
#include "tools/tool_args.h"

namespace {

constexpr int64_t kKc = 256;
constexpr int64_t kLda = kKc;  // row-major A when it is not packed
constexpr int64_t kLdb = 64;   // row-major B when it is not packed: one 256 B row per k step
constexpr int64_t kLdc = 16;
constexpr int64_t kCallsPerClockCheck = 64;

struct Free {
  void operator()(float* p) const { std::free(p); }
};
using Buffer = std::unique_ptr<float, Free>;

Buffer allocate(size_t floats) {
  void* raw = std::aligned_alloc(128, ((floats * sizeof(float) + 127) / 128) * 128);
  if (raw == nullptr) {
    throw kf::Error("cannot allocate " + std::to_string(floats * sizeof(float)) + " bytes");
  }
  Buffer buffer(static_cast<float*>(raw));
  for (size_t i = 0; i < floats; ++i) {
    buffer.get()[i] = 0.001F * static_cast<float>(i % 7 + 1);
  }
  return buffer;
}

struct Buffers {
  // Large enough for either layout of either operand.
  Buffer a = allocate(static_cast<size_t>(16 * kKc));
  Buffer b = allocate(static_cast<size_t>(kKc * kLdb));
  Buffer c = allocate(static_cast<size_t>(16 * kLdc));
};

struct Config {
  double seconds;
  int repeats;
};

template <int MR, int NR, int KU, bool PA, bool PB>
double measure(const Buffers& buf, const Config& config) {
  std::vector<double> rates;
  const double flops_per_call = 2.0 * MR * NR * static_cast<double>(kKc);
  for (int r = 0; r < config.repeats; ++r) {
    const int64_t budget_ns = static_cast<int64_t>(config.seconds * 1e9);
    const int64_t start = kf::now_ns();
    int64_t end = start;
    double calls = 0.0;
    while (end - start < budget_ns) {
      for (int64_t i = 0; i < kCallsPerClockCheck; ++i) {
        kf::k::micro_kernel<MR, NR, KU, PA, PB, 0>(kKc, buf.a.get(), kLda, buf.b.get(), kLdb,
                                                   buf.c.get(), kLdc, false, 1);
        __asm__ volatile("" : : "r"(buf.c.get()) : "memory");
      }
      calls += static_cast<double>(kCallsPerClockCheck);
      end = kf::now_ns();
    }
    rates.push_back(calls * flops_per_call / static_cast<double>(end - start));  // FLOP per ns
  }
  std::sort(rates.begin(), rates.end());
  return rates[rates.size() / 2];
}

constexpr int64_t kExpFloats = 1024;  // 4 KiB in and 4 KiB out: both stay in L1
constexpr int64_t kExpCallsPerClockCheck = 16;

// Median over the repeats of the time one exp takes, in ns, when an array is mapped through
// exp_neon_poly (Poly) or exp_libm.
// The inputs span [-12, 0], the range of a softmax numerator.
template <bool Poly>
double measure_exp(const Config& config) {
  Buffer in = allocate(static_cast<size_t>(kExpFloats));
  Buffer out = allocate(static_cast<size_t>(kExpFloats));
  for (int64_t i = 0; i < kExpFloats; ++i) {
    in.get()[i] = -12.0F * static_cast<float>(i) / static_cast<float>(kExpFloats - 1);
  }
  std::vector<double> times;
  for (int r = 0; r < config.repeats; ++r) {
    const int64_t budget_ns = static_cast<int64_t>(config.seconds * 1e9);
    const int64_t start = kf::now_ns();
    int64_t end = start;
    double elements = 0.0;
    while (end - start < budget_ns) {
      for (int64_t call = 0; call < kExpCallsPerClockCheck; ++call) {
        for (int64_t i = 0; i < kExpFloats; i += 4) {
          vst1q_f32(out.get() + i, kf::k::exp_vec<Poly>(vld1q_f32(in.get() + i)));
        }
        __asm__ volatile("" : : "r"(out.get()) : "memory");
      }
      elements += static_cast<double>(kExpCallsPerClockCheck * kExpFloats);
      end = kf::now_ns();
    }
    times.push_back(static_cast<double>(end - start) / elements);
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

class Table {
 public:
  void add(int mr, int nr, int ku, bool pa, bool pb, double gflops) {
    char row[192];
    std::snprintf(row, sizeof(row),
                  "%s{\"mr\":%d,\"nr\":%d,\"k_unroll\":%d,\"pack_a\":%s,\"pack_b\":%s,"
                  "\"gflops\":%.6g}",
                  cells_ == 0 ? "" : ",", mr, nr, ku, pa ? "true" : "false", pb ? "true" : "false",
                  gflops);
    text_ += row;
    ++cells_;
  }
  size_t cells() const { return cells_; }
  const std::string& text() const { return text_; }

 private:
  std::string text_;
  size_t cells_ = 0;
};

template <int MR, int NR, int KU>
void run_packs(const Buffers& buf, const Config& config, Table& table) {
  table.add(MR, NR, KU, true, true, measure<MR, NR, KU, true, true>(buf, config));
  table.add(MR, NR, KU, false, true, measure<MR, NR, KU, false, true>(buf, config));
  table.add(MR, NR, KU, true, false, measure<MR, NR, KU, true, false>(buf, config));
  table.add(MR, NR, KU, false, false, measure<MR, NR, KU, false, false>(buf, config));
}

template <int MR, int NR>
void run_shape(const Buffers& buf, const Config& config, Table& table) {
  run_packs<MR, NR, 1>(buf, config, table);
  run_packs<MR, NR, 2>(buf, config, table);
  run_packs<MR, NR, 4>(buf, config, table);
  run_packs<MR, NR, 8>(buf, config, table);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const kf::tools::Args args(argc, argv, {"exp"});
    args.require_known({"exp", "seconds", "repeats"});
    const double seconds = args.number_or("seconds", 0.1);
    const int64_t repeats = args.integer_or("repeats", 3);
    if (!(seconds > 0.0)) {
      throw kf::tools::UsageError("--seconds must be positive");
    }
    if (repeats < 1 || repeats > 99) {
      throw kf::tools::UsageError("--repeats must be in [1, 99]");
    }
    kf::set_current_thread_interactive();
    const Config config{seconds, static_cast<int>(repeats)};
    if (args.has("exp")) {
      const double libm = measure_exp<false>(config);
      const double poly = measure_exp<true>(config);
      std::printf(
          "{\"tool\":\"kf-microkernel\",\"mode\":\"exp\",\"threads\":1,"
          "\"array_floats\":%lld,\"seconds\":%.6g,\"repeats\":%d,"
          "\"ns_per_element\":{\"exp_libm\":%.6g,\"exp_neon_poly\":%.6g}}\n",
          static_cast<long long>(kExpFloats), seconds, config.repeats, libm, poly);
      return 0;
    }
    const Buffers buf;
    Table table;
    // The same ten shapes as kf::k::kValidMicroShapes, spelled out because they are template
    // arguments.
    run_shape<4, 4>(buf, config, table);
    run_shape<4, 8>(buf, config, table);
    run_shape<4, 12>(buf, config, table);
    run_shape<4, 16>(buf, config, table);
    run_shape<8, 4>(buf, config, table);
    run_shape<8, 8>(buf, config, table);
    run_shape<8, 12>(buf, config, table);
    run_shape<12, 4>(buf, config, table);
    run_shape<12, 8>(buf, config, table);
    run_shape<16, 4>(buf, config, table);
    if (table.cells() != kf::k::kValidMicroShapes.size() * 16) {
      throw kf::Error("the shape list is out of step with kf::k::kValidMicroShapes");
    }
    std::printf(
        "{\"tool\":\"kf-microkernel\",\"threads\":1,\"kc\":%lld,\"seconds\":%.6g,"
        "\"repeats\":%d,\"results\":[%s]}\n",
        static_cast<long long>(kKc), seconds, config.repeats, table.text().c_str());
    return 0;
  } catch (const kf::tools::UsageError& e) {
    std::fprintf(stderr, "kf-microkernel: %s\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "kf-microkernel: %s\n", e.what());
    return 1;
  }
}
