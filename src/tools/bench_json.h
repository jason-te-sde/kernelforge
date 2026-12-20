#ifndef KF_TOOLS_BENCH_JSON_H
#define KF_TOOLS_BENCH_JSON_H

#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include "runtime/timer.h"
#include "runtime/validate.h"

namespace kf::tools {

// What kf-bench reports about one kernel.
struct BenchOutput {
  bool ok = false;  // false: the kernel failed validation
  Verdict verdict{};
  std::string shape;  // the problem id the verdict is about (the failing shape, when !ok)
  std::optional<TimingStats> timing;
  std::optional<double> gflops;
  int64_t workspace_bytes = 0;
  std::optional<std::map<std::string, uint64_t>> counters;
  std::string schedule_hash;
  std::string generator_version;
  int64_t threads = 0;  // the task count the kernel asked the pool for
  int64_t workers = 0;  // the size of the pool it ran on
};

// The result as one JSON object:
//   {"status": "ok"|"incorrect", "verdict": {ok, max_abs_err, max_ratio, worst_index, reason,
//    shape}, "timing": {...}|null, "gflops": x|null, "workspace_bytes": n, "counters": {...}|null,
//    "kernel_info": {schedule_hash, generator_version}, "threads": n, "workers": n}
std::string to_json(const BenchOutput& output);

}  // namespace kf::tools

#endif  // KF_TOOLS_BENCH_JSON_H
