#ifndef KF_RUNTIME_VALIDATION_RUN_H
#define KF_RUNTIME_VALIDATION_RUN_H

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "kf/abi.h"
#include "runtime/error.h"
#include "runtime/loader.h"
#include "runtime/problem_json.h"
#include "runtime/thread_pool.h"
#include "runtime/timer.h"
#include "runtime/validate.h"

namespace kf {

// The seeded inputs of a GEMM (rule R4): A ~ N(0,1) on stream 1, B ~ N(0,1/sqrt(K)) on stream 2,
// bias ~ N(0,1) on stream 3. kf-bench and kf-ref-dump both call this, so they see the same data.
struct GemmInputs {
  std::vector<float> a, b, bias;
};
GemmInputs make_gemm_inputs(const GemmDesc& desc, uint64_t seed);

// Per-operator tolerances, read from a flat JSON object of numbers. GEMM does not use them (its
// bound is derived in validate.h); attention and MoE look their keys up here.
class Tolerances {
 public:
  Tolerances() = default;
  // Throws kf::Error naming the file when it is missing or not a flat JSON object of numbers.
  static Tolerances load(const std::filesystem::path& file);
  // Throws kf::Error naming the file and the key when the key is absent.
  double get(const std::string& key) const;

 private:
  std::filesystem::path file_;
  std::map<std::string, double> values_;
};

// The kernel returned a non-zero status.
class KernelFailed : public Error {
 public:
  KernelFailed(const std::string& message, int status) : Error(message), status_(status) {}
  int status() const { return status_; }

 private:
  int status_;
};

struct AlignedFree {
  void operator()(void* p) const { std::free(p); }
};

// Buffers for one run of a problem: inputs, an output and the kernel's workspace (128-byte
// aligned). The output and workspace start as quiet NaN, so a kernel that leaves an element
// unwritten, or reads workspace it never wrote, is caught.
struct GemmRun {
  GemmInputs inputs;
  std::vector<float> c;
  std::unique_ptr<float, AlignedFree> workspace;
  int64_t workspace_bytes = 0;

  void reset_outputs();
  kf_args args(const GemmDesc& desc);
};

struct Rejected {
  Verdict verdict;
  std::string problem_json;  // the shape that failed
};

struct TimingOptions {
  int warmup = 3;
  int min_repeats = 10;
  double min_seconds = 0.5;
  int max_repeats = 200;
  // After 3 samples, a median above this stops the block early and marks it truncated.
  std::optional<int64_t> truncate_above_ns;
};

class ValidatedKernel;

// Runs the kernel once on the buffers of its target shape. Throws KernelFailed on a non-zero
// status.
void run_validated(const ValidatedKernel& validated, ThreadPool& pool);

// A kernel that passed the target shape and every validation shape. Only validate_kernel creates
// one, so time_kernel cannot be handed a kernel that was never checked.
class ValidatedKernel {
 public:
  const LoadedKernel& kernel() const { return kernel_; }
  const ProblemSpec& problem() const { return spec_; }
  const Verdict& verdict() const { return verdict_; }  // of the target shape
  int64_t workspace_bytes() const { return run_.workspace_bytes; }

 private:
  friend std::variant<ValidatedKernel, Rejected> validate_kernel(
      LoadedKernel kernel, ThreadPool& pool, const ProblemSpec& spec, uint64_t seed,
      const std::filesystem::path& reference_cache, const Tolerances& tolerances);
  friend void run_validated(const ValidatedKernel& validated, ThreadPool& pool);

  ValidatedKernel(LoadedKernel kernel, const ProblemSpec& spec, GemmRun run, Verdict verdict)
      : kernel_(std::move(kernel)),
        spec_(spec),
        run_(std::move(run)),
        verdict_(std::move(verdict)) {}

  LoadedKernel kernel_;
  ProblemSpec spec_;
  mutable GemmRun run_;  // running the kernel overwrites its output buffer
  Verdict verdict_;
};

// Checks `kernel` on the target shape, then on the three validation shapes, each run starting from
// NaN outputs. The target's fp64 reference is cached in `reference_cache` in a file named by the
// problem id and the seed. Returns the first failing shape as Rejected. Throws KernelFailed when
// the kernel returns a non-zero status. `pool` runs the kernel.
std::variant<ValidatedKernel, Rejected> validate_kernel(
    LoadedKernel kernel, ThreadPool& pool, const ProblemSpec& spec, uint64_t seed,
    const std::filesystem::path& reference_cache, const Tolerances& tolerances);

// Times validated kernels: `warmup` untimed runs, then timed runs until both min_repeats and
// min_seconds are reached or max_repeats is.
TimingStats time_kernel(const ValidatedKernel& validated, ThreadPool& pool,
                        const TimingOptions& options);

}  // namespace kf

#endif  // KF_RUNTIME_VALIDATION_RUN_H
