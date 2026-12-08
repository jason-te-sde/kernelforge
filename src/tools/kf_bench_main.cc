// kf-bench --kernel LIB --problem JSON --seed N --mode validate|validate-time
//          --reference-cache DIR --out FILE
//          [--tolerances FILE] [--min-repeats N] [--min-seconds S] [--max-repeats N]
//          [--truncate-above-ns N] [--workers N] [--counters] [--dump-outputs DIR]
//
// Loads a generated kernel library, checks it against the fp64 reference on the target shape and
// on the three validation shapes, and in validate-time mode times it. The result is a JSON object
// in FILE (see bench_json.h); a kernel that fails validation is a result ("incorrect"), not an
// error. Exit status: 0 the run completed, 1 the harness failed (the library did not load, a
// tolerance is missing, ...), 2 bad usage (including, in validate-time mode, a kernel that runs
// more tasks than --workers), 3 the kernel returned a non-zero status. The result records the pool
// size as "workers" and the kernel's task count as "threads". With --dump-outputs the output of
// the validated kernel on the target shape is written to DIR as .npy files (see
// ValidatedKernel::write_outputs).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <variant>

#include "runtime/error.h"
#include "runtime/loader.h"
#include "runtime/problem_json.h"
#include "runtime/thread_pool.h"
#include "runtime/validation_run.h"
#include "tools/bench_json.h"
#include "tools/tool_args.h"

#if defined(KF_HAVE_COUNTERS)
#include "tools/counters_kperf.h"
#endif

namespace {

using kf::tools::UsageError;

// An integer option that must be at least 1.
int64_t positive(const kf::tools::Args& args, const std::string& name, int64_t fallback) {
  const int64_t value = args.integer_or(name, fallback);
  if (value < 1)
    throw UsageError("--" + name + " must be at least 1, got " + std::to_string(value));
  return value;
}

// The tolerance key an operator other than GEMM is judged by in the tolerances file:
// "attention_tau" for attention and "moe_tau" (plus "moe_w_tau", for the routing weights) for MoE.
// GEMM's bound is derived from K and needs no file.
std::string tolerance_key(const std::string& op) {
  return op == "attention" || op == "moe" ? op + "_tau" : op + "_max_ratio";
}

kf::Tolerances tolerances_for(const std::string& problem, const kf::tools::Args& args) {
  const auto fields = kf::parse_flat_object(problem);
  const auto op = fields.find("op");
  if (op == fields.end() || op->second == "gemm") return {};
  const std::string key = tolerance_key(op->second);
  if (!args.has("tolerances")) {
    throw kf::Error("--tolerances FILE is required for op " + op->second + ": it holds the key \"" +
                    key + "\"");
  }
  kf::Tolerances tolerances = kf::Tolerances::load(args.text("tolerances"));
  tolerances.get(key);
  if (op->second == "moe") tolerances.get("moe_w_tau");
  return tolerances;
}

// Useful FLOPs of one run, for the GFLOP/s figure: 2MNK for GEMM, 4 h L^2 d for attention (half
// of it under a causal mask, since a fully masked block is never computed), and for MoE the two
// products of each (token, slot), 4 d d_ff, plus the gating product 2 d E per token.
double problem_flops(const kf::ProblemSpec& spec) {
  if (spec.op == KF_OP_MOE) {
    const kf::MoeDesc& m = spec.moe;
    const double tokens = static_cast<double>(m.tokens);
    const double d = static_cast<double>(m.d_model);
    return tokens * static_cast<double>(m.top_k) * 4.0 * d * static_cast<double>(m.d_ff) +
           tokens * 2.0 * d * static_cast<double>(m.experts);
  }
  if (spec.op == KF_OP_ATTENTION) {
    const kf::AttentionDesc& a = spec.attention;
    const double full = 4.0 * static_cast<double>(a.heads) * static_cast<double>(a.seq_len) *
                        static_cast<double>(a.seq_len) * static_cast<double>(a.head_dim);
    return a.causal ? full / 2.0 : full;
  }
  return 2.0 * static_cast<double>(spec.gemm.m) * static_cast<double>(spec.gemm.n) *
         static_cast<double>(spec.gemm.k);
}

std::optional<std::map<std::string, uint64_t>> count_one_run(
    [[maybe_unused]] const kf::ValidatedKernel& validated, [[maybe_unused]] kf::ThreadPool& pool) {
#if defined(KF_HAVE_COUNTERS)
  std::string reason;
  auto counters = kf::Counters::open({"FIXED_CYCLES", "FIXED_INSTRUCTIONS"}, &reason);
  if (!counters) {
    std::fprintf(stderr, "kf-bench: counters unavailable: %s\n", reason.c_str());
    return std::nullopt;
  }
  counters->start();
  kf::run_validated(validated, pool);
  return counters->stop();
#else
  std::fprintf(stderr, "kf-bench: counters are available on macOS only\n");
  return std::nullopt;
#endif
}

int run(int argc, char** argv) {
  const kf::tools::Args args(argc, argv, {"counters"});
  args.require_known({"kernel", "problem", "seed", "mode", "reference-cache", "out", "tolerances",
                      "min-repeats", "min-seconds", "max-repeats", "truncate-above-ns", "workers",
                      "counters", "dump-outputs"});
  const std::string mode = args.text("mode");
  if (mode != "validate" && mode != "validate-time") {
    throw UsageError("--mode must be validate or validate-time, got: " + mode);
  }
  if (mode == "validate-time" && args.has("dump-outputs")) {
    throw UsageError(
        "--dump-outputs is for validation runs: it writes files, which the timing path must not "
        "do");
  }
  const std::string problem = args.text("problem");
  const uint64_t seed = static_cast<uint64_t>(args.integer("seed"));
  const std::filesystem::path out = args.text("out");
  const std::filesystem::path cache = args.text("reference-cache");

  const kf::Tolerances tolerances = tolerances_for(problem, args);
  const kf::ProblemSpec spec = kf::parse_problem(problem);
  kf::TimingOptions timing;
  timing.min_repeats = static_cast<int>(positive(args, "min-repeats", timing.min_repeats));
  timing.min_seconds = args.number_or("min-seconds", timing.min_seconds);
  if (!(timing.min_seconds >= 0.0)) throw UsageError("--min-seconds must not be negative");
  timing.max_repeats = static_cast<int>(positive(args, "max-repeats", timing.max_repeats));
  if (args.has("truncate-above-ns")) timing.truncate_above_ns = args.integer("truncate-above-ns");
  const int workers = static_cast<int>(
      positive(args, "workers",
               std::max<int64_t>(1, static_cast<int64_t>(std::thread::hardware_concurrency()))));

  kf::ThreadPool pool(workers);
  kf::LoadedKernel kernel = kf::LoadedKernel::open(args.text("kernel"));
  const std::string schedule_hash = kernel.info().schedule_hash;
  const std::string generator_version = kernel.info().generator_version;

  kf::tools::BenchOutput result;
  result.workers = workers;
  result.schedule_hash = schedule_hash;
  result.generator_version = generator_version;
  auto outcome = kf::validate_kernel(std::move(kernel), pool, spec, seed, cache, tolerances);
  if (auto* rejected = std::get_if<kf::Rejected>(&outcome)) {
    result.ok = false;
    result.verdict = rejected->verdict;
    result.shape = kf::problem_id(kf::parse_problem(rejected->problem_json));
  } else {
    const auto& validated = std::get<kf::ValidatedKernel>(outcome);
    result.ok = true;
    result.verdict = validated.verdict();
    result.shape = kf::problem_id(spec);
    result.workspace_bytes = validated.workspace_bytes();
    result.threads = validated.kernel().observed_tasks();
    if (args.has("dump-outputs")) validated.write_outputs(args.text("dump-outputs"));
    if (mode == "validate-time") {
      if (result.threads > workers) {
        throw UsageError("the kernel runs " + std::to_string(result.threads) +
                         " tasks but --workers is " + std::to_string(workers) +
                         ": timing it would not measure its schedule");
      }
      const kf::TimingStats stats = kf::time_kernel(validated, pool, timing);
      result.timing = stats;
      result.gflops = problem_flops(spec) / static_cast<double>(stats.median_ns);  // = GFLOP/s
      if (args.has("counters")) result.counters = count_one_run(validated, pool);
    }
  }

  std::ofstream file(out);
  file << kf::tools::to_json(result);
  file.close();
  if (!file) throw kf::Error("cannot write " + out.string());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const kf::KernelFailed& error) {
    std::fprintf(stderr, "kf-bench: %s\n", error.what());
    return 3;
  } catch (const UsageError& error) {
    std::fprintf(stderr, "kf-bench: %s\n", error.what());
    return 2;
  } catch (const kf::Error& error) {
    std::fprintf(stderr, "kf-bench: %s\n", error.what());
    return 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "kf-bench: %s\n", error.what());
    return 1;
  }
}
