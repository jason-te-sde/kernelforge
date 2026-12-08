#include "runtime/validation_run.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>

#include "runtime/inputs.h"
#include "runtime/npy.h"
#include "runtime/reference.h"

namespace kf {
namespace {

constexpr int64_t kAlign = 128;
// A GEMM reference file holds the reference and the |A||B| bound; an attention one holds the
// reference alone. The magic tells them apart.
constexpr char kReferenceMagic[8] = {'K', 'F', 'R', 'E', 'F', '0', '0', '1'};
constexpr char kAttentionReferenceMagic[8] = {'K', 'F', 'R', 'E', 'F', 'A', 'T', '1'};
// A MoE one holds the output, the routing and the weights.
constexpr char kMoeReferenceMagic[8] = {'K', 'F', 'R', 'E', 'F', 'M', 'O', '1'};

std::unique_ptr<float, AlignedFree> aligned_floats(int64_t bytes) {
  if (bytes <= 0) return nullptr;
  const size_t rounded = static_cast<size_t>((bytes + kAlign - 1) / kAlign * kAlign);
  void* p = std::aligned_alloc(static_cast<size_t>(kAlign), rounded);
  if (p == nullptr)
    throw Error("cannot allocate " + std::to_string(rounded) + " bytes of workspace");
  return std::unique_ptr<float, AlignedFree>(static_cast<float*>(p));
}

struct Reference {
  std::vector<double> ref, absprod;
};

// The reference is cached as: magic, element count, ref doubles, absprod doubles.
bool load_reference(const std::filesystem::path& file, size_t count, Reference& out,
                    bool with_absprod = true) {
  std::ifstream in(file, std::ios::binary);
  if (!in) return false;
  char magic[8];
  uint64_t stored = 0;
  in.read(magic, sizeof magic);
  in.read(reinterpret_cast<char*>(&stored), sizeof stored);
  const char* want_magic = with_absprod ? kReferenceMagic : kAttentionReferenceMagic;
  if (!in || std::memcmp(magic, want_magic, sizeof magic) != 0 || stored != count) {
    return false;
  }
  out.ref.resize(count);
  const auto bytes = static_cast<std::streamsize>(count * sizeof(double));
  in.read(reinterpret_cast<char*>(out.ref.data()), bytes);
  if (with_absprod) {
    out.absprod.resize(count);
    in.read(reinterpret_cast<char*>(out.absprod.data()), bytes);
  }
  return static_cast<bool>(in);
}

void store_reference(const std::filesystem::path& file, const Reference& reference,
                     bool with_absprod = true) {
  std::filesystem::create_directories(file.parent_path());
  const std::filesystem::path temporary = file.string() + ".tmp." + std::to_string(now_ns());
  {
    std::ofstream out(temporary, std::ios::binary);
    const uint64_t count = reference.ref.size();
    const auto bytes = static_cast<std::streamsize>(count * sizeof(double));
    out.write(with_absprod ? kReferenceMagic : kAttentionReferenceMagic, sizeof kReferenceMagic);
    out.write(reinterpret_cast<const char*>(&count), sizeof count);
    out.write(reinterpret_cast<const char*>(reference.ref.data()), bytes);
    if (with_absprod) out.write(reinterpret_cast<const char*>(reference.absprod.data()), bytes);
    if (!out) throw Error("cannot write reference cache file " + temporary.string());
  }
  std::filesystem::rename(temporary, file);
}

Reference reference_for(const ProblemSpec& spec, const GemmInputs& in, uint64_t seed,
                        const std::filesystem::path& cache_dir, bool use_cache) {
  const size_t count = static_cast<size_t>(spec.gemm.m) * static_cast<size_t>(spec.gemm.n);
  const std::filesystem::path file =
      cache_dir / (problem_id(spec) + "-seed" + std::to_string(seed) + ".ref");
  Reference reference;
  if (use_cache && load_reference(file, count, reference)) return reference;
  reference.ref.resize(count);
  reference.absprod.resize(count);
  gemm_reference(spec.gemm, in.a.data(), in.b.data(), in.bias.data(), reference.ref);
  gemm_abs_product(spec.gemm, in.a.data(), in.b.data(), reference.absprod);
  if (use_cache) store_reference(file, reference);
  return reference;
}

// Sizes the workspace the kernel asks for, runs it from NaN outputs and throws KernelFailed on a
// non-zero status. `Run` is GemmRun or AttentionRun; its args() builds the kernel's arguments
// before and after the workspace exists.
template <class Run, class Desc>
void run_kernel(const LoadedKernel& kernel, ThreadPool& pool, const ProblemSpec& spec,
                const Desc& desc, Run& run) {
  run.workspace.reset();
  run.workspace_bytes = 0;
  kf_args probe = run.args(desc);
  run.workspace_bytes = kernel.workspace_bytes(probe);
  run.workspace = aligned_floats(run.workspace_bytes);
  run.reset_outputs();
  kf_args args = run.args(desc);
  const int status = kernel.run(args, pool);
  if (status != 0) {
    throw KernelFailed(
        "kernel returned status " + std::to_string(status) + " on " + problem_id(spec), status);
  }
}

Verdict run_and_check_gemm(const LoadedKernel& kernel, ThreadPool& pool, const ProblemSpec& spec,
                           uint64_t seed, const std::filesystem::path& cache_dir, bool use_cache,
                           GemmRun& run) {
  run.inputs = make_gemm_inputs(spec.gemm, seed);
  run.c.assign(static_cast<size_t>(spec.gemm.m) * static_cast<size_t>(spec.gemm.n), 0.0F);
  run_kernel(kernel, pool, spec, spec.gemm, run);
  const Reference reference = reference_for(spec, run.inputs, seed, cache_dir, use_cache);
  return check_gemm(spec.gemm, run.c, reference.ref, reference.absprod);
}

Verdict run_and_check_attention(const LoadedKernel& kernel, ThreadPool& pool,
                                const ProblemSpec& spec, uint64_t seed,
                                const std::filesystem::path& cache_dir, bool use_cache, double tau,
                                AttentionRun& run) {
  const AttentionDesc& desc = spec.attention;
  const size_t count = static_cast<size_t>(desc.heads) * static_cast<size_t>(desc.seq_len) *
                       static_cast<size_t>(desc.head_dim);
  run.inputs = make_attention_inputs(desc, seed);
  run.o.assign(count, 0.0F);
  run_kernel(kernel, pool, spec, desc, run);
  const std::filesystem::path file =
      cache_dir / (problem_id(spec) + "-seed" + std::to_string(seed) + ".ref");
  Reference reference;
  if (!(use_cache && load_reference(file, count, reference, false))) {
    reference.ref.resize(count);
    attention_reference(desc, run.inputs.q.data(), run.inputs.k.data(), run.inputs.v.data(),
                        reference.ref);
    if (use_cache) store_reference(file, reference, false);
  }
  return check_attention(desc, run.o, reference.ref, tau);
}

bool load_moe_reference(const std::filesystem::path& file, const MoeDesc& desc, MoeReference& out) {
  std::ifstream in(file, std::ios::binary);
  if (!in) return false;
  const uint64_t y_count = static_cast<uint64_t>(desc.tokens) * static_cast<uint64_t>(desc.d_model);
  const uint64_t k_count = static_cast<uint64_t>(desc.tokens) * static_cast<uint64_t>(desc.top_k);
  char magic[8];
  uint64_t stored_y = 0;
  uint64_t stored_k = 0;
  in.read(magic, sizeof magic);
  in.read(reinterpret_cast<char*>(&stored_y), sizeof stored_y);
  in.read(reinterpret_cast<char*>(&stored_k), sizeof stored_k);
  if (!in || std::memcmp(magic, kMoeReferenceMagic, sizeof magic) != 0 || stored_y != y_count ||
      stored_k != k_count) {
    return false;
  }
  out.y.resize(y_count);
  out.topk_idx.resize(k_count);
  out.topk_w.resize(k_count);
  in.read(reinterpret_cast<char*>(out.y.data()),
          static_cast<std::streamsize>(y_count * sizeof(double)));
  in.read(reinterpret_cast<char*>(out.topk_idx.data()),
          static_cast<std::streamsize>(k_count * sizeof(int32_t)));
  in.read(reinterpret_cast<char*>(out.topk_w.data()),
          static_cast<std::streamsize>(k_count * sizeof(double)));
  return static_cast<bool>(in);
}

void store_moe_reference(const std::filesystem::path& file, const MoeReference& reference) {
  std::filesystem::create_directories(file.parent_path());
  const std::filesystem::path temporary = file.string() + ".tmp." + std::to_string(now_ns());
  {
    std::ofstream out(temporary, std::ios::binary);
    const uint64_t y_count = reference.y.size();
    const uint64_t k_count = reference.topk_idx.size();
    out.write(kMoeReferenceMagic, sizeof kMoeReferenceMagic);
    out.write(reinterpret_cast<const char*>(&y_count), sizeof y_count);
    out.write(reinterpret_cast<const char*>(&k_count), sizeof k_count);
    out.write(reinterpret_cast<const char*>(reference.y.data()),
              static_cast<std::streamsize>(y_count * sizeof(double)));
    out.write(reinterpret_cast<const char*>(reference.topk_idx.data()),
              static_cast<std::streamsize>(k_count * sizeof(int32_t)));
    out.write(reinterpret_cast<const char*>(reference.topk_w.data()),
              static_cast<std::streamsize>(k_count * sizeof(double)));
    if (!out) throw Error("cannot write reference cache file " + temporary.string());
  }
  std::filesystem::rename(temporary, file);
}

Verdict run_and_check_moe(const LoadedKernel& kernel, ThreadPool& pool, const ProblemSpec& spec,
                          uint64_t seed, const std::filesystem::path& cache_dir, bool use_cache,
                          double tau, double w_tau, MoeRun& run) {
  const MoeDesc& desc = spec.moe;
  run.inputs = make_moe_inputs(desc, seed);
  run.y.assign(static_cast<size_t>(desc.tokens) * static_cast<size_t>(desc.d_model), 0.0F);
  run.topk_idx.assign(static_cast<size_t>(desc.tokens) * static_cast<size_t>(desc.top_k), 0);
  run.topk_w.assign(run.topk_idx.size(), 0.0F);
  run_kernel(kernel, pool, spec, desc, run);
  const std::filesystem::path file =
      cache_dir / (problem_id(spec) + "-inputs" + std::to_string(kMoeInputsVersion) + "-seed" +
                   std::to_string(seed) + ".ref");
  MoeReference reference;
  if (!(use_cache && load_moe_reference(file, desc, reference))) {
    const MoeInputs& in = run.inputs;
    reference = moe_reference(desc, in.x.data(), in.w_gate.data(), in.gate_bias.data(),
                              in.w1.data(), in.w2.data());
    if (use_cache) store_moe_reference(file, reference);
  }
  return check_moe(desc, run.y, run.topk_idx, run.topk_w, reference, tau, w_tau);
}

}  // namespace

GemmInputs make_gemm_inputs(const GemmDesc& desc, uint64_t seed) {
  if (desc.m <= 0 || desc.n <= 0 || desc.k <= 0) {
    throw Error("gemm shape must be positive, got m=" + std::to_string(desc.m) +
                " n=" + std::to_string(desc.n) + " k=" + std::to_string(desc.k));
  }
  GemmInputs in;
  in.a.resize(static_cast<size_t>(desc.m) * static_cast<size_t>(desc.k));
  in.b.resize(static_cast<size_t>(desc.k) * static_cast<size_t>(desc.n));
  in.bias.resize(static_cast<size_t>(desc.n));
  fill_normal(in.a, seed, 1, 1.0);
  fill_normal(in.b, seed, 2, 1.0 / std::sqrt(static_cast<double>(desc.k)));
  fill_normal(in.bias, seed, 3, 1.0);
  return in;
}

AttentionInputs make_attention_inputs(const AttentionDesc& desc, uint64_t seed) {
  if (desc.heads <= 0 || desc.seq_len <= 0 || desc.head_dim <= 0) {
    throw Error("attention shape must be positive, got heads=" + std::to_string(desc.heads) +
                " seq_len=" + std::to_string(desc.seq_len) +
                " head_dim=" + std::to_string(desc.head_dim));
  }
  const size_t count = static_cast<size_t>(desc.heads) * static_cast<size_t>(desc.seq_len) *
                       static_cast<size_t>(desc.head_dim);
  AttentionInputs in;
  in.q.resize(count);
  in.k.resize(count);
  in.v.resize(count);
  fill_normal(in.q, seed, 1, 1.0);
  fill_normal(in.k, seed, 2, 1.0);
  fill_normal(in.v, seed, 3, 1.0);
  return in;
}

namespace {

// The fp64 logits of row `x` against w_gate and the bias, sorted: the smallest gap between two
// neighbours among the k + 1 largest. The k-th and (k+1)-th gap decides which experts are chosen;
// the gaps above it decide their order, which the check compares slot by slot.
double min_logit_gap(const MoeDesc& desc, const std::vector<float>& w_gate,
                     const std::vector<float>& gate_bias, const float* x,
                     std::vector<double>& logits) {
  const size_t d = static_cast<size_t>(desc.d_model);
  const size_t experts = static_cast<size_t>(desc.experts);
  for (size_t e = 0; e < experts; ++e) logits[e] = static_cast<double>(gate_bias[e]);
  for (size_t k = 0; k < d; ++k) {
    const double xk = static_cast<double>(x[k]);
    for (size_t e = 0; e < experts; ++e)
      logits[e] += xk * static_cast<double>(w_gate[k * experts + e]);
  }
  std::sort(logits.begin(), logits.end(), std::greater<double>());
  const size_t top_k = static_cast<size_t>(desc.top_k);
  double gap = logits[0] - logits[1];
  for (size_t i = 1; i < top_k; ++i) gap = std::min(gap, logits[i] - logits[i + 1]);
  return gap;
}

}  // namespace

MoeInputs make_moe_inputs(const MoeDesc& desc, uint64_t seed, double margin) {
  if (desc.tokens <= 0 || desc.d_model <= 0 || desc.d_ff <= 0 || desc.experts <= 0 ||
      desc.top_k <= 0) {
    throw Error("moe shape must be positive, got tokens=" + std::to_string(desc.tokens) +
                " d_model=" + std::to_string(desc.d_model) + " d_ff=" + std::to_string(desc.d_ff) +
                " experts=" + std::to_string(desc.experts) +
                " top_k=" + std::to_string(desc.top_k));
  }
  if (desc.top_k > desc.experts) {
    throw Error("moe top_k=" + std::to_string(desc.top_k) +
                " is above experts=" + std::to_string(desc.experts));
  }
  const size_t tokens = static_cast<size_t>(desc.tokens);
  const size_t d = static_cast<size_t>(desc.d_model);
  const size_t f = static_cast<size_t>(desc.d_ff);
  const size_t experts = static_cast<size_t>(desc.experts);
  MoeInputs in;
  in.x.resize(tokens * d);
  in.w_gate.resize(d * experts);
  in.gate_bias.assign(experts, 0.0F);
  in.w1.resize(experts * d * f);
  in.w2.resize(experts * f * d);
  fill_normal(in.x, seed, 1, 1.0);
  fill_normal(in.w_gate, seed, 2, 1.0 / std::sqrt(static_cast<double>(d)));
  fill_normal(in.w1, seed, 3, 1.0 / std::sqrt(static_cast<double>(d)));
  fill_normal(in.w2, seed, 4, 1.0 / std::sqrt(static_cast<double>(f)));
  if (desc.skew == MoeSkew::kHalfToOne) in.gate_bias[0] = kMoeSkewBias;
  if (desc.top_k == desc.experts) return in;

  std::vector<double> logits(experts);
  uint64_t redraw_stream = 16;
  for (size_t t = 0; t < tokens; ++t) {
    float* row = in.x.data() + t * d;
    if (min_logit_gap(desc, in.w_gate, in.gate_bias, row, logits) >= margin) continue;
    bool settled = false;
    for (int attempt = 0; attempt < kMoeMaxRedraws && !settled; ++attempt) {
      fill_normal(std::span<float>(row, d), seed, redraw_stream++, 1.0);
      settled = min_logit_gap(desc, in.w_gate, in.gate_bias, row, logits) >= margin;
    }
    if (!settled) {
      throw Error("moe inputs: token " + std::to_string(t) +
                  " has no x row whose k + 1 largest logits all differ by at least " +
                  std::to_string(margin) + " after " + std::to_string(kMoeMaxRedraws) + " draws");
    }
    ++in.redrawn_rows;
  }
  return in;
}

Tolerances Tolerances::load(const std::filesystem::path& file) {
  std::ifstream in(file);
  if (!in) throw Error("cannot read tolerances file " + file.string());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Tolerances tolerances;
  tolerances.file_ = file;
  for (const auto& [key, raw] : parse_flat_object(text)) {
    char* end = nullptr;
    const double value = std::strtod(raw.c_str(), &end);
    if (end == raw.c_str() || *end != '\0') {
      std::string message = "tolerances file ";
      message += file.string();
      message += ": key \"";
      message += key;
      message += "\" must be a number, got: ";
      message += raw;
      throw Error(message);
    }
    tolerances.values_[key] = value;
  }
  return tolerances;
}

double Tolerances::get(const std::string& key) const {
  const auto it = values_.find(key);
  if (it == values_.end()) {
    throw Error("tolerances file " + file_.string() + " has no key \"" + key + "\"");
  }
  return it->second;
}

void GemmRun::reset_outputs() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::fill(c.begin(), c.end(), nan);
  std::fill_n(workspace.get(), static_cast<size_t>(workspace_bytes) / sizeof(float), nan);
}

kf_args GemmRun::args(const GemmDesc& desc) {
  kf_args args{KF_OP_GEMM, {}, nullptr, 0};
  args.u.gemm = {
      desc.m,  desc.n, desc.k, desc.epi, inputs.a.data(), inputs.b.data(), inputs.bias.data(),
      c.data()};
  args.workspace = workspace.get();
  args.workspace_bytes = workspace_bytes;
  return args;
}

void AttentionRun::reset_outputs() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::fill(o.begin(), o.end(), nan);
  std::fill_n(workspace.get(), static_cast<size_t>(workspace_bytes) / sizeof(float), nan);
}

kf_args AttentionRun::args(const AttentionDesc& desc) {
  kf_args args{KF_OP_ATTENTION, {}, nullptr, 0};
  args.u.attention = {desc.heads,      desc.seq_len,    desc.head_dim,   desc.causal ? 1 : 0,
                      inputs.q.data(), inputs.k.data(), inputs.v.data(), o.data()};
  args.workspace = workspace.get();
  args.workspace_bytes = workspace_bytes;
  return args;
}

void MoeRun::reset_outputs() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::fill(y.begin(), y.end(), nan);
  std::fill(topk_idx.begin(), topk_idx.end(), -1);
  std::fill(topk_w.begin(), topk_w.end(), nan);
  std::fill_n(workspace.get(), static_cast<size_t>(workspace_bytes) / sizeof(float), nan);
}

kf_args MoeRun::args(const MoeDesc& desc) {
  kf_args args{KF_OP_MOE, {}, nullptr, 0};
  args.u.moe = {desc.tokens,
                desc.d_model,
                desc.d_ff,
                desc.experts,
                desc.top_k,
                inputs.x.data(),
                inputs.w_gate.data(),
                inputs.gate_bias.data(),
                inputs.w1.data(),
                inputs.w2.data(),
                y.data(),
                topk_idx.data(),
                topk_w.data()};
  args.workspace = workspace.get();
  args.workspace_bytes = workspace_bytes;
  return args;
}

namespace {

// The arguments of whichever run a ValidatedKernel holds.
kf_args args_of(Run& run, const ProblemSpec& spec) {
  if (auto* gemm = std::get_if<GemmRun>(&run)) return gemm->args(spec.gemm);
  if (auto* moe = std::get_if<MoeRun>(&run)) return moe->args(spec.moe);
  return std::get<AttentionRun>(run).args(spec.attention);
}

}  // namespace

void ValidatedKernel::write_outputs(const std::filesystem::path& dir) const {
  std::filesystem::create_directories(dir);
  if (const auto* gemm = std::get_if<GemmRun>(&run_)) {
    write_npy(dir / "c.npy", gemm->c, {spec_.gemm.m, spec_.gemm.n});
  } else if (const auto* attention = std::get_if<AttentionRun>(&run_)) {
    const AttentionDesc& a = spec_.attention;
    write_npy(dir / "o.npy", attention->o, {a.heads, a.seq_len, a.head_dim});
  } else {
    const auto& moe = std::get<MoeRun>(run_);
    const MoeDesc& m = spec_.moe;
    write_npy(dir / "y.npy", moe.y, {m.tokens, m.d_model});
    write_npy(dir / "topk_idx.npy", moe.topk_idx, {m.tokens, m.top_k});
    write_npy(dir / "topk_w.npy", moe.topk_w, {m.tokens, m.top_k});
  }
}

int64_t ValidatedKernel::workspace_bytes() const {
  return std::visit([](const auto& run) { return run.workspace_bytes; }, run_);
}

std::variant<ValidatedKernel, Rejected> validate_kernel(
    LoadedKernel kernel, ThreadPool& pool, const ProblemSpec& spec, uint64_t seed,
    const std::filesystem::path& reference_cache, const Tolerances& tolerances) {
  const auto check = [&](const ProblemSpec& shape, bool use_cache, Run& run) {
    if (shape.op == KF_OP_MOE) {
      return run_and_check_moe(kernel, pool, shape, seed, reference_cache, use_cache,
                               tolerances.get("moe_tau"), tolerances.get("moe_w_tau"),
                               run.emplace<MoeRun>());
    }
    if (shape.op == KF_OP_ATTENTION) {
      return run_and_check_attention(kernel, pool, shape, seed, reference_cache, use_cache,
                                     tolerances.get("attention_tau"), run.emplace<AttentionRun>());
    }
    return run_and_check_gemm(kernel, pool, shape, seed, reference_cache, use_cache,
                              run.emplace<GemmRun>());
  };
  Run target;
  const Verdict verdict = check(spec, true, target);
  if (!verdict.ok) return Rejected{verdict, problem_json(spec)};
  for (const ProblemSpec& shape : validation_shapes(spec)) {
    Run small;
    const Verdict small_verdict = check(shape, false, small);
    if (!small_verdict.ok) return Rejected{small_verdict, problem_json(shape)};
  }
  return ValidatedKernel(std::move(kernel), spec, std::move(target), verdict);
}

void run_validated(const ValidatedKernel& validated, ThreadPool& pool) {
  kf_args args = args_of(validated.run_, validated.spec_);
  const int status = validated.kernel_.run(args, pool);
  if (status != 0) {
    throw KernelFailed("kernel returned status " + std::to_string(status) + " while timing " +
                           problem_id(validated.spec_),
                       status);
  }
}

TimingStats time_kernel(const ValidatedKernel& validated, ThreadPool& pool,
                        const TimingOptions& options) {
  for (int i = 0; i < options.warmup; ++i) run_validated(validated, pool);
  std::vector<int64_t> samples;
  bool truncated = false;
  const int64_t start = now_ns();
  const int64_t budget_ns = static_cast<int64_t>(options.min_seconds * 1e9);
  while (static_cast<int>(samples.size()) < options.max_repeats) {
    const int64_t t0 = now_ns();
    run_validated(validated, pool);
    samples.push_back(now_ns() - t0);
    if (samples.size() == 3 && options.truncate_above_ns) {
      std::vector<int64_t> sorted = samples;
      std::sort(sorted.begin(), sorted.end());
      if (sorted[1] > *options.truncate_above_ns) {
        truncated = true;
        break;
      }
    }
    if (static_cast<int>(samples.size()) >= options.min_repeats && now_ns() - start >= budget_ns) {
      break;
    }
  }
  return summarize(std::move(samples), truncated);
}

}  // namespace kf
