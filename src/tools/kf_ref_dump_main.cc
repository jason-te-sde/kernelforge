// kf-ref-dump --problem '<json>' --seed N --out DIR
//
// Writes the seeded inputs of a problem as float32 .npy files and its fp64 reference output as
// float64 .npy files into DIR, so that Python never regenerates inputs. Supported ops:
//   gemm  {"op":"gemm","m":M,"n":N,"k":K,"epilogue":"none"|"bias"|"bias_gelu"}
//         writes a.npy, b.npy, bias.npy (unless the epilogue is none), ref.npy and absprod.npy.
// Inputs follow rule R4: A ~ N(0,1) on stream 1, B ~ N(0,1/sqrt(K)) on stream 2, bias ~ N(0,1) on
// stream 3.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include "kf/abi.h"
#include "runtime/error.h"
#include "runtime/npy.h"
#include "runtime/problem_json.h"
#include "runtime/reference.h"
#include "runtime/validation_run.h"
#include "tools/tool_args.h"

namespace {

void dump_gemm(const std::string& problem, uint64_t seed, const std::filesystem::path& out) {
  const kf::GemmDesc desc = kf::parse_problem(problem).gemm;
  const size_t m = static_cast<size_t>(desc.m);
  const size_t n = static_cast<size_t>(desc.n);
  const kf::GemmInputs inputs = kf::make_gemm_inputs(desc, seed);
  const std::vector<float>& a = inputs.a;
  const std::vector<float>& b = inputs.b;
  const std::vector<float>& bias = inputs.bias;
  std::vector<double> ref(m * n);
  std::vector<double> absprod(m * n);
  kf::gemm_reference(desc, a.data(), b.data(), bias.data(), ref);
  kf::gemm_abs_product(desc, a.data(), b.data(), absprod);

  std::filesystem::create_directories(out);
  kf::write_npy(out / "a.npy", a, {desc.m, desc.k});
  kf::write_npy(out / "b.npy", b, {desc.k, desc.n});
  if (desc.epi != KF_EPI_NONE) kf::write_npy(out / "bias.npy", bias, {desc.n});
  kf::write_npy(out / "ref.npy", ref, {desc.m, desc.n});
  kf::write_npy(out / "absprod.npy", absprod, {desc.m, desc.n});
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const kf::tools::Args args(argc, argv);
    const std::string problem = args.text("problem");
    const int64_t seed = args.integer("seed");
    const std::filesystem::path out = args.text("out");
    dump_gemm(problem, static_cast<uint64_t>(seed), out);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "kf-ref-dump: %s\n", error.what());
    return 1;
  }
}
