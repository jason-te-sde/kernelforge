// kf-ref-dump --problem '<json>' --seed N --out DIR
//
// Writes the seeded inputs of a problem as float32 .npy files and its fp64 reference output as
// float64 .npy files into DIR, so that Python never regenerates inputs. Supported ops:
//   gemm  {"op":"gemm","m":M,"n":N,"k":K,"epilogue":"none"|"bias"|"bias_gelu"}
//         writes a.npy, b.npy, bias.npy (unless the epilogue is none), ref.npy and absprod.npy.
//   attention  {"op":"attention","heads":H,"seq_len":L,"head_dim":D,"causal":true|false}
//         writes q.npy, k.npy, v.npy and ref.npy, each [H, L, D].
//   moe
//   {"op":"moe","tokens":T,"d_model":D,"d_ff":F,"experts":E,"top_k":K,"skew":"none"|"half_to_one"}
//         writes x.npy [T,D], w_gate.npy [D,E], gate_bias.npy [E], w1.npy [E,D,F], w2.npy
//         [E,F,D] (float32), ref.npy [T,D] and topk_w.npy [T,K] (float64) and topk_idx.npy [T,K]
//         (int32), and prints {"redrawn_rows": N, "inputs_version": V}: the rows of x the
//         logit-margin guard replaced and the version of the input generator.
// Inputs follow rule R4: A ~ N(0,1) on stream 1, B ~ N(0,1/sqrt(K)) on stream 2, bias ~ N(0,1) on
// stream 3; Q, K and V ~ N(0,1) on streams 1, 2 and 3; the MoE inputs are described at
// make_moe_inputs.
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

void dump_attention(const std::string& problem, uint64_t seed, const std::filesystem::path& out) {
  const kf::AttentionDesc desc = kf::parse_problem(problem).attention;
  const kf::AttentionInputs inputs = kf::make_attention_inputs(desc, seed);
  std::vector<double> ref(inputs.q.size());
  kf::attention_reference(desc, inputs.q.data(), inputs.k.data(), inputs.v.data(), ref);

  const std::vector<int64_t> shape = {desc.heads, desc.seq_len, desc.head_dim};
  std::filesystem::create_directories(out);
  kf::write_npy(out / "q.npy", inputs.q, shape);
  kf::write_npy(out / "k.npy", inputs.k, shape);
  kf::write_npy(out / "v.npy", inputs.v, shape);
  kf::write_npy(out / "ref.npy", ref, shape);
}

void dump_moe(const std::string& problem, uint64_t seed, const std::filesystem::path& out) {
  const kf::MoeDesc desc = kf::parse_problem(problem).moe;
  const kf::MoeInputs in = kf::make_moe_inputs(desc, seed);
  const kf::MoeReference ref = kf::moe_reference(desc, in.x.data(), in.w_gate.data(),
                                                 in.gate_bias.data(), in.w1.data(), in.w2.data());
  std::filesystem::create_directories(out);
  kf::write_npy(out / "x.npy", in.x, {desc.tokens, desc.d_model});
  kf::write_npy(out / "w_gate.npy", in.w_gate, {desc.d_model, desc.experts});
  kf::write_npy(out / "gate_bias.npy", in.gate_bias, {desc.experts});
  kf::write_npy(out / "w1.npy", in.w1, {desc.experts, desc.d_model, desc.d_ff});
  kf::write_npy(out / "w2.npy", in.w2, {desc.experts, desc.d_ff, desc.d_model});
  kf::write_npy(out / "ref.npy", ref.y, {desc.tokens, desc.d_model});
  kf::write_npy(out / "topk_idx.npy", ref.topk_idx, {desc.tokens, desc.top_k});
  kf::write_npy(out / "topk_w.npy", ref.topk_w, {desc.tokens, desc.top_k});
  std::printf("{\"redrawn_rows\": %lld, \"inputs_version\": %d}\n",
              static_cast<long long>(in.redrawn_rows), kf::kMoeInputsVersion);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const kf::tools::Args args(argc, argv);
    const std::string problem = args.text("problem");
    const int64_t seed = args.integer("seed");
    const std::filesystem::path out = args.text("out");
    const kf_op op = kf::parse_problem(problem).op;
    if (op == KF_OP_ATTENTION) {
      dump_attention(problem, static_cast<uint64_t>(seed), out);
    } else if (op == KF_OP_MOE) {
      dump_moe(problem, static_cast<uint64_t>(seed), out);
    } else {
      dump_gemm(problem, static_cast<uint64_t>(seed), out);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "kf-ref-dump: %s\n", error.what());
    return 1;
  }
}
