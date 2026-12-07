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
#include "runtime/inputs.h"
#include "runtime/npy.h"
#include "runtime/reference.h"
#include "tools/tool_args.h"

namespace {

// The raw text of the value that follows `"key":` in a flat JSON object, without quotes around a
// string. Throws when the key is missing.
std::string json_field(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  size_t at = json.find(needle);
  if (at == std::string::npos) {
    throw kf::Error("problem has no field \"" + key + "\": " + json);
  }
  at = json.find(':', at + needle.size());
  if (at == std::string::npos) {
    throw kf::Error("problem field \"" + key + "\" has no value: " + json);
  }
  ++at;
  while (at < json.size() && json[at] == ' ') ++at;
  if (at < json.size() && json[at] == '"') {
    const size_t end = json.find('"', at + 1);
    if (end == std::string::npos) throw kf::Error("unterminated string in problem: " + json);
    return json.substr(at + 1, end - at - 1);
  }
  const size_t end = json.find_first_of(",} \n", at);
  return json.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

int64_t json_int(const std::string& json, const std::string& key) {
  const std::string text = json_field(json, key);
  char* end = nullptr;
  const long long value = std::strtoll(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0') {
    throw kf::Error("problem field \"" + key + "\" must be an integer, got: " + text);
  }
  return value;
}

kf_epilogue parse_epilogue(const std::string& name) {
  if (name == "none") return KF_EPI_NONE;
  if (name == "bias") return KF_EPI_BIAS;
  if (name == "bias_gelu") return KF_EPI_BIAS_GELU;
  throw kf::Error("unknown epilogue \"" + name + "\": expected none, bias or bias_gelu");
}

void dump_gemm(const std::string& problem, uint64_t seed, const std::filesystem::path& out) {
  const kf::GemmDesc desc{json_int(problem, "m"), json_int(problem, "n"), json_int(problem, "k"),
                          parse_epilogue(json_field(problem, "epilogue"))};
  if (desc.m <= 0 || desc.n <= 0 || desc.k <= 0) {
    throw kf::Error("gemm shape must be positive: " + problem);
  }
  const size_t m = static_cast<size_t>(desc.m);
  const size_t n = static_cast<size_t>(desc.n);
  const size_t k = static_cast<size_t>(desc.k);
  std::vector<float> a(m * k);
  std::vector<float> b(k * n);
  std::vector<float> bias(n);
  kf::fill_normal(a, seed, 1, 1.0);
  kf::fill_normal(b, seed, 2, 1.0 / std::sqrt(static_cast<double>(desc.k)));
  kf::fill_normal(bias, seed, 3, 1.0);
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
    const std::string op = json_field(problem, "op");
    if (op == "gemm") {
      dump_gemm(problem, static_cast<uint64_t>(seed), out);
    } else {
      throw kf::Error("unknown op \"" + op + "\": kf-ref-dump handles gemm");
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "kf-ref-dump: %s\n", error.what());
    return 1;
  }
}
