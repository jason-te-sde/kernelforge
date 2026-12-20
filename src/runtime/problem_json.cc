#include "runtime/problem_json.h"

#include <cerrno>
#include <cstdlib>

#include "runtime/error.h"

namespace kf {
namespace {

int64_t to_int(const std::map<std::string, std::string>& fields, const std::string& key,
               const std::string& json) {
  const auto it = fields.find(key);
  if (it == fields.end()) throw Error("problem has no field \"" + key + "\": " + json);
  char* end = nullptr;
  errno = 0;
  const long long value = std::strtoll(it->second.c_str(), &end, 10);
  if (errno != 0 || end == it->second.c_str() || *end != '\0') {
    throw Error("problem field \"" + key + "\" must be an integer, got: " + it->second);
  }
  return value;
}

kf_epilogue parse_epilogue(const std::string& name) {
  if (name == "none") return KF_EPI_NONE;
  if (name == "bias") return KF_EPI_BIAS;
  if (name == "bias_gelu") return KF_EPI_BIAS_GELU;
  throw Error("unknown epilogue \"" + name + "\": expected none, bias or bias_gelu");
}

const char* epilogue_name(kf_epilogue epi) {
  switch (epi) {
    case KF_EPI_NONE:
      return "none";
    case KF_EPI_BIAS:
      return "bias";
    case KF_EPI_BIAS_GELU:
      return "bias_gelu";
  }
  return "?";
}

bool to_bool(const std::map<std::string, std::string>& fields, const std::string& key,
             const std::string& json) {
  const auto it = fields.find(key);
  if (it == fields.end()) throw Error("problem has no field \"" + key + "\": " + json);
  if (it->second == "true") return true;
  if (it->second == "false") return false;
  throw Error("problem field \"" + key + "\" must be true or false, got: " + it->second);
}

const char* skew_name(MoeSkew skew) { return skew == MoeSkew::kHalfToOne ? "half_to_one" : "none"; }

MoeSkew parse_skew(const std::string& name) {
  if (name == "none") return MoeSkew::kNone;
  if (name == "half_to_one") return MoeSkew::kHalfToOne;
  throw Error("unknown skew \"" + name + "\": expected none or half_to_one");
}

}  // namespace

std::map<std::string, std::string> parse_flat_object(const std::string& text) {
  std::map<std::string, std::string> fields;
  size_t at = 0;
  const auto fail = [&](const std::string& what) -> void {
    throw Error("invalid JSON object (" + what + "): " + text);
  };
  const auto skip_space = [&] {
    while (at < text.size() &&
           (text[at] == ' ' || text[at] == '\n' || text[at] == '\t' || text[at] == '\r')) {
      ++at;
    }
  };
  const auto read_string = [&]() -> std::string {
    std::string out;
    ++at;  // the opening quote
    while (at < text.size() && text[at] != '"') {
      if (text[at] == '\\' && at + 1 < text.size()) ++at;
      out += text[at++];
    }
    if (at >= text.size()) fail("unterminated string");
    ++at;
    return out;
  };

  skip_space();
  if (at >= text.size() || text[at] != '{') fail("expected '{'");
  ++at;
  skip_space();
  if (at < text.size() && text[at] == '}') return fields;
  for (;;) {
    skip_space();
    if (at >= text.size() || text[at] != '"') fail("expected a quoted key");
    const std::string key = read_string();
    skip_space();
    if (at >= text.size() || text[at] != ':') fail("expected ':' after \"" + key + "\"");
    ++at;
    skip_space();
    if (at < text.size() && text[at] == '"') {
      fields[key] = read_string();
    } else {
      const size_t start = at;
      while (at < text.size() && text[at] != ',' && text[at] != '}' && text[at] != ' ' &&
             text[at] != '\n' && text[at] != '\t' && text[at] != '\r') {
        ++at;
      }
      if (at == start) fail("no value for \"" + key + "\"");
      fields[key] = text.substr(start, at - start);
    }
    skip_space();
    if (at < text.size() && text[at] == ',') {
      ++at;
      continue;
    }
    if (at < text.size() && text[at] == '}') return fields;
    fail("expected ',' or '}'");
  }
}

ProblemSpec parse_problem(const std::string& json) {
  const auto fields = parse_flat_object(json);
  const auto op = fields.find("op");
  if (op == fields.end()) throw Error("problem has no field \"op\": " + json);
  if (op->second == "attention") {
    ProblemSpec spec{};
    spec.op = KF_OP_ATTENTION;
    spec.attention = {to_int(fields, "heads", json), to_int(fields, "seq_len", json),
                      to_int(fields, "head_dim", json), to_bool(fields, "causal", json)};
    if (spec.attention.heads <= 0 || spec.attention.seq_len <= 0 || spec.attention.head_dim <= 0) {
      throw Error("attention shape must be positive: " + json);
    }
    return spec;
  }
  if (op->second == "moe") {
    ProblemSpec spec{};
    spec.op = KF_OP_MOE;
    const auto skew = fields.find("skew");
    if (skew == fields.end()) throw Error("problem has no field \"skew\": " + json);
    spec.moe = {to_int(fields, "tokens", json), to_int(fields, "d_model", json),
                to_int(fields, "d_ff", json),   to_int(fields, "experts", json),
                to_int(fields, "top_k", json),  parse_skew(skew->second)};
    const MoeDesc& m = spec.moe;
    if (m.tokens <= 0 || m.d_model <= 0 || m.d_ff <= 0 || m.experts <= 0 || m.top_k <= 0) {
      throw Error("moe shape must be positive: " + json);
    }
    if (m.top_k > m.experts) {
      throw Error("moe top_k=" + std::to_string(m.top_k) +
                  " is above experts=" + std::to_string(m.experts) + ": " + json);
    }
    return spec;
  }
  if (op->second != "gemm") {
    throw Error("unsupported op \"" + op->second +
                "\": this build handles gemm, attention and moe");
  }
  const auto epilogue = fields.find("epilogue");
  if (epilogue == fields.end()) throw Error("problem has no field \"epilogue\": " + json);
  ProblemSpec spec{};
  spec.op = KF_OP_GEMM;
  spec.gemm = {to_int(fields, "m", json), to_int(fields, "n", json), to_int(fields, "k", json),
               parse_epilogue(epilogue->second)};
  if (spec.gemm.m <= 0 || spec.gemm.n <= 0 || spec.gemm.k <= 0) {
    throw Error("gemm shape must be positive: " + json);
  }
  return spec;
}

std::string problem_json(const ProblemSpec& spec) {
  if (spec.op == KF_OP_MOE) {
    const MoeDesc& m = spec.moe;
    return "{\"op\":\"moe\",\"tokens\":" + std::to_string(m.tokens) +
           ",\"d_model\":" + std::to_string(m.d_model) + ",\"d_ff\":" + std::to_string(m.d_ff) +
           ",\"experts\":" + std::to_string(m.experts) + ",\"top_k\":" + std::to_string(m.top_k) +
           ",\"skew\":\"" + skew_name(m.skew) + "\"}";
  }
  if (spec.op == KF_OP_ATTENTION) {
    const AttentionDesc& a = spec.attention;
    return "{\"op\":\"attention\",\"heads\":" + std::to_string(a.heads) +
           ",\"seq_len\":" + std::to_string(a.seq_len) +
           ",\"head_dim\":" + std::to_string(a.head_dim) +
           ",\"causal\":" + (a.causal ? "true" : "false") + "}";
  }
  return "{\"op\":\"gemm\",\"m\":" + std::to_string(spec.gemm.m) +
         ",\"n\":" + std::to_string(spec.gemm.n) + ",\"k\":" + std::to_string(spec.gemm.k) +
         ",\"epilogue\":\"" + epilogue_name(spec.gemm.epi) + "\"}";
}

std::string problem_id(const ProblemSpec& spec) {
  if (spec.op == KF_OP_MOE) {
    const MoeDesc& m = spec.moe;
    return "moe-t" + std::to_string(m.tokens) + "-d" + std::to_string(m.d_model) + "-f" +
           std::to_string(m.d_ff) + "-e" + std::to_string(m.experts) + "-k" +
           std::to_string(m.top_k) + "-" + skew_name(m.skew);
  }
  if (spec.op == KF_OP_ATTENTION) {
    const AttentionDesc& a = spec.attention;
    return "attention-h" + std::to_string(a.heads) + "-l" + std::to_string(a.seq_len) + "-d" +
           std::to_string(a.head_dim) + (a.causal ? "-causal" : "-noncausal");
  }
  return "gemm-" + std::to_string(spec.gemm.m) + "x" + std::to_string(spec.gemm.n) + "x" +
         std::to_string(spec.gemm.k) + "-" + epilogue_name(spec.gemm.epi);
}

std::vector<ProblemSpec> validation_shapes(const ProblemSpec& spec) {
  std::vector<ProblemSpec> out;
  if (spec.op == KF_OP_MOE) {
    const int64_t shapes[3][3] = {{1, 13, 19}, {7, 18, 41}, {129, 67, 300}};
    for (const auto& shape : shapes) {
      ProblemSpec small = spec;
      small.moe.tokens = shape[0];
      small.moe.d_model = shape[1];
      small.moe.d_ff = shape[2];
      out.push_back(small);
    }
    return out;
  }
  if (spec.op == KF_OP_ATTENTION) {
    const int64_t shapes[3][2] = {{1, 1}, {2, 17}, {3, 130}};
    for (const auto& shape : shapes) {
      ProblemSpec small = spec;
      small.attention.heads = shape[0];
      small.attention.seq_len = shape[1];
      out.push_back(small);
    }
    return out;
  }
  const int64_t shapes[3][3] = {{1, 1, 1}, {7, 13, 5}, {129, 67, 300}};
  for (const auto& shape : shapes) {
    ProblemSpec small = spec;
    small.gemm = {shape[0], shape[1], shape[2], spec.gemm.epi};
    out.push_back(small);
  }
  return out;
}

}  // namespace kf
