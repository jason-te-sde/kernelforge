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
  if (op->second != "gemm") {
    throw Error("unsupported op \"" + op->second + "\": this build handles gemm");
  }
  const auto epilogue = fields.find("epilogue");
  if (epilogue == fields.end()) throw Error("problem has no field \"epilogue\": " + json);
  ProblemSpec spec{KF_OP_GEMM,
                   {to_int(fields, "m", json), to_int(fields, "n", json), to_int(fields, "k", json),
                    parse_epilogue(epilogue->second)}};
  if (spec.gemm.m <= 0 || spec.gemm.n <= 0 || spec.gemm.k <= 0) {
    throw Error("gemm shape must be positive: " + json);
  }
  return spec;
}

std::string problem_json(const ProblemSpec& spec) {
  return "{\"op\":\"gemm\",\"m\":" + std::to_string(spec.gemm.m) +
         ",\"n\":" + std::to_string(spec.gemm.n) + ",\"k\":" + std::to_string(spec.gemm.k) +
         ",\"epilogue\":\"" + epilogue_name(spec.gemm.epi) + "\"}";
}

std::string problem_id(const ProblemSpec& spec) {
  return "gemm-" + std::to_string(spec.gemm.m) + "x" + std::to_string(spec.gemm.n) + "x" +
         std::to_string(spec.gemm.k) + "-" + epilogue_name(spec.gemm.epi);
}

std::vector<ProblemSpec> validation_shapes(const ProblemSpec& spec) {
  const int64_t shapes[3][3] = {{1, 1, 1}, {7, 13, 5}, {129, 67, 300}};
  std::vector<ProblemSpec> out;
  for (const auto& shape : shapes) {
    out.push_back({spec.op, {shape[0], shape[1], shape[2], spec.gemm.epi}});
  }
  return out;
}

}  // namespace kf
