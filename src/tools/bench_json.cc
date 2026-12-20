#include "tools/bench_json.h"

#include <cmath>
#include <cstdio>
#include <sstream>

namespace kf::tools {
namespace {

std::string quoted(const std::string& text) {
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof buffer, "\\u%04x", static_cast<unsigned>(c));
          out += buffer;
        } else {
          out += c;
        }
    }
  }
  return out + "\"";
}

// JSON has no NaN or infinity.
std::string number(double value) {
  if (!std::isfinite(value)) return "null";
  char buffer[40];
  std::snprintf(buffer, sizeof buffer, "%.17g", value);
  return buffer;
}

std::string timing_json(const TimingStats& t) {
  std::ostringstream out;
  out << "{\"median_ns\": " << t.median_ns << ", \"p25_ns\": " << t.p25_ns
      << ", \"p75_ns\": " << t.p75_ns << ", \"min_ns\": " << t.min_ns
      << ", \"cv\": " << number(t.cv) << ", \"repeats\": " << t.repeats
      << ", \"truncated\": " << (t.truncated ? "true" : "false") << ", \"samples_ns\": [";
  for (size_t i = 0; i < t.samples_ns.size(); ++i) {
    out << (i == 0 ? "" : ", ") << t.samples_ns[i];
  }
  out << "]}";
  return out.str();
}

}  // namespace

std::string to_json(const BenchOutput& o) {
  std::ostringstream out;
  out << "{\"status\": " << (o.ok ? "\"ok\"" : "\"incorrect\"")
      << ", \"verdict\": {\"ok\": " << (o.verdict.ok ? "true" : "false")
      << ", \"max_abs_err\": " << number(o.verdict.max_abs_err)
      << ", \"max_ratio\": " << number(o.verdict.max_ratio)
      << ", \"max_w_err\": " << number(o.verdict.max_w_err)
      << ", \"worst_index\": " << o.verdict.worst_index
      << ", \"reason\": " << quoted(o.verdict.reason) << ", \"shape\": " << quoted(o.shape)
      << "}, \"timing\": " << (o.timing ? timing_json(*o.timing) : "null")
      << ", \"gflops\": " << (o.gflops ? number(*o.gflops) : "null")
      << ", \"workspace_bytes\": " << o.workspace_bytes << ", \"counters\": ";
  if (o.counters) {
    out << "{";
    bool first = true;
    for (const auto& [name, value] : *o.counters) {
      out << (first ? "" : ", ") << quoted(name) << ": " << value;
      first = false;
    }
    out << "}";
  } else {
    out << "null";
  }
  out << ", \"kernel_info\": {\"schedule_hash\": " << quoted(o.schedule_hash)
      << ", \"generator_version\": " << quoted(o.generator_version)
      << "}, \"threads\": " << o.threads << ", \"workers\": " << o.workers << "}\n";
  return out.str();
}

}  // namespace kf::tools
