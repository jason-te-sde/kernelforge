#ifndef KF_TOOLS_TOOL_ARGS_H
#define KF_TOOLS_TOOL_ARGS_H

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "runtime/error.h"

namespace kf::tools {

// `--name value` pairs, in the order given. Anything else is an error that names the argument.
class Args {
 public:
  Args(int argc, char** argv) {
    for (int i = 1; i < argc; i += 2) {
      const std::string name = argv[i];
      if (name.rfind("--", 0) != 0 || i + 1 >= argc) {
        throw Error("expected `--name value` pairs, got: " + name);
      }
      pairs_.emplace_back(name.substr(2), argv[i + 1]);
    }
  }

  std::string text(const std::string& name) const {
    for (const auto& pair : pairs_) {
      if (pair.first == name) {
        return pair.second;
      }
    }
    throw Error("missing required argument --" + name);
  }

  int64_t integer(const std::string& name) const {
    const std::string value = text(name);
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(value.c_str(), &end, 10);
    if (errno != 0 || end == value.c_str() || *end != '\0') {
      throw Error("--" + name + " must be an integer, got: " + value);
    }
    return parsed;
  }

  double number(const std::string& name) const {
    const std::string value = text(name);
    char* end = nullptr;
    errno = 0;
    const double parsed = std::strtod(value.c_str(), &end);
    if (errno != 0 || end == value.c_str() || *end != '\0') {
      throw Error("--" + name + " must be a number, got: " + value);
    }
    return parsed;
  }

 private:
  std::vector<std::pair<std::string, std::string>> pairs_;
};

}  // namespace kf::tools

#endif  // KF_TOOLS_TOOL_ARGS_H
