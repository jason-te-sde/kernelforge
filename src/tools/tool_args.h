#ifndef KF_TOOLS_TOOL_ARGS_H
#define KF_TOOLS_TOOL_ARGS_H

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "runtime/error.h"

namespace kf::tools {

// `--name value` pairs, in the order given, and the valueless switches named in `switches`.
// Anything else is an error that names the argument.
class Args {
 public:
  Args(int argc, char** argv, std::initializer_list<std::string> switches = {}) {
    for (int i = 1; i < argc;) {
      const std::string name = argv[i];
      if (name.rfind("--", 0) != 0) {
        throw Error("expected `--name value` pairs, got: " + name);
      }
      const std::string bare = name.substr(2);
      if (std::find(switches.begin(), switches.end(), bare) != switches.end()) {
        pairs_.emplace_back(bare, "");
        ++i;
        continue;
      }
      if (i + 1 >= argc) {
        throw Error("expected `--name value` pairs, got: " + name);
      }
      pairs_.emplace_back(bare, argv[i + 1]);
      i += 2;
    }
  }

  bool has(const std::string& name) const {
    for (const auto& pair : pairs_) {
      if (pair.first == name) return true;
    }
    return false;
  }

  int64_t integer_or(const std::string& name, int64_t fallback) const {
    return has(name) ? integer(name) : fallback;
  }

  double number_or(const std::string& name, double fallback) const {
    return has(name) ? number(name) : fallback;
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
