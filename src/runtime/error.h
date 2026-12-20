#ifndef KF_RUNTIME_ERROR_H
#define KF_RUNTIME_ERROR_H

#include <stdexcept>

namespace kf {

// Thrown by the runtime and the harness when an input is invalid or an environment check fails.
// The message names the input at fault.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

}  // namespace kf

#endif  // KF_RUNTIME_ERROR_H
