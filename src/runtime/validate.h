#ifndef KF_RUNTIME_VALIDATE_H
#define KF_RUNTIME_VALIDATE_H

#include <cstdint>
#include <span>
#include <string>

#include "runtime/reference.h"

namespace kf {

struct Verdict {
  bool ok;
  double max_abs_err;   // the largest |got - ref| over the finite elements
  double max_ratio;     // the largest |got - ref| / bound
  int64_t worst_index;  // the element with that ratio, or the first non-finite one
  std::string reason;   // empty when ok
};

// The per-element error bound of a GEMM computed in fp32 in any summation order, with u = 2^-24 and
// gamma_K = K u / (1 - K u):
//   none, bias: 2 gamma_K absprod + 1e-7 (1 + |ref|)          (bias adds one rounding)
//   bias_gelu:  1.2 * 2 gamma_K absprod + 4e-6 (1 + |ref|)    (|GELU'| <= 1.2; vector GELU <= 2e-6)
// Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., section 3.5, eq. (3.13).
double gemm_error_bound(const GemmDesc& desc, double absprod, double ref);

// Compares `got` with the double reference element by element against gemm_error_bound. The first
// non-finite element fails with reason "non-finite at <i>"; otherwise every element is scanned and
// the verdict fails when any has !(err <= bound). All three spans must hold m*n elements; a
// mismatch throws kf::Error.
Verdict check_gemm(const GemmDesc& desc, std::span<const float> got, std::span<const double> ref,
                   std::span<const double> absprod);

}  // namespace kf

#endif  // KF_RUNTIME_VALIDATE_H
