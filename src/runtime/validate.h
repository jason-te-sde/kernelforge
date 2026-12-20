#ifndef KF_RUNTIME_VALIDATE_H
#define KF_RUNTIME_VALIDATE_H

#include <cstdint>
#include <span>
#include <string>

#include "runtime/reference.h"

namespace kf {

struct Verdict {
  bool ok;
  double max_abs_err;      // the largest |got - ref| over the finite elements
  double max_ratio;        // the largest |got - ref| / bound
  int64_t worst_index;     // the element with that ratio, or the first non-finite one
  std::string reason;      // empty when ok
  double max_w_err = 0.0;  // MoE only: the largest |topk_w - ref_w|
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

// The attention check: the largest |got - ref| over all elements must not exceed `tau`
// (results/tolerances.json, key attention_tau; ADR 0003). The first non-finite element fails with
// reason "non-finite at <i>". max_ratio is max_abs_err / tau and worst_index is the element with
// the largest error. Throws kf::Error when the sizes differ from heads*seq_len*head_dim or tau is
// not positive.
Verdict check_attention(const AttentionDesc& desc, std::span<const float> got,
                        std::span<const double> ref, double tau);

// The MoE check (ADR 0003). In this order:
//   any non-finite output or weight fails ("non-finite ...");
//   topk_idx must equal the reference exactly; the reason names the first token that differs;
//   |topk_w - ref_w| <= `w_tau` for every weight (key moe_w_tau; the largest is max_w_err);
//   the largest |y - ref_y| must not exceed `tau` (results/tolerances.json, key moe_tau).
// max_ratio is max_abs_err / tau and worst_index the element of y with the largest error (the
// first offending token's first entry for a routing or weight failure, whose max_abs_err is 0).
// Throws kf::Error when a size does not match the shape or a tolerance is not positive.
Verdict check_moe(const MoeDesc& desc, std::span<const float> got_y,
                  std::span<const int32_t> got_idx, std::span<const float> got_w,
                  const MoeReference& ref, double tau, double w_tau);

}  // namespace kf

#endif  // KF_RUNTIME_VALIDATE_H
