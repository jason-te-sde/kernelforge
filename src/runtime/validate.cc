#include "runtime/validate.h"

#include <cmath>
#include <cstddef>
#include <sstream>

#include "runtime/error.h"

namespace kf {

double gemm_error_bound(const GemmDesc& desc, double absprod, double ref) {
  constexpr double kU = 1.0 / 16777216.0;  // 2^-24
  const double ku = static_cast<double>(desc.k) * kU;
  const double gamma = ku / (1.0 - ku);
  if (desc.epi == KF_EPI_BIAS_GELU) {
    return 1.2 * 2.0 * gamma * absprod + 4e-6 * (1.0 + std::fabs(ref));
  }
  return 2.0 * gamma * absprod + 1e-7 * (1.0 + std::fabs(ref));
}

Verdict check_gemm(const GemmDesc& desc, std::span<const float> got, std::span<const double> ref,
                   std::span<const double> absprod) {
  const size_t want = static_cast<size_t>(desc.m) * static_cast<size_t>(desc.n);
  if (got.size() != want || ref.size() != want || absprod.size() != want) {
    std::ostringstream message;
    message << "check_gemm needs m*n=" << want << " elements in each of got, ref and absprod, got "
            << got.size() << ", " << ref.size() << " and " << absprod.size();
    throw Error(message.str());
  }
  Verdict verdict{true, 0.0, 0.0, 0, ""};
  bool failed = false;
  for (size_t i = 0; i < want; ++i) {
    const double value = static_cast<double>(got[i]);
    if (!std::isfinite(value)) {
      verdict.ok = false;
      verdict.worst_index = static_cast<int64_t>(i);
      verdict.reason = "non-finite at " + std::to_string(i);
      return verdict;
    }
    const double err = std::fabs(value - ref[i]);
    const double bound = gemm_error_bound(desc, absprod[i], ref[i]);
    const double ratio = err / bound;
    if (err > verdict.max_abs_err) verdict.max_abs_err = err;
    if (!(err <= bound)) failed = true;
    if (ratio > verdict.max_ratio) {
      verdict.max_ratio = ratio;
      verdict.worst_index = static_cast<int64_t>(i);
    }
  }
  if (failed) {
    const size_t at = static_cast<size_t>(verdict.worst_index);
    std::ostringstream message;
    message << "error " << verdict.max_ratio << " times the bound at " << at << ": got "
            << static_cast<double>(got[at]) << ", reference " << ref[at] << ", bound "
            << gemm_error_bound(desc, absprod[at], ref[at]) << " (max abs error "
            << verdict.max_abs_err << ")";
    verdict.ok = false;
    verdict.reason = message.str();
  }
  return verdict;
}

Verdict check_attention(const AttentionDesc& desc, std::span<const float> got,
                        std::span<const double> ref, double tau) {
  const size_t want = static_cast<size_t>(desc.heads) * static_cast<size_t>(desc.seq_len) *
                      static_cast<size_t>(desc.head_dim);
  if (got.size() != want || ref.size() != want) {
    std::ostringstream message;
    message << "check_attention needs heads*seq_len*head_dim=" << want
            << " elements in each of got and ref, got " << got.size() << " and " << ref.size();
    throw Error(message.str());
  }
  if (!(tau > 0.0)) {
    std::ostringstream message;
    message << "check_attention needs a positive tolerance, got " << tau;
    throw Error(message.str());
  }
  Verdict verdict{true, 0.0, 0.0, 0, ""};
  for (size_t i = 0; i < want; ++i) {
    const double value = static_cast<double>(got[i]);
    if (!std::isfinite(value)) {
      verdict.ok = false;
      verdict.worst_index = static_cast<int64_t>(i);
      verdict.reason = "non-finite at " + std::to_string(i);
      return verdict;
    }
    const double err = std::fabs(value - ref[i]);
    if (err > verdict.max_abs_err) {
      verdict.max_abs_err = err;
      verdict.worst_index = static_cast<int64_t>(i);
    }
  }
  verdict.max_ratio = verdict.max_abs_err / tau;
  if (!(verdict.max_abs_err <= tau)) {
    const size_t at = static_cast<size_t>(verdict.worst_index);
    std::ostringstream message;
    message << "max abs error " << verdict.max_abs_err << " exceeds tau " << tau << " at " << at
            << ": got " << static_cast<double>(got[at]) << ", reference " << ref[at];
    verdict.ok = false;
    verdict.reason = message.str();
  }
  return verdict;
}

}  // namespace kf
