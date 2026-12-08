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

Verdict check_moe(const MoeDesc& desc, std::span<const float> got_y,
                  std::span<const int32_t> got_idx, std::span<const float> got_w,
                  const MoeReference& ref, double tau, double w_tau) {
  const size_t rows = static_cast<size_t>(desc.tokens);
  const size_t top_k = static_cast<size_t>(desc.top_k);
  const size_t y_count = rows * static_cast<size_t>(desc.d_model);
  const size_t k_count = rows * top_k;
  if (got_y.size() != y_count || ref.y.size() != y_count || got_idx.size() != k_count ||
      ref.topk_idx.size() != k_count || got_w.size() != k_count || ref.topk_w.size() != k_count) {
    std::ostringstream message;
    message << "check_moe needs tokens*d_model=" << y_count
            << " output and tokens*top_k=" << k_count << " routing elements, got y " << got_y.size()
            << "/" << ref.y.size() << ", idx " << got_idx.size() << "/" << ref.topk_idx.size()
            << ", w " << got_w.size() << "/" << ref.topk_w.size();
    throw Error(message.str());
  }
  if (!(tau > 0.0) || !(w_tau > 0.0)) {
    std::ostringstream message;
    message << "check_moe needs positive tolerances, got tau " << tau << " and w_tau " << w_tau;
    throw Error(message.str());
  }
  Verdict verdict{true, 0.0, 0.0, 0, ""};
  const auto fail = [&](int64_t index, const std::string& reason) {
    verdict.ok = false;
    verdict.worst_index = index;
    verdict.reason = reason;
    return verdict;
  };
  for (size_t i = 0; i < k_count; ++i) {
    if (!std::isfinite(static_cast<double>(got_w[i]))) {
      return fail(static_cast<int64_t>(i), "non-finite weight at " + std::to_string(i));
    }
  }
  for (size_t i = 0; i < y_count; ++i) {
    if (!std::isfinite(static_cast<double>(got_y[i]))) {
      return fail(static_cast<int64_t>(i), "non-finite at " + std::to_string(i));
    }
  }
  for (size_t t = 0; t < rows; ++t) {
    bool same = true;
    for (size_t s = 0; s < top_k; ++s)
      same = same && got_idx[t * top_k + s] == ref.topk_idx[t * top_k + s];
    if (same) continue;
    std::ostringstream message;
    message << "topk_idx differs at token " << t << ": got [";
    for (size_t s = 0; s < top_k; ++s) message << (s == 0 ? "" : ", ") << got_idx[t * top_k + s];
    message << "], reference [";
    for (size_t s = 0; s < top_k; ++s)
      message << (s == 0 ? "" : ", ") << ref.topk_idx[t * top_k + s];
    message << "]";
    return fail(static_cast<int64_t>(t * top_k), message.str());
  }
  size_t worst_weight = 0;
  for (size_t i = 0; i < k_count; ++i) {
    const double err = std::fabs(static_cast<double>(got_w[i]) - ref.topk_w[i]);
    if (err > verdict.max_w_err) {
      verdict.max_w_err = err;
      worst_weight = i;
    }
  }
  if (!(verdict.max_w_err <= w_tau)) {
    std::ostringstream message;
    message << "weight at token " << worst_weight / top_k << " slot " << worst_weight % top_k
            << " is " << static_cast<double>(got_w[worst_weight]) << ", reference "
            << ref.topk_w[worst_weight] << " (tolerance " << w_tau << ")";
    return fail(static_cast<int64_t>(worst_weight), message.str());
  }
  for (size_t i = 0; i < y_count; ++i) {
    const double err = std::fabs(static_cast<double>(got_y[i]) - ref.y[i]);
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
            << ": got " << static_cast<double>(got_y[at]) << ", reference " << ref.y[at];
    verdict.ok = false;
    verdict.reason = message.str();
  }
  return verdict;
}

}  // namespace kf
