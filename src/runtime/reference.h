#ifndef KF_RUNTIME_REFERENCE_H
#define KF_RUNTIME_REFERENCE_H

#include <cstdint>
#include <span>

#include "kf/abi.h"

namespace kf {

struct GemmDesc {
  int64_t m, n, k;
  kf_epilogue epi;
};

// C = epilogue(A * B), computed in double: a is m x k and b is k x n, both row-major float, and
// `bias` (length n) is read unless epi is KF_EPI_NONE. The epilogue is C + bias for KF_EPI_BIAS and
// the tanh GELU of that for KF_EPI_BIAS_GELU. `c` has m*n elements. Throws kf::Error, naming the
// input, when a size is not positive, `c` has the wrong size or a needed bias is missing.
void gemm_reference(const GemmDesc& desc, const float* a, const float* b, const float* bias,
                    std::span<double> c);

struct AttentionDesc {
  int64_t heads, seq_len, head_dim;
  bool causal;
};

// O = softmax(Q K^T / sqrt(d)) V per head, computed in double with a two-pass softmax: q, k and v
// are [heads][seq_len][head_dim] row-major floats and `o` has the same number of elements. Under
// a causal mask, row i sees columns 0..i. Throws kf::Error, naming the input, when a size is not
// positive or `o` has the wrong size.
void attention_reference(const AttentionDesc& desc, const float* q, const float* k, const float* v,
                         std::span<double> o);

// out_ij = sum_k |a_ik| |b_kj|, the quantity the rounding-error bound of the product scales with.
void gemm_abs_product(const GemmDesc& desc, const float* a, const float* b, std::span<double> out);

}  // namespace kf

#endif  // KF_RUNTIME_REFERENCE_H
