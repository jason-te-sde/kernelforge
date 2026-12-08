#ifndef KF_RUNTIME_REFERENCE_H
#define KF_RUNTIME_REFERENCE_H

#include <cstdint>
#include <span>
#include <vector>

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

// How the inputs are biased towards one expert. kHalfToOne adds 0.75 to the gate logit of expert 0
// (the other biases are 0), which sends about half of the tokens to it; see docs/benchmarks.md.
enum class MoeSkew : uint8_t { kNone, kHalfToOne };

struct MoeDesc {
  int64_t tokens, d_model, d_ff, experts, top_k;
  MoeSkew skew;
};

// The fp64 result of a MoE layer: the experts chosen for each token (largest logit first, ties to
// the lower expert), their softmax weights, and the output rows.
struct MoeReference {
  std::vector<double> y;          // [tokens][d_model]
  std::vector<int32_t> topk_idx;  // [tokens][top_k]
  std::vector<double> topk_w;     // [tokens][top_k]
};

// y[t] = sum over the slots s of w[t][s] * W2_e GELU(W1_e x[t]) with e = topk_idx[t][s] and the
// tanh GELU, per token, all in double. x is [tokens][d_model], w_gate [d_model][experts],
// gate_bias [experts] (null means zeros), w1 [experts][d_model][d_ff] and w2
// [experts][d_ff][d_model], all row-major float. The slots are summed in slot order. Throws
// kf::Error, naming the input, when a size is not positive or top_k is above the experts.
MoeReference moe_reference(const MoeDesc& desc, const float* x, const float* w_gate,
                           const float* gate_bias, const float* w1, const float* w2);

// out_ij = sum_k |a_ik| |b_kj|, the quantity the rounding-error bound of the product scales with.
void gemm_abs_product(const GemmDesc& desc, const float* a, const float* b, std::span<double> out);

}  // namespace kf

#endif  // KF_RUNTIME_REFERENCE_H
