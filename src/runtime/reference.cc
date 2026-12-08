#include "runtime/reference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "runtime/error.h"

namespace kf {
namespace {

void check_desc(const GemmDesc& desc, size_t out_size, const char* out_name) {
  if (desc.m <= 0 || desc.n <= 0 || desc.k <= 0) {
    throw Error("gemm shape must be positive, got m=" + std::to_string(desc.m) +
                " n=" + std::to_string(desc.n) + " k=" + std::to_string(desc.k));
  }
  const size_t want = static_cast<size_t>(desc.m) * static_cast<size_t>(desc.n);
  if (out_size != want) {
    throw Error(std::string(out_name) + " has " + std::to_string(out_size) +
                " elements, but m*n is " + std::to_string(want));
  }
}

// out = A * B, or |A| * |B|, in double with the sum over k in increasing order.
template <bool Abs>
void product(const GemmDesc& desc, const float* a, const float* b, std::span<double> out) {
  const size_t n = static_cast<size_t>(desc.n);
  for (size_t i = 0; i < static_cast<size_t>(desc.m); ++i) {
    double* row = out.data() + i * n;
    for (size_t j = 0; j < n; ++j) row[j] = 0.0;
    for (size_t k = 0; k < static_cast<size_t>(desc.k); ++k) {
      double aik = static_cast<double>(a[i * static_cast<size_t>(desc.k) + k]);
      if constexpr (Abs) aik = std::fabs(aik);
      const float* brow = b + k * n;
      for (size_t j = 0; j < n; ++j) {
        const double bkj = static_cast<double>(brow[j]);
        row[j] += aik * (Abs ? std::fabs(bkj) : bkj);
      }
    }
  }
}

}  // namespace

void gemm_reference(const GemmDesc& desc, const float* a, const float* b, const float* bias,
                    std::span<double> c) {
  check_desc(desc, c.size(), "c");
  if (desc.epi != KF_EPI_NONE && bias == nullptr) {
    throw Error("bias is required for a bias epilogue but is null");
  }
  product<false>(desc, a, b, c);
  if (desc.epi == KF_EPI_NONE) return;
  const size_t n = static_cast<size_t>(desc.n);
  for (size_t i = 0; i < static_cast<size_t>(desc.m); ++i) {
    for (size_t j = 0; j < n; ++j) {
      double x = c[i * n + j] + static_cast<double>(bias[j]);
      if (desc.epi == KF_EPI_BIAS_GELU) {
        x = 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
      }
      c[i * n + j] = x;
    }
  }
}

void attention_reference(const AttentionDesc& desc, const float* q, const float* k, const float* v,
                         std::span<double> o) {
  if (desc.heads <= 0 || desc.seq_len <= 0 || desc.head_dim <= 0) {
    throw Error("attention shape must be positive, got heads=" + std::to_string(desc.heads) +
                " seq_len=" + std::to_string(desc.seq_len) +
                " head_dim=" + std::to_string(desc.head_dim));
  }
  const size_t heads = static_cast<size_t>(desc.heads);
  const size_t length = static_cast<size_t>(desc.seq_len);
  const size_t d = static_cast<size_t>(desc.head_dim);
  if (o.size() != heads * length * d) {
    throw Error("o has " + std::to_string(o.size()) + " elements, but heads*seq_len*head_dim is " +
                std::to_string(heads * length * d));
  }
  const double scale = 1.0 / std::sqrt(static_cast<double>(desc.head_dim));
  std::vector<double> p(length);
  for (size_t h = 0; h < heads; ++h) {
    const float* qh = q + h * length * d;
    const float* kh = k + h * length * d;
    const float* vh = v + h * length * d;
    double* oh = o.data() + h * length * d;
    for (size_t i = 0; i < length; ++i) {
      const size_t visible = desc.causal ? i + 1 : length;
      double max = -std::numeric_limits<double>::infinity();
      for (size_t j = 0; j < visible; ++j) {
        double dot = 0.0;
        for (size_t c = 0; c < d; ++c) {
          dot += static_cast<double>(qh[i * d + c]) * static_cast<double>(kh[j * d + c]);
        }
        p[j] = dot * scale;
        max = std::max(max, p[j]);
      }
      double sum = 0.0;
      for (size_t j = 0; j < visible; ++j) {
        p[j] = std::exp(p[j] - max);
        sum += p[j];
      }
      double* row = oh + i * d;
      for (size_t c = 0; c < d; ++c) row[c] = 0.0;
      for (size_t j = 0; j < visible; ++j) {
        for (size_t c = 0; c < d; ++c) row[c] += p[j] * static_cast<double>(vh[j * d + c]);
      }
      for (size_t c = 0; c < d; ++c) row[c] /= sum;
    }
  }
}

MoeReference moe_reference(const MoeDesc& desc, const float* x, const float* w_gate,
                           const float* gate_bias, const float* w1, const float* w2) {
  if (desc.tokens <= 0 || desc.d_model <= 0 || desc.d_ff <= 0 || desc.experts <= 0 ||
      desc.top_k <= 0) {
    throw Error("moe shape must be positive, got tokens=" + std::to_string(desc.tokens) +
                " d_model=" + std::to_string(desc.d_model) + " d_ff=" + std::to_string(desc.d_ff) +
                " experts=" + std::to_string(desc.experts) +
                " top_k=" + std::to_string(desc.top_k));
  }
  if (desc.top_k > desc.experts) {
    throw Error("moe top_k=" + std::to_string(desc.top_k) +
                " is above experts=" + std::to_string(desc.experts));
  }
  const size_t tokens = static_cast<size_t>(desc.tokens);
  const size_t d = static_cast<size_t>(desc.d_model);
  const size_t f = static_cast<size_t>(desc.d_ff);
  const size_t experts = static_cast<size_t>(desc.experts);
  const size_t top_k = static_cast<size_t>(desc.top_k);
  MoeReference out;
  out.y.assign(tokens * d, 0.0);
  out.topk_idx.assign(tokens * top_k, 0);
  out.topk_w.assign(tokens * top_k, 0.0);
  std::vector<double> logits(experts);
  std::vector<double> hidden(f);
  std::vector<double> expert_out(d);
  std::vector<bool> taken(experts);
  for (size_t t = 0; t < tokens; ++t) {
    const float* xt = x + t * d;
    for (size_t e = 0; e < experts; ++e) {
      logits[e] = gate_bias != nullptr ? static_cast<double>(gate_bias[e]) : 0.0;
    }
    for (size_t k = 0; k < d; ++k) {
      const double xk = static_cast<double>(xt[k]);
      for (size_t e = 0; e < experts; ++e) {
        logits[e] += xk * static_cast<double>(w_gate[k * experts + e]);
      }
    }
    // The k largest, ties to the lower index: a strict comparison in an ascending scan.
    std::fill(taken.begin(), taken.end(), false);
    for (size_t s = 0; s < top_k; ++s) {
      size_t best = experts;
      for (size_t e = 0; e < experts; ++e) {
        if (!taken[e] && (best == experts || logits[e] > logits[best])) best = e;
      }
      taken[best] = true;
      out.topk_idx[t * top_k + s] = static_cast<int32_t>(best);
    }
    const double top = logits[static_cast<size_t>(out.topk_idx[t * top_k])];
    double sum = 0.0;
    for (size_t s = 0; s < top_k; ++s) {
      const double e = std::exp(logits[static_cast<size_t>(out.topk_idx[t * top_k + s])] - top);
      out.topk_w[t * top_k + s] = e;
      sum += e;
    }
    for (size_t s = 0; s < top_k; ++s) out.topk_w[t * top_k + s] /= sum;

    double* yt = out.y.data() + t * d;
    for (size_t s = 0; s < top_k; ++s) {
      const size_t e = static_cast<size_t>(out.topk_idx[t * top_k + s]);
      const float* w1e = w1 + e * d * f;
      const float* w2e = w2 + e * f * d;
      std::fill(hidden.begin(), hidden.end(), 0.0);
      for (size_t k = 0; k < d; ++k) {
        const double xk = static_cast<double>(xt[k]);
        const float* row = w1e + k * f;
        for (size_t j = 0; j < f; ++j) hidden[j] += xk * static_cast<double>(row[j]);
      }
      std::fill(expert_out.begin(), expert_out.end(), 0.0);
      for (size_t j = 0; j < f; ++j) {
        const double v = hidden[j];
        const double h =
            0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        const float* row = w2e + j * d;
        for (size_t c = 0; c < d; ++c) expert_out[c] += h * static_cast<double>(row[c]);
      }
      const double weight = out.topk_w[t * top_k + s];
      for (size_t c = 0; c < d; ++c) yt[c] += weight * expert_out[c];
    }
  }
  return out;
}

void gemm_abs_product(const GemmDesc& desc, const float* a, const float* b, std::span<double> out) {
  check_desc(desc, out.size(), "out");
  product<true>(desc, a, b, out);
}

}  // namespace kf
