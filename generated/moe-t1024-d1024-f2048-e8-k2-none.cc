// kernelforge best-known kernel
// problem: moe (moe-t1024-d1024-f2048-e8-k2-none)
// schedule_hash: abd43fb1b14e5b627afba00089f24c75839e18f113e8d56a4e0556555c95bd75
// schedule: {"fuse_combine":false,"fuse_gating":true,"fuse_gelu":true,"k_unroll":1,"kc":64,"kind":"moe","mc":256,"mr":4,"nc":512,"nr":16,"partition":"by_expert","threads":8}

// Emitted by kernelforge for the MoE schedule
// abd43fb1b14e5b627afba00089f24c75839e18f113e8d56a4e0556555c95bd75.
//
// Schedule:
//   mr=4 nr=16 k_unroll=1 kc=64 mc=256 nc=512
//   threads=8 partition=by_expert
//   fuse_gating=true fuse_gelu=true fuse_combine=false

#include <algorithm>
#include <cstdint>

#pragma GCC visibility push(default)
#include "kf/abi.h"
#pragma GCC visibility pop

#include "kf/kernels/edge.h"
#include "kf/kernels/gemm_micro.h"
#include "kf/kernels/moe.h"
#include "kf/kernels/pack.h"
#include "kf/kernels/topk.h"

namespace {

namespace k = kf::k;

constexpr int kMr = 4;
constexpr int kNr = 16;
constexpr int kKu = 1;
constexpr int64_t kKc = 64;
constexpr int64_t kMc = 256;
constexpr int64_t kNc = 512;
constexpr int64_t kThreads = 8;

constexpr int64_t kAlign = 128;
constexpr int64_t kFloat = static_cast<int64_t>(sizeof(float));
constexpr int64_t kInt32 = static_cast<int64_t>(sizeof(int32_t));
constexpr int64_t kInt64 = static_cast<int64_t>(sizeof(int64_t));

constexpr int64_t ceil_div(int64_t x, int64_t y) { return (x + y - 1) / y; }
constexpr int64_t round_up(int64_t x, int64_t y) { return ceil_div(x, y) * y; }

// Each task packs into its own slice of the workspace: its A block, its B block and, with
// the combine fused, the block of C it is accumulating.
constexpr int64_t kABytes = round_up(round_up(kMc, kMr) * kKc * kFloat, kAlign);
constexpr int64_t kBBytes = round_up(kKc * round_up(kNc, kNr) * kFloat, kAlign);
constexpr int64_t kTaskBytes = kABytes + kBBytes;

const kf_kernel_info kInfo = {
    KF_ABI_VERSION,
    KF_OP_MOE,
    "abd43fb1b14e5b627afba00089f24c75839e18f113e8d56a4e0556555c95bd75",
    "1",
};

struct Layout {
  int64_t* offsets;  // [experts + 1]: expert e owns rows offsets[e] .. offsets[e + 1]
  int32_t* perm;     // [tokens * top_k]: the entry token * top_k + slot of each row
  float* xg;         // [tokens * top_k][d_model]: the rows of x grouped by expert
  float* h;          // [tokens * top_k][d_ff]: H = GELU(X W1)
  float* yb;         // [tokens * top_k][d_model]: Y = H W2, grouped
  float* slot;       // [tokens * top_k][d_model]: row token * top_k + slot
  float* scratch;    // kThreads slices of kTaskBytes
  int64_t bytes;     // the workspace the layout needs, alignment slack included
};

// The next section of the workspace: `bytes` long, rounded up to a multiple of kAlign.
template <class T>
T* take(uintptr_t& at, int64_t bytes) noexcept {
  T* section = reinterpret_cast<T*>(at);
  at += static_cast<uintptr_t>(round_up(bytes, kAlign));
  return section;
}

// Lays the workspace sections out from `base`. The addresses are computed as integers so
// that a size query can pass base = 0.
Layout layout(const kf_moe_args& m, uintptr_t base) noexcept {
  const int64_t entries = m.tokens * m.top_k;
  const uintptr_t start = (base + kAlign - 1) & ~(static_cast<uintptr_t>(kAlign) - 1);
  uintptr_t at = start;
  Layout l{};
  l.offsets = take<int64_t>(at, (m.experts + 1) * kInt64);
  l.perm = take<int32_t>(at, entries * kInt32);
  l.xg = take<float>(at, entries * m.d_model * kFloat);
  l.h = take<float>(at, entries * m.d_ff * kFloat);
  l.yb = take<float>(at, entries * m.d_model * kFloat);
  l.slot = take<float>(at, entries * m.d_model * kFloat);
  l.scratch = take<float>(at, kThreads * kTaskBytes);
  l.bytes = static_cast<int64_t>(at - start) + kAlign;
  return l;
}

struct Job {
  const kf_moe_args* m;
  Layout l;
};

// The part of [0, n) that task t takes when n items are split into kThreads runs.
struct Range {
  int64_t first, last;
};

Range chunk_of(int64_t n, int64_t t) noexcept {
  const int64_t chunk = ceil_div(n, kThreads);
  return {std::min(n, t * chunk), std::min(n, (t + 1) * chunk)};
}

// Phase 1, fused: one pass computes a token's logits and its top-k softmax.
template <int K>
void gate_task(void* ctx, int64_t t) noexcept {
  const Job& job = *static_cast<const Job*>(ctx);
  const kf_moe_args& m = *job.m;
  const Range tokens = chunk_of(m.tokens, t);
  float logits[k::kMaxExperts];
  for (int64_t i = tokens.first; i < tokens.last; ++i) {
    k::gate_logits(m.x + i * m.d_model, m.w_gate, m.gate_bias, m.d_model, m.experts, logits);
    k::topk_softmax<K>(logits, m.experts, m.topk_idx + i * K, m.topk_w + i * K);
  }
}

// Phase 2: group the (token, slot) entries by expert. The entries an expert has no room for
// (none, unless a flaw sets a capacity) leave their slot rows zero.
void route_task(void* ctx, int64_t) noexcept {
  const Job& job = *static_cast<const Job*>(ctx);
  const kf_moe_args& m = *job.m;
  k::route(m.topk_idx, m.tokens, m.top_k, m.experts,
           k::route_capacity(m.tokens, m.top_k, m.experts), job.l.offsets, job.l.perm);
  const int64_t kept = job.l.offsets[m.experts];
  k::clear_rows(job.l.slot, m.d_model, job.l.perm + kept, m.tokens * m.top_k - kept);
}

// Phase 3a: copy the rows of x into expert order.
void gather_task(void* ctx, int64_t t) noexcept {
  const Job& job = *static_cast<const Job*>(ctx);
  const kf_moe_args& m = *job.m;
  const Range rows = chunk_of(job.l.offsets[m.experts], t);
  for (int64_t r = rows.first; r < rows.last; ++r) {
    const float* source = m.x + (job.l.perm[r] / m.top_k) * m.d_model;
    std::copy(source, source + m.d_model, job.l.xg + r * m.d_model);
  }
}

// An item: the rows row0 .. row0 + mc of expert e's A and C, and the columns col0 ..
// col0 + nc of C. Its K loop runs inside one task.
struct Item {
  int64_t e, row0, col0, mc, nc;
};

// Calls f for every item of a product with `n` output columns that task t owns.
template <class F>
void for_each_item(const int64_t* offsets, int64_t experts, int64_t n, int64_t t, F&& f) noexcept {
  for (int64_t e = t; e < experts; e += kThreads) {
    const int64_t count = offsets[e + 1] - offsets[e];
    for (int64_t ic = 0; ic < count; ic += kMc) {
      for (int64_t jc = 0; jc < n; jc += kNc) {
        f(Item{e, offsets[e] + ic, jc, std::min(kMc, count - ic), std::min(kNc, n - jc)});
      }
    }
  }
}

// One grouped product: C_e = A_e B_e for every expert. Rows offsets[e] .. offsets[e + 1] of A
// and C belong to expert e, and B_e is the kdim x n matrix at b + e * b_stride.
struct Product {
  const Job* job;
  const float* a;  // [rows][kdim]
  int64_t kdim;
  const float* b;
  int64_t b_stride;
  int64_t n;
  float* c;  // [rows][n]
  // Whether to apply GELU to each finished tile.
  bool gelu;
};

void run_item(const Product& p, const Item& it, float* scratch) noexcept {
  float* a_blk = scratch;
  float* b_blk = scratch + kABytes / kFloat;
  const float* b = p.b + it.e * p.b_stride;
  float* c = p.c + it.row0 * p.n + it.col0;
  const int64_t ldc = p.n;
  for (int64_t pc = 0; pc < p.kdim; pc += kKc) {
    const int64_t kc = std::min(kKc, p.kdim - pc);
    const bool first = pc == 0;
    const bool last = pc + kc == p.kdim;
    k::pack_b<kNr>(kc, it.nc, b + pc * p.n + it.col0, p.n, b_blk);
    k::pack_a<kMr>(it.mc, kc, p.a + it.row0 * p.kdim + pc, p.kdim, a_blk);
    for (int64_t jr = 0; jr < it.nc; jr += kNr) {
      for (int64_t ir = 0; ir < it.mc; ir += kMr) {
        const int64_t m = std::min<int64_t>(kMr, it.mc - ir);
        const int64_t n = std::min<int64_t>(kNr, it.nc - jr);
        const float* a_panel = a_blk + (ir / kMr) * kMr * kc;
        const float* b_panel = b_blk + (jr / kNr) * kNr * kc;
        float* tile = c + ir * ldc + jr;
        if (m == kMr && n == kNr) {
          k::micro_kernel<kMr, kNr, kKu, true, true, 0>(kc, a_panel, 0, b_panel, 0, tile, ldc,
                                                        !first, 1);
        } else {
          k::micro_kernel_partial<kMr, kNr, kKu, true, true, 0>(m, n, kc, a_panel, 0, b_panel, 0,
                                                                tile, ldc, !first, 1);
        }
        if (p.gelu && last) {
          k::gelu_rows(tile, ldc, m, n);
        }
      }
    }
  }
}

void product_task(void* ctx, int64_t t) noexcept {
  const Product& p = *static_cast<const Product*>(ctx);
  const Layout& l = p.job->l;
  float* scratch = l.scratch + t * (kTaskBytes / kFloat);
  for_each_item(l.offsets, p.job->m->experts, p.n, t,
                [&](const Item& item) { run_item(p, item, scratch); });
}

// Phase 4b, unfused: scale each row of Y and write it to its slot row.
void scatter_task(void* ctx, int64_t t) noexcept {
  const Job& job = *static_cast<const Job*>(ctx);
  const kf_moe_args& m = *job.m;
  const Range rows = chunk_of(job.l.offsets[m.experts], t);
  for (int64_t r = rows.first; r < rows.last; ++r) {
    const int64_t entry = job.l.perm[r];
    k::scale_row(job.l.slot + entry * m.d_model, job.l.yb + r * m.d_model, m.topk_w[entry],
                 m.d_model);
  }
}

// Phase 5: y[t] is the sum of the token's slot rows, in slot order.
void combine_task(void* ctx, int64_t t) noexcept {
  const Job& job = *static_cast<const Job*>(ctx);
  const kf_moe_args& m = *job.m;
  const Range tokens = chunk_of(m.tokens, t);
  for (int64_t i = tokens.first; i < tokens.last; ++i) {
    k::sum_slots(m.y + i * m.d_model, job.l.slot + i * m.top_k * m.d_model, m.top_k, m.d_model);
  }
}

}  // namespace

extern "C" int kf_kernel_v1(const kf_args* args, kf_pool* pool, const kf_pool_api* api) {
  if (args == nullptr || api == nullptr || args->op != KF_OP_MOE) {
    return 1;
  }
  const kf_moe_args& m = args->u.moe;
  if (m.tokens <= 0 || m.d_model <= 0 || m.d_ff <= 0 || m.experts <= 0 ||
      m.experts > k::kMaxExperts || m.top_k <= 0 || m.top_k > m.experts) {
    return 3;
  }
  // The top-k selection is a template instance per k.
  kf_task_fn select = nullptr;
  switch (m.top_k) {
    case 1:
      select = gate_task<1>;
      break;
    case 2:
      select = gate_task<2>;
      break;
    case 3:
      select = gate_task<3>;
      break;
    case 4:
      select = gate_task<4>;
      break;
    default:
      return 3;
  }
  if (args->workspace_bytes < layout(m, 0).bytes) {
    return 2;
  }
  Job job{&m, layout(m, reinterpret_cast<uintptr_t>(args->workspace))};
  api->parallel_for(pool, kThreads, select, &job);
  api->parallel_for(pool, 1, route_task, &job);
  api->parallel_for(pool, kThreads, gather_task, &job);
  Product first{&job, job.l.xg, m.d_model, m.w1, m.d_model * m.d_ff, m.d_ff, job.l.h, true};
  api->parallel_for(pool, kThreads, product_task, &first);
  Product second{&job, job.l.h, m.d_ff, m.w2, m.d_ff * m.d_model, m.d_model, job.l.yb, false};
  api->parallel_for(pool, kThreads, product_task, &second);
  api->parallel_for(pool, kThreads, scatter_task, &job);
  api->parallel_for(pool, kThreads, combine_task, &job);
  return 0;
}

extern "C" const kf_kernel_info* kf_kernel_info_v1(void) { return &kInfo; }

extern "C" int64_t kf_workspace_bytes_v1(const kf_args* args) {
  return layout(args->u.moe, 0).bytes;
}
