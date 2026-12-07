#ifndef KF_ABI_H
#define KF_ABI_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define KF_ABI_VERSION 1u
typedef struct kf_pool kf_pool;
typedef void (*kf_task_fn)(void* ctx, int64_t task_index);
typedef struct kf_pool_api {
  int (*workers)(const kf_pool* pool);
  /* Runs fn(ctx, i) for every i in [0, num_tasks); returns when all are done. */
  void (*parallel_for)(kf_pool* pool, int64_t num_tasks, kf_task_fn fn, void* ctx);
} kf_pool_api;
typedef enum kf_op { KF_OP_GEMM = 1, KF_OP_ATTENTION = 2, KF_OP_MOE = 3 } kf_op;
typedef enum kf_epilogue { KF_EPI_NONE = 0, KF_EPI_BIAS = 1, KF_EPI_BIAS_GELU = 2 } kf_epilogue;
typedef struct kf_gemm_args {
  int64_t m, n, k; kf_epilogue epilogue;
  const float* a; const float* b; const float* bias; float* c; /* row-major, bias may be NULL */
} kf_gemm_args;
typedef struct kf_attention_args {
  int64_t heads, seq_len, head_dim; int32_t causal;
  const float* q; const float* k; const float* v; float* o; /* [heads][seq_len][head_dim] */
} kf_attention_args;
typedef struct kf_moe_args {
  int64_t tokens, d_model, d_ff, experts, top_k;
  const float* x;         /* [tokens][d_model] */
  const float* w_gate;    /* [d_model][experts] */
  const float* gate_bias; /* [experts], may be NULL */
  const float* w1;        /* [experts][d_model][d_ff] */
  const float* w2;        /* [experts][d_ff][d_model] */
  float* y;               /* [tokens][d_model] */
  int32_t* topk_idx;      /* [tokens][top_k] */
  float* topk_w;          /* [tokens][top_k] */
} kf_moe_args;
typedef struct kf_args {
  kf_op op;
  union { kf_gemm_args gemm; kf_attention_args attention; kf_moe_args moe; } u;
  void* workspace; int64_t workspace_bytes;
} kf_args;
typedef struct kf_kernel_info {
  uint32_t abi_version; kf_op op; char schedule_hash[65]; char generator_version[16];
} kf_kernel_info;
/* Generated libraries export exactly these three symbols. 0 = success. */
int kf_kernel_v1(const kf_args* args, kf_pool* pool, const kf_pool_api* api);
const kf_kernel_info* kf_kernel_info_v1(void);
int64_t kf_workspace_bytes_v1(const kf_args* args); /* workspace pointer fields may be NULL here */
#ifdef __cplusplus
}
#endif
#endif
