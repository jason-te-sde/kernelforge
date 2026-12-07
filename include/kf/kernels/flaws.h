#ifndef KF_KERNELS_FLAWS_H
#define KF_KERNELS_FLAWS_H

// Deliberate flaws. The build defines at most one KF_FLAW_<NAME> (configure with -DKF_FLAW=<name>,
// or compile a generated kernel with default_flags(flaw=<name>)); every flaw is a branch written
// as `#if defined(KF_FLAW_<NAME>)` in the block it breaks. A normal build compiles none of them.
// The flaw matrix (scripts/run-flaws.sh) proves that the validation notices each one.
//
//   GEMM_DROP_K_TAIL          the last partial kc block skips its final k step (emitted by the
//                             generated driver, not by a header branch: a block cannot know it is
//                             the tail)
//   GEMM_EDGE_TILE_SKIP       edge_tile returns without writing a partial tile
//   PACK_B_STRIDE_SLIP        pack_b reads row k-1 for the last k of each panel
//   PARTITION_OVERLAP         adjacent row tasks overlap by one mr panel
//   GELU_WRONG_CONSTANT       the GELU cubic constant 0.044715 becomes 0.44715
//   SOFTMAX_NO_RESCALE        the running output and sum are not rescaled when the row max grows
//   CAUSAL_OFF_BY_ONE         the causal mask allows j = i + 1
//   MOE_DROP_OVERFLOW_TOKENS  routing caps each expert and drops the rest
//   TOPK_UNSTABLE_TIE         ties go to the higher index

#if (defined(KF_FLAW_GEMM_DROP_K_TAIL) + defined(KF_FLAW_GEMM_EDGE_TILE_SKIP) +       \
     defined(KF_FLAW_PACK_B_STRIDE_SLIP) + defined(KF_FLAW_PARTITION_OVERLAP) +       \
     defined(KF_FLAW_GELU_WRONG_CONSTANT) + defined(KF_FLAW_SOFTMAX_NO_RESCALE) +     \
     defined(KF_FLAW_CAUSAL_OFF_BY_ONE) + defined(KF_FLAW_MOE_DROP_OVERFLOW_TOKENS) + \
     defined(KF_FLAW_TOPK_UNSTABLE_TIE)) > 1
#error "at most one KF_FLAW_<NAME> may be defined"
#endif

namespace kf::k {

// The name of the compiled-in flaw, or "" for a normal build.
inline constexpr const char* kActiveFlaw =
#if defined(KF_FLAW_GEMM_DROP_K_TAIL)
    "gemm_drop_k_tail";
#elif defined(KF_FLAW_GEMM_EDGE_TILE_SKIP)
    "gemm_edge_tile_skip";
#elif defined(KF_FLAW_PACK_B_STRIDE_SLIP)
    "pack_b_stride_slip";
#elif defined(KF_FLAW_PARTITION_OVERLAP)
    "partition_overlap";
#elif defined(KF_FLAW_GELU_WRONG_CONSTANT)
    "gelu_wrong_constant";
#elif defined(KF_FLAW_SOFTMAX_NO_RESCALE)
    "softmax_no_rescale";
#elif defined(KF_FLAW_CAUSAL_OFF_BY_ONE)
    "causal_off_by_one";
#elif defined(KF_FLAW_MOE_DROP_OVERFLOW_TOKENS)
    "moe_drop_overflow_tokens";
#elif defined(KF_FLAW_TOPK_UNSTABLE_TIE)
    "topk_unstable_tie";
#else
    "";
#endif

}  // namespace kf::k

#endif  // KF_KERNELS_FLAWS_H
