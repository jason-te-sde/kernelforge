# Cost model

The cost model predicts the run time of a GEMM schedule from three things: the traffic the
schedule moves, the ceilings measured on this machine, and the measured efficiency of its
micro-kernel. It is used by the cost-model search to rank thousands of schedules without running
them. It is a ranking tool, not a simulator: its job is to put fast schedules near the top.

## Inputs

- `results/hardware/m2.json`: the measured compute peak and the read bandwidth of L1, L2 and DRAM,
  at 1, 4 and 8 threads (`kf hw`). Other thread counts are interpolated linearly.
- `results/hardware/microkernel.json`: the GFLOP/s of every valid (mr, nr) register tile with
  k-unroll 1, 2, 4 and 8 and packed or unpacked A and B, on one thread with kc = 256 and all data
  in L1 (`kf-microkernel`, a release build). The efficiency of a configuration is that rate over
  the one-thread compute peak.

## Prediction

For a schedule with T threads:

```
t_compute = flops / (peak(T) * efficiency * c_compute)
t_dram    = dram_bytes / (bw_dram(T) * c_bandwidth)
t_l2      = (l2_bytes + pack_bytes) / (bw_l2(T) * c_bandwidth)
seconds   = imbalance * max(t_compute, t_dram, t_l2)
```

The label of the prediction is whichever term is largest. The coefficients start at 1, which
trusts the measured ceilings, and are refit by the search (below).

## Traffic

`kernelforge.model.traffic_gemm` mirrors the generated loop nest.

- **Tasks.** There is one task per thread. The partition (`rows`, `cols`, `tiles2d`) gives each task
  a block of C whose sides are rounded up to whole micro-tiles. When there are more threads than
  tile rows, some tasks are empty. `imbalance` is the largest task's FLOPs over the mean over all
  T tasks, so empty tasks make it larger than 1.
- **Block sizes** are the ones the generator uses: `mc` and `nc` rounded down to a multiple of
  `mr` and `nr`, at least one tile.
- **DRAM traffic** is decided per operand. A block of A is indexed by the `ic` and `pc` loops, so
  the `jc` loop revisits it. If the A blocks touched between two visits fit in a task's share of
  L2 (75% of L2 divided by min(T, 4) tasks), A is read from DRAM once; otherwise once per trip of
  `jc`. B is the same with `ic` as the revisiting loop. C is revisited by `pc`: it is written once
  if its working set fits, else it is written and read back on every trip, `2 * trips - 1`
  transfers. The loop order decides which blocks lie between two visits.
- **L2 traffic** is `4 * Mt * Nt * K * (1/nr + 1/mr)` bytes per task (the micro-kernel streams its
  A and B panels from L2) plus `8 * Mt * Nt * ceil(K/kc)` for the C tile loads and stores.
- **Packing** costs `2 * block bytes` per pack execution (read and write). A is packed inside the
  inner-most of the `ic` and `pc` loops, B inside the inner-most of `jc` and `pc`, so the
  execution count is the product of the trips of every loop at or outside that one. Every task
  packs its own blocks (rule R7), so the cost of redundant packing is in the model.
- **Epilogue.** A bias adds one FLOP per element and a bias row read; GELU adds 21 FLOPs per element
  in all. An epilogue that is not fused with the micro-kernel adds `2 * C` of DRAM traffic for the
  extra pass.
- `compulsory_bytes` is every input read once and every output written once, the lower bound a
  roofline reports next to the traffic the schedule actually moves.

## What the model ignores

`prefetch`, `prefetch_distance` and `inner_order` change neither bytes nor FLOPs in this model
(rule R15): schedules that differ only in them predict the same time, and the search breaks the tie
by schedule hash. The same holds for any later parameter that changes neither bytes nor FLOPs.
The model also ignores TLB effects, DRAM page behaviour, write-allocate traffic and frequency
changes under load. Its blind spots are exactly where the 10% random trials and the refit help.

## Refit

Every 10 trials the search fits the two coefficients to its own measured trials (rule R13):
`scipy.optimize.minimize`, L-BFGS-B, from (log c_compute, log c_bandwidth) = (0, 0), each bounded
to [log 0.1, log 10], minimising the sum of squared differences of the logarithms of measured and
predicted seconds. With fewer than three observations the answer is the default (1, 1). It is
deterministic, so a logged run replays to the same proposals.

## Reading the numbers

`kf analyze` reports, for every run, the Spearman correlation and the top-10 overlap between
predicted and measured times, for the frozen model and for the refit one. A refit on a run's own
trials is in-sample, so its correlation is an upper bound on how well it ranks unseen schedules.

## Attention

`kernelforge.model.traffic_attention` mirrors the two attention kernels.

- **Fused.** FLOPs are `4 h L^2 d`, halved under a causal mask, and `exp_count` is `h L^2`, halved
  likewise. The imbalance comes from the partition: each (head, q block) unit weighs the score
  entries of the key blocks it visits (a block on the causal diagonal counts whole), the units are
  assigned to tasks exactly as the generated kernel assigns them, and the imbalance is the busiest
  task over the mean over all T tasks. DRAM traffic is Q and O once, and K and V once per head if
  `2 L d 4` bytes fit a task's share of L2 (the GEMM rule), else once per q block, `ceil(L/br)`
  times. The L2 and packing terms count the K and V rows each q block reads and packs.
- **Unfused.** Two GEMMs per head, modelled by `gemm_traffic` for FLOPs, L2, packing and imbalance
  (the products are computed in full even under a causal mask, so their FLOPs are not halved).
  DRAM traffic is Q, K, V and O once per head plus `2 L^2 4` bytes for the score matrix, written by
  the first product and read by the second. `exp_count` is `h L^2`, halved under a causal mask
  (the softmax pass skips masked scores).
- **Exponentials.** `t_compute` gains `exp_count * exp_ns / T`, where `exp_ns` is the measured time
  of one exp (`exp_libm` or `exp_neon_poly`, single thread, array in L1) from the `exp` entry of
  `results/hardware/microkernel.json`. The unfused kind always uses libm. The entry is written by
  `kf exp-throughput` (the `--exp` mode of `kf-microkernel`), which is a measurement and belongs in
  a quiet window; until it exists, predicting an attention schedule raises an error naming the
  missing key rather than assuming a number.
- **Ignored,** as in GEMM (rule R15): `kv_prefetch`, `k_unroll` beyond the efficiency lookup, and
  anything else that changes neither bytes nor FLOPs. The fused efficiency is the micro-kernel
  table row for the schedule's `mr`, `nr` and `k_unroll` with A unpacked and B packed.

## MoE

`kernelforge.model.traffic_moe` mirrors the MoE kernel. It needs the routing: how many `(token,
slot)` entries each expert receives (`expert_counts`, summing to `T k`). They come from the fp64
reference routing of the seeded inputs, read from `kf-ref-dump`'s `topk_idx.npy` by
`kernelforge.evaluator.routing.moe_expert_counts` and cached, so the model prices the routing the
kernels are timed on. A MoE prediction without counts raises an error.

- **Products.** For each expert with `c > 0` entries, `gemm_traffic` of a one-task schedule with
  the blocking of the schedule (packed A and B, loop order `ic_jc_pc`) on `(M, N, K) = (c, d_ff,
  d)` and `(c, d, d_ff)`: FLOPs, DRAM, L2 and packing. An expert with no entries reads no
  weights.
- **Around them.** Gating reads X once, `T d 4` bytes. Every entry's result goes through the slot
  buffer, written and read back, `2 T k d 4` bytes. Without `fuse_gelu`, H makes a round trip,
  `2 T k d_ff 4` bytes more; without `fuse_combine`, Y does, `2 T k d 4` bytes more. FLOPs add
  gating (`2 T d E`) and the GELU (`T k d_ff` times the GELU cost used for the GEMM epilogue).
  The gather of X rows, the routing arrays, the logits of an unfused gating and the write of y are
  small against the weights and are not modelled; nor is the smaller L2 share a task has when
  several run at once.
- **Imbalance.** Each product is a phase between barriers, so the time is the busiest task's FLOPs
  in the first plus in the second, over the mean per task: `by_expert` gives expert e to task
  `e mod T` and `by_tiles` gives each task a contiguous run of `(expert, m block, n block)` items,
  exactly as the kernel does. A skewed routing (one expert holding half of the entries) costs
  `by_expert` a factor of about 4 at 8 threads, which `by_tiles` avoids.
- **Efficiency.** The micro-kernel table row for `mr`, `nr`, `k_unroll` with both operands packed.
  There are no exponentials in the time (as for the GEMM epilogue).
- **Ignored,** as in GEMM (rule R15): `fuse_gating` and anything else that changes neither bytes
  nor FLOPs.
