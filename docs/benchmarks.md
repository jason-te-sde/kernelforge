# Benchmarks

## Hardware microbenchmarks

- `kf-peak --threads N --seconds S`: each thread runs 24 independent `vfmaq_f32` chains in an
  unrolled loop, so one iteration is 24 FMAs of 4 lanes, 8 FLOPs each. Each thread is timed over its
  own window, and the rates are summed.
- `kf-stream --kernel read|triad --bytes-per-array B --threads N --seconds S`: `B` is the size of one
  array in total, split evenly over the threads, so the working set is the same at every thread
  count.
  - `read` sums one array and counts `B` bytes per pass.
  - `triad` computes `a = b + s*c` and counts `3B` bytes per pass. Write-allocate traffic (the read
    of `a` before it is overwritten) is not counted, so the triad figure is lower than the traffic
    on the bus. Triad is recorded for reference and is not a roofline ceiling.
- Bandwidth is in GB/s with 1 GB = 1e9 bytes. Compute is in GFLOP/s with 1 GFLOP = 1e9 FLOPs.

The measurement protocol and the quiet gate are in `docs/design/0004-measurement-protocol.md`.

## MoE routing skew

The supplementary problem `moe_skew` adds 0.75 to the gate logit of expert 0 (`gate_bias = [0.75,
0, ..., 0]`), so that about half of the tokens use that expert. Realised on the primary shape
(T = 1024, E = 8, k = 2) with the search seed 1, from the fp64 reference routing:

| problem | tokens with expert 0 among their two | entries per expert (expert 0 first) |
| --- | --- | --- |
| `moe` (`skew = none`) | 27.3% | 280, 259, 243, 279, 237, 252, 240, 258 |
| `moe_skew` (`skew = half_to_one`) | 51.2% | 524, 227, 212, 247, 198, 215, 200, 225 |

Both come from `kf-ref-dump`, whose output also feeds the cost model (`expert_counts`).

