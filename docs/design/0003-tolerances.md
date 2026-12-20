# 0003: Tolerances and input scaling

Status: accepted. The GEMM bound, the attention tolerance and the MoE tolerance are decided here.

## Context

Every kernel the search produces is checked against a double-precision reference before its speed
counts. The kernels sum in fp32 in many different orders (k unrolling, kc blocking, vector lanes,
fused multiply-add), so no two correct kernels agree bit for bit. The check has to accept every
correct summation order and still reject a kernel that drops a k step, skips an edge tile or
applies the wrong GELU constant.

## Decision

### The bound

For C = A B with inner dimension K, let `u = 2^-24` (the unit roundoff of fp32) and
`gamma_K = K u / (1 - K u)`. Any fp32 summation of the K products, in any order and with any use of
fused multiply-add, satisfies

    |computed_ij - exact_ij| <= gamma_K * (|A||B|)_ij

(Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., section 3.5, eq. (3.13)). The
validator allows twice that, as slack for the epilogue and for the rounding of the final store:

| epilogue | bound for element (i, j) |
| --- | --- |
| none, bias | `2 gamma_K absprod_ij + 1e-7 (1 + abs(ref_ij))`, the bias adding one rounding |
| bias_gelu | `1.2 * 2 gamma_K absprod_ij + 4e-6 (1 + abs(ref_ij))` |

For bias_gelu, `abs(GELU') <= 1.2`, so the GEMM error reaches the output scaled by at most 1.2. The
`4e-6` term covers the vector GELU, whose measured error against the double formula is below
`2e-6` (the tanh is `1 - 2 / (exp(2y) + 1)` with a polynomial exp good to 4 ulp).

`absprod = |A||B|` comes from `gemm_abs_product` and the reference `ref` from `gemm_reference`,
both computed in double. `check_gemm` fails on the first element that is not finite (`non-finite
at <i>`, which is also what a kernel that never wrote its output looks like when the buffer starts
as NaN) and on any element with `!(err <= bound)`.

### Input scaling (rule R4)

Inputs come from the in-house seeded generator, not from a standard-library distribution, so they
are identical on every compiler: A ~ N(0, 1) on stream 1, B ~ N(0, 1/K) on stream 2 (standard
deviation `1/sqrt(K)`) and bias ~ N(0, 1) on stream 3. With this scaling the entries of C have
standard deviation about 1 at every K. Two things follow:

- GELU is not saturated, so an error in the epilogue changes the output by an amount the bound
  can see. Unscaled inputs would push C to `sqrt(K)` and make GELU a clamp.
- The bound is tight relative to the output: `absprod` is of order 1, so a dropped k step (an
  error of one term, about `1/sqrt(K)`) is far above `gamma_K`.

`kf-ref-dump` writes these inputs and the references to `.npy` files, and the Python tests read
them back; Python never regenerates inputs.

## Consequences

- A correct kernel is never rejected for its summation order: the bound covers every order.
- The bound grows with K, so it is loosest for the longest reductions. The validation shapes
  reach K = 300, below the largest candidate `kc` (512), so they do not exercise every kc block;
  the target shape (K = 2048 or 1024) in `kf-bench` is what catches a kc-blocking bug.
- The MoE tolerance is below.

# Attention

## The check

The attention kernels are checked against the fp64 reference of `attention_reference` (a two-pass
softmax per head, accumulated in double) by the largest absolute difference:

    max_ij |O_ij - ref_ij| <= tau_att        (results/tolerances.json, key attention_tau)

The first non-finite output fails with `non-finite at <i>`, so a kernel that never writes a row
(the workspace and the output start as NaN) cannot pass. The verdict's `max_ratio` is the error
over tau. Inputs are Q, K, V ~ N(0, 1), one seeded stream each (rule R4): with `d = 64` the scores
`q.k / sqrt(d)` have unit variance and the outputs are weighted means of values of unit variance,
so absolute and relative errors are the same order and one absolute bound is meaningful. Unlike
GEMM there is no forward-error bound to derive: the fp32 error depends on the softmax, whose
condition number depends on the inputs, so tau is calibrated on the kernels rather than
derived from K.

## Calibration (spec 8.2)

`kf calibrate attention` compiles and validates, under the machine lock and without timing, every
`(br, bc)` in {16, 64} x {16, 128} with `exp_impl = libm`, `mr = nr = 8`, `k_unroll = 2` and one
thread, on the three validation shapes `(h, L) = (1, 1), (2, 17), (3, 130)` and the primary shape
`(8, 2048)`, with `d = 64`, each without and with the causal mask, for the input seeds 1, 2 and 3
(seed 1 is the one every search validates with). The same set with `exp_impl = neon_poly` is run
alongside. Every one of the 192 cases must stay under the gross check, `max_abs_err <= 1e-3`: one
above it is a wrong kernel and stops the derivation instead of raising a bound.

The largest error of a libm case is `1.0454e-6`, so

    tau_att = 4 * 1.0454413378324645e-6 = 4.181765351329858e-6

Largest error over the three seeds, libm:

| problem | br=16 bc=16 | br=16 bc=128 | br=64 bc=16 | br=64 bc=128 |
| --- | --- | --- | --- | --- |
| `h1 L1 noncausal` | 0 | 0 | 0 | 0 |
| `h1 L1 causal` | 0 | 0 | 0 | 0 |
| `h2 L17 noncausal` | 7.95e-07 | 7.95e-07 | 7.95e-07 | 7.95e-07 |
| `h2 L17 causal` | 4.31e-07 | 4.31e-07 | 4.31e-07 | 4.31e-07 |
| `h3 L130 noncausal` | 5.45e-07 | 5.56e-07 | 5.45e-07 | 5.56e-07 |
| `h3 L130 causal` | 6.40e-07 | 6.72e-07 | 6.40e-07 | 6.72e-07 |
| `h8 L2048 noncausal` | 2.63e-07 | 2.85e-07 | 2.63e-07 | 2.85e-07 |
| `h8 L2048 causal` | 9.86e-07 | 1.05e-06 | 9.86e-07 | 1.05e-06 |

The errors hardly move with the block sizes, and the largest ones are on causal rows with few
visible keys, whose outputs are averages of few unit-variance values and so reach magnitudes of
4 to 5: there one fp32 ulp is already `4.8e-7`. The tolerance therefore sits at about nine ulps of
the largest outputs, which is what a correct kernel can be expected to stay inside whatever order
it sums in. The `neon_poly` cases, whose exponential is good to 4.8e-7 relative, give the same
largest error (1.0454e-6) and none exceeds tau: the polynomial is not an excuse for a looser
bound, and either exponential passes.

## What it must still catch (spec 8.4)

Each of the two attention flaws is far above tau on the shape `(h, L) = (3, 130)` with the
smallest blocks (`br = bc = 16`), validated with the same seed:

| flaw | needs | max abs error | times tau |
| --- | --- | --- | --- |
| `softmax_no_rescale` | a running maximum that moves (more than one key block) | 1.04 | 2.5e5 |
| `causal_off_by_one` | a causal problem | 2.87 | 6.9e5 |

`tests/py/test_codegen_attention.py` compiles each flawed kernel and requires `incorrect`, and
requires the same libraries to pass where the flaw has no effect (the causal flaw on a problem with
no mask). The calibration repeats this measurement, so a change to either flaw or to tau shows up
in the report.

## Consequences

- tau is absolute and was measured with `d = 64`, unit-variance inputs and `L <= 2048`. A different
  head dimension, input scaling or a much longer sequence needs `kf calibrate attention` again
  before its numbers are trusted: the L = 4096 supplementary problem is only checked against the
  same tau and reports its error.
- A kernel that is wrong by less than tau cannot be told from a correct one. At 4.2e-6 that is a
  relative error well below anything a missing term or a wrong mask produces.
- The kernels' own `kf-bench` check and the PyTorch check of the reference (float64, 1e-12) are
  independent: the second one validates the oracle, the first one the kernels against it.

# MoE

## The check

`check_moe` compares the kernel's outputs with the fp64 reference of `moe_reference` (per token:
gating logits, the top k with ties to the lower index, a softmax over the k chosen logits, and
`sum_s w_s W2_e GELU(W1_e x)` with the tanh GELU, all in double, summed in slot order). In this order:

1. any non-finite `y` or weight fails (`non-finite at <i>`), so an element the kernel never wrote
   (outputs and workspace start as NaN) cannot pass;
2. `topk_idx` must equal the reference exactly; the reason names the first token that differs;
3. every top-k weight within `w_tau_moe` of the reference (`moe_w_tau`; the largest error is
   reported as `max_w_err`);
4. `max |y - ref_y| <= tau_moe` (`results/tolerances.json`, key `moe_tau`).

The output bound is absolute, as for attention: the two layers' errors depend on the gate weights
and on GELU, so there is no closed-form `gamma_K` to carry through, and tau is calibrated on the
kernels.

## Inputs (rule R4) and the margin guard

X ~ N(0, 1), W_gate ~ N(0, 1/d), W1 ~ N(0, 1/d) and W2 ~ N(0, 1/d_ff) (standard deviations
`1/sqrt(d)` and `1/sqrt(d_ff)`), one seeded stream each, so the logits, the hidden activations and
the outputs are O(1): GELU is not saturated and an error in any stage reaches `y`. The gate bias is
zero for `skew = none` and `[0.75, 0, ..., 0]` for `half_to_one`.

Routing must match exactly, and `check_moe` compares the chosen experts slot by slot, so the
inputs must not put any two neighbouring logits among a token's k + 1 largest within the rounding
error of fp32 against fp64: a near-tie between the k-th and (k+1)-th decides which experts are
chosen, and one between two chosen experts decides their order. The generator computes each token's
logits in double and, when any of those k gaps is below `1e-3` (a superset of spec 8.2's rule for
the k-th and (k+1)-th), draws a fresh row of X (stream `16 + n` for the n-th redraw), up to 100
times per token, after which it fails naming the token (`make_moe_inputs`; the margin is a
parameter only so the tests can force redraws). With the primary problem and seed 1 it redraws no
row for the unskewed problem and four for the skewed one. The generator has a version
(`kMoeInputsVersion`, `kernelforge.evaluator.routing.INPUTS_VERSION`) that is part of the name of
every cache file whose content depends on the inputs (the fp64 reference and the routing counts);
this guard made it 2. Exactly equal logits are the job of `TopkTest.TiesGoToLowerIndex`: the
seeded inputs never produce them.

The whole gating pass is fp32, like every other path (spec section 2): the logits are one fused
multiply-add per term in increasing k, and the top-k softmax is `exp` and a sum in float. The margin guard exists because fp32 and fp64
rounding differ. The plan's fixed weight tolerance of `1e-6` ignored that an fp32 dot product over
d = 1024 terms is off by about that much and moves a softmax weight by a similar amount (the first
fp32 run on the primary problem gave 0.551407 against 0.551406 at one token), so it was a defect.
The weight tolerance is calibrated instead, the way tau_moe is, and the kernel gets no precision the
fp32 PyTorch baseline lacks.

## Calibration (spec 8.2)

`kf calibrate moe` compiles and validates, under the machine lock and without timing, the sixteen
schedules `mr x nr` in {8 x 8, 4 x 16} x `partition` in {`by_expert`, `by_tiles`} x fusion (every
flag on, or every one off) x `threads` in {1, 4}, with `kc = 64`, `mc = 32`, `nc = 256`,
`k_unroll = 2`, on the three validation shapes `(T, d, d_ff) = (1, 13, 19), (7, 18, 41), (129, 67,
300)` and the primary shape `(1024, 1024, 2048)`, each with `skew = none` and `half_to_one`, for the
input seeds 1, 2 and 3 (seed 1 is the one every search validates with). All 384 cases pass the
routing check (exact) and stay under the gross check, `1e-3`, for both the output error and the
weight error: one above it is a wrong kernel and stops the derivation instead of raising a bound.

The largest output error is `4.9423e-06` and the largest weight error `1.6446e-06`, so

    tau_moe   = 4 * 4.942335883995064e-06  = 1.9769343535980255e-05
    w_tau_moe = 4 * 1.6446496010624756e-06 = 6.578598404249902e-06

The validation shapes are irregular, as spec 8.3 asks: one token, d and d_ff off the register tile
(13/19, 18/41, 67/300) and a d_ff above the smallest nc (256), so partial tiles, the scalar tails
of the helpers and experts that span several n blocks are all reached.

Largest error over the three seeds and the sixteen schedules (the two register tiles agree to the
digits shown, and the errors do not depend on the partition, the fusion or the thread count: the
kernels are bit-identical across them):

| problem | y, 8 x 8 | y, 4 x 16 | weight, 8 x 8 | weight, 4 x 16 |
| --- | --- | --- | --- | --- |
| `moe-t1-d13-f19-e8-k2-none` | 9.96e-08 | 9.96e-08 | 3.76e-08 | 3.76e-08 |
| `moe-t1-d13-f19-e8-k2-half_to_one` | 1.09e-07 | 1.09e-07 | 3.76e-08 | 3.76e-08 |
| `moe-t7-d18-f41-e8-k2-none` | 3.53e-07 | 3.53e-07 | 6.33e-08 | 6.33e-08 |
| `moe-t7-d18-f41-e8-k2-half_to_one` | 3.53e-07 | 3.53e-07 | 5.42e-08 | 5.42e-08 |
| `moe-t129-d67-f300-e8-k2-none` | 7.42e-07 | 7.42e-07 | 2.29e-07 | 2.29e-07 |
| `moe-t129-d67-f300-e8-k2-half_to_one` | 1.08e-06 | 1.08e-06 | 3.34e-07 | 3.34e-07 |
| `moe-t1024-d1024-f2048-e8-k2-none` | 4.02e-06 | 4.02e-06 | 1.23e-06 | 1.23e-06 |
| `moe-t1024-d1024-f2048-e8-k2-half_to_one` | 4.94e-06 | 4.94e-06 | 1.64e-06 | 1.64e-06 |

The errors grow with d, as an fp32 sum of d terms does.

## What it must still catch (spec 8.4)

On `(T, d, d_ff) = (129, 67, 300)` with the skew, one 8 x 8 schedule, seed 1:

| flaw | max abs error | times tau |
| --- | --- | --- |
| `moe_drop_overflow_tokens` | 2.32 | 1.2e5 |
| `gelu_wrong_constant` | 0.143 | 7.2e3 |
| `pack_b_stride_slip` | 0.962 | 4.9e4 |

`topk_unstable_tie` changes nothing on inputs without equal logits, so validation cannot see it;
`TopkTest.TiesGoToLowerIndex` built with the flaw does. `tests/py/test_codegen_moe.py` compiles
each of the others and requires `incorrect`.

## Consequences

- tau is absolute and was measured with `d <= 1024`, `d_ff <= 2048`, unit-variance inputs and
  eight experts with `k = 2`. Another scale or shape needs `kf calibrate moe` again.
- A kernel wrong by less than `2e-5` cannot be told from a correct one; a dropped token or a wrong
  GELU constant is three to five orders of magnitude above it.
- The reference of the primary problem is cached (`<problem id>-seed<seed>.ref` under the
  reference cache), as for the other operators; the PyTorch check of the reference (float64,
  `1e-11`) is independent of the kernels' own check.
