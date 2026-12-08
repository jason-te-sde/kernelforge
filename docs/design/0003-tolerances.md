# 0003: Tolerances and input scaling

Status: accepted. The GEMM bound and the attention tolerance are decided here; the MoE tolerance
is decided with that operator.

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
  include K larger than every candidate `kc`, so a kc-blocking bug is still visible.
- The MoE tolerance comes with that operator and is recorded here when it exists.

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
