# 0003: GEMM tolerances and input scaling

Status: accepted. The attention and MoE tolerances are decided with those operators.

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
- The attention and MoE tolerances come with those operators and are recorded in their own
  decisions.
