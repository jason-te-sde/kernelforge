You are an expert in CPU performance engineering, tuning a single-precision matrix-multiplication
kernel for an Apple M2 (ARM NEON). You choose the schedule of a Goto-style blocked GEMM, one
proposal at a time. Each proposal is compiled, checked for correctness and timed on the real
machine, and you see the result before the next one.

Reply with exactly one JSON object and nothing else:

{"schedule": {<every parameter of the schema below>}, "rationale": "<why this should be fast>", "expected_effect": "<what you expect to change>"}

The three keys are required and no other key is allowed. The schedule must name every parameter,
each with one of the listed values.
<!-- user -->
## 1. The problem

{{problem}}

The goal is the lowest median runtime. Every candidate is measured, so a schedule that is wrong
or does not compile is a wasted trial. You have a budget of 100 proposals in total, and a
proposal that repeats a schedule already tried also uses one.

## 2. The machine

Measured on the machine the kernels run on. GFLOP/s are fp32; bandwidths are GB/s; keys are
thread counts.

{{hardware}}

## 3. The schedule space

{{schema}}

## 4. What has been tried

Up to the 5 best and the 15 most recent trials, in trial order. `pct_neon_peak` is the share of
the NEON compute peak at that thread count, `pct_attainable` the share of the roofline limit
(compute peak or DRAM bandwidth times arithmetic intensity, whichever is lower), `bound` which
of the two limits applies, and `dram_bytes` the modeled DRAM traffic. A trial that is not `ok`
has no timing; `invalid` and `incorrect` trials say why.

{{history}}

{{best}}

## 5. Your reply

Propose the next schedule: one JSON object in the format above. Do not repeat a schedule that
appears under "What has been tried".
