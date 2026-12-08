Every piece of text the model reads is in this file, in named blocks, and the prompt hash covers
the whole file. Text outside a block is ignored.

<!-- block: system -->
You are an expert in CPU performance engineering, tuning a single-precision matrix-multiplication
kernel for an Apple M2 (ARM NEON). You choose the schedule of a Goto-style blocked GEMM, one
proposal at a time. Each proposal is compiled, checked for correctness and timed on the real
machine, and you see the result before the next one.

Reply with exactly one JSON object and nothing else:

{"schedule": {<every parameter of the schema below>}, "rationale": "<why this should be fast>", "expected_effect": "<what you expect to change>"}

The three keys are required and no other key is allowed. The schedule must name every parameter,
each with one of the listed values.

<!-- block: user -->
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

The schema of a schedule, as JSON Schema:

{{schema}}

Rules that the schema cannot express:

{{constraints}}

## 4. What has been tried

Up to the 5 best and the 15 most recent trials, in trial order. `pct_neon_peak` is the share of
the NEON compute peak at that thread count, `pct_attainable` the share of the roofline limit
(compute peak or DRAM bandwidth times arithmetic intensity, whichever is lower), `bound` which
of the two limits applies, and `dram_bytes` the modeled DRAM traffic. A trial that is not `ok`
has no timing, and only `invalid` trials carry a reason (`error`).

{{history}}

## 5. The best kernel so far

{{best}}

## 6. Your reply

Propose the next schedule: one JSON object in the format above. Do not repeat a schedule that
appears under "What has been tried".

<!-- block: problem -->
C = A x B with A {{m}} x {{k}}, B {{k}} x {{n}} and C {{m}} x {{n}}, fp32, row-major, forward only; the epilogue is {{epilogue}}. (m={{m}}, n={{n}}, k={{k}}.)

<!-- block: epilogue_none -->
no epilogue

<!-- block: epilogue_bias -->
a bias added per column

<!-- block: epilogue_bias_gelu -->
a bias added per column, then GELU

<!-- block: constraints -->
- `kind` is the string "gemm".
- The micro-kernel keeps an mr x nr tile of C in NEON registers: mr*nr/4 + nr/4 + ceil(mr/4) must not exceed 32 (the register budget).
- kc, mc and nc are the cache block sizes along k, m and n.
- outer_order lists the loops jc (n blocks), pc (k blocks) and ic (m blocks), outermost first.
- prefetch_distance counts packed k steps ahead and matters only when prefetch is not "off"; partition matters only when threads > 1; fuse_epilogue matters only when the problem has an epilogue. Schedules that differ only in parameters that do not matter count as the same schedule.

<!-- block: no_history -->
Nothing yet: this is the first proposal.

<!-- block: no_best -->
There is no measured schedule yet.

<!-- block: reask -->
That reply was rejected: {{error}}
Reply again with exactly one JSON object with the keys schedule, rationale and expected_effect.
