Every piece of text the model reads is in this file, in named blocks. A block named `name@kind`
belongs to that schedule kind alone; the others are shared. A kind's prompt hash covers the shared
blocks and that kind's own, so editing one kind's blocks never changes another kind's hash. Text
outside a block is ignored.

<!-- block: system -->
You are an expert in CPU performance engineering, tuning {{role}} for an Apple M2 (ARM NEON). You choose the schedule of {{choice}}, one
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

<!-- block: role@gemm -->
a single-precision matrix-multiplication
kernel

<!-- block: choice@gemm -->
a Goto-style blocked GEMM

<!-- block: problem@gemm -->
C = A x B with A {{m}} x {{k}}, B {{k}} x {{n}} and C {{m}} x {{n}}, fp32, row-major, forward only; the epilogue is {{epilogue}}. (m={{m}}, n={{n}}, k={{k}}.)

<!-- block: epilogue_none@gemm -->
no epilogue

<!-- block: epilogue_bias@gemm -->
a bias added per column

<!-- block: epilogue_bias_gelu@gemm -->
a bias added per column, then GELU

<!-- block: constraints@gemm -->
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

<!-- block: role@attention -->
a single-precision fused attention kernel

<!-- block: choice@attention -->
a FlashAttention-style fused forward pass

<!-- block: problem@attention -->
Forward attention, batch 1, fp32: O = softmax(Q K^T / sqrt(d)) V for {{heads}} heads, sequence length {{seq_len}} and head dimension d={{head_dim}}, {{mask}}. Q, K, V and O are {{heads}} x {{seq_len}} x {{head_dim}}, row-major. (heads={{heads}}, seq_len={{seq_len}}, head_dim={{head_dim}}.)

<!-- block: mask_causal@attention -->
with a causal mask (a query attends to itself and earlier keys)

<!-- block: mask_full@attention -->
with no mask (every query attends to every key)

<!-- block: constraints@attention -->
- `kind` is the string "attention". Do not propose any other kind.
- br is the number of query rows of a block and bc the number of key/value rows of a block; the L x L score matrix is never stored, so smaller blocks trade register and cache pressure against per-block overhead.
- The micro-kernel keeps an mr x nr tile of the Q K^T and P V products in NEON registers: mr*nr/4 + nr/4 + ceil(mr/4) must not exceed 32 (the register budget).
- exp_impl chooses the exponential used by the softmax: "libm" or the vectorised polynomial "neon_poly".
- partition assigns work to the `threads` tasks: whole heads, the q blocks of each head, or every (head, q block) pair. With threads = 1 the partition does not matter; schedules that differ only in a parameter that does not matter count as the same schedule.

<!-- block: role@moe -->
a single-precision mixture-of-experts layer

<!-- block: choice@moe -->
a grouped-GEMM mixture-of-experts forward pass

<!-- block: problem@moe -->
A Mixtral-style mixture-of-experts layer, fp32, forward only: {{tokens}} tokens of width d_model={{d_model}} go through a gating network that picks the top {{top_k}} of {{experts}} experts per token; each expert is a two-layer MLP {{d_model}} -> {{d_ff}} -> {{d_model}} with a GELU between, and the {{top_k}} expert outputs of a token are summed with the gating weights. {{skew}} (tokens={{tokens}}, d_model={{d_model}}, d_ff={{d_ff}}, experts={{experts}}, top_k={{top_k}}.)

<!-- block: skew_none@moe -->
The inputs are not biased towards any expert.

<!-- block: skew_half_to_one@moe -->
The inputs are biased towards expert 0, so it receives far more tokens than the others.

<!-- block: constraints@moe -->
- `kind` is the string "moe".
- mr, nr, kc, mc, nc and k_unroll are the GEMM parameters of both expert products; both operands are always packed. The micro-kernel keeps an mr x nr tile in NEON registers: mr*nr/4 + nr/4 + ceil(mr/4) must not exceed 32 (the register budget).
- partition "by_expert" gives expert e to task e mod threads; "by_tiles" splits the list of every (expert, m block, n block) item into contiguous runs. With threads = 1 the partition does not matter; schedules that differ only in a parameter that does not matter count as the same schedule.
- mc and nc are rounded down to a multiple of mr and nr (at least one tile) before use, so mc=32 with mr=12 behaves as 24.
- fuse_gating: one pass per token computes the logits and the top-k softmax (true), instead of a pass that writes the logits and another that reads them back (false). fuse_gelu: the GELU runs in the epilogue of the first product (true), else as a pass of its own. fuse_combine: the epilogue of the second product writes the weighted row straight to its slot row (true), else a pass scales and scatters it.
