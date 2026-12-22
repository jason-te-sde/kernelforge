# Results

What the measurements show, in more detail than the README. Every measured number on this page sits
in a results span, and `scripts/check-readme-numbers.sh` checks it against the committed result files,
as it does the README's. How the numbers were taken is in [benchmarks.md](benchmarks.md).

## What was built and measured

- **A generator over a frozen schedule space.** A pydantic-validated schedule becomes a C++20 NEON
  source; clang builds it into a shared library with a fixed C ABI (`include/kf/abi.h`). The spaces
  are frozen and hashed before any experiment (`results/space/`).
- **Validation before timing.** `kf-bench` runs every kernel on the target shape and three ragged
  shapes against an fp64 reference with derived tolerances, and only then times it. Nine
  deliberately broken kernels (`docs/validation.md`) are all caught, and in every headline window
  the nine kernels the plan marks as best gave byte-identical output on three repeated runs.
- **A measured roofline and a cost model.** Ceilings come from microbenchmarks on this machine
  (`results/hardware/m2.json`); the cost model ranks schedules from modeled traffic, those ceilings
  and a measured micro-kernel table. On the GEMM random-search runs its Spearman correlation with
  measured time ranges from
  <!-- results:search/gemm-2048x2048x2048-none/summary.json#runs.random-gemm-s3.spearman_frozen round=2 -->0.70<!-- /results -->
  to
  <!-- results:search/gemm-2048x2048x2048-none/summary.json#runs.random-gemm-s8.spearman_frozen round=2 -->0.90<!-- /results -->;
  on the cost-model runs, whose schedules the model itself picked as fastest, from
  <!-- results:search/gemm-2048x2048x2048-none/summary.json#runs.cost-gemm-s3.spearman_frozen round=2 -->0.08<!-- /results -->
  to
  <!-- results:search/gemm-2048x2048x2048-none/summary.json#runs.cost-gemm-s6.spearman_frozen round=2 -->0.34<!-- /results -->
  (`results/search/gemm-2048x2048x2048-none/summary.json`, `docs/cost-model.md`).
- **A pre-registered search comparison.** Random search, cost-model search and three LLM agents
  propose schedules in the same space; the question, the metric and the verdict rule were committed
  before the first run (`docs/search.md`).
- **PyTorch custom ops** over the best kernels and a Transformer block that runs them
  (`docs/torch-ops.md`).
- **A measurement protocol** with a quiet-load gate, measurement windows, a machine record on every
  measurement, and a final re-measurement of the best kernels in three windows on three days
  (`docs/benchmarks.md`).

## Against PyTorch

Every figure is the median of three window medians (`results/headline/settled.json`); each window
times every kernel in three interleaved rounds of at least 30 calls. 8 threads, fp32. The table of
best kernels against PyTorch is in the [README](../README.md#results).

PyTorch is faster on every problem (for MoE, against our own PyTorch loop over the experts):

- **GEMM.** The best kernel reaches
  <!-- results:headline/settled.json#entries.gemm-e0ac2b47be16.gflops round=0 -->430<!-- /results -->
  GFLOP/s against a measured NEON peak of
  <!-- results:hardware/m2.json#peak_gflops.8 round=0 -->550<!-- /results -->
  GFLOP/s. `torch.mm` calls Accelerate, whose sgemm can use Apple's matrix coprocessor (AMX), which
  NEON code cannot reach; that was not measured here, but `torch.mm` takes
  <!-- results:headline/settled.json#baselines.gemm-2048x2048x2048-none-t1.variants.mm.value_ns round=2 scale=1e-6 -->17.85<!-- /results -->
  ms on one thread, about the same as on eight.
- **Attention.** Fusion pays here: the fused kernel takes
  <!-- results:headline/settled.json#entries.attention-738846ec72c7.value_ns round=2 scale=1e-6 -->27.38<!-- /results -->
  ms against
  <!-- results:headline/settled.json#entries.attention-593d326accc5.value_ns round=2 scale=1e-6 -->48.64<!-- /results -->
  ms for our best unfused one, and it beats PyTorch's unfused matmul-softmax-matmul
  (<!-- results:headline/settled.json#baselines.attention-h8-l2048-d64-noncausal-t8.variants.naive.value_ns round=2 scale=1e-6 -->32.19<!-- /results -->
  ms), but not its fused `scaled_dot_product_attention`.
- **GEMM + bias + GELU.** Fusing the epilogue shows no measurable gain: the best unfused kernel
  takes
  <!-- results:headline/settled.json#entries.gemm_mlp-0f089d8bc971.value_ns round=2 scale=1e-6 -->15.02<!-- /results -->
  ms and the best fused one
  <!-- results:headline/settled.json#entries.gemm_mlp-721749e8feb9.value_ns round=2 scale=1e-6 -->15.27<!-- /results -->
  ms, a difference within the spread between windows.
- **Transformer block.** With the custom ops, a dense block runs at
  <!-- results:e2e/block.json#blocks.dense.speedup round=2 -->0.52<!-- /results -->x
  and a MoE block at
  <!-- results:e2e/block.json#blocks.moe.speedup round=2 -->0.57<!-- /results -->x
  the speed of the same blocks in plain PyTorch (`results/e2e/block.json`; the comparison carries
  the harness differences listed in `docs/torch-ops.md`).

## The search comparison

On the GEMM space, each method had 100 trials per run: random search and cost-model search 10 runs
each, and three agents (Kimi K3.1 Pro, DeepSeek V4 Pro, Qwen3.8-Max, hosted open models) 3 runs
each. The pre-registered metric is the number of trials a run needs to get within <!-- not-a-result -->5%<!-- /not-a-result --> of the best
kernel known, and the rule says an agent helped if its median beats both other methods' medians and
at least two of its runs beat the random median (`docs/search.md`).

**By that rule, Kimi and DeepSeek helped and Qwen did not** (`docs/agent.md` lists every run).
Every Kimi and DeepSeek run reached the line within a hundred trials; none of the twenty random and
cost-model runs did. Applying the rule with the re-measured values gives the same verdict, but that
is not an independent check: only the top five schedules of each method were re-measured, and every
agent run that reaches the line under that reading does so on a schedule that was not re-measured,
at its search value, against a line that re-measuring the best kernel raised.

**What it does not show is that the agents find faster kernels.** The random and cost-model runs
measured their trials back to back for hours, on a machine that slows down under sustained load;
the agent runs waited for the model between trials, under a lower load average. Re-measured side
by side in the three headline windows, the best schedule random search found takes
<!-- results:headline/settled.json#entries.gemm-7a66d0e243c4.value_ns round=2 scale=1e-6 -->40.47<!-- /results -->
ms against
<!-- results:headline/settled.json#entries.gemm-e0ac2b47be16.value_ns round=2 scale=1e-6 -->39.92<!-- /results -->
ms for the best one overall, an agent's; during the search they had been timed at
<!-- results:headline/settled.json#entries.gemm-7a66d0e243c4.search_ns round=2 scale=1e-6 -->55.70<!-- /results -->
and
<!-- results:headline/settled.json#entries.gemm-e0ac2b47be16.search_ns round=2 scale=1e-6 -->36.12<!-- /results -->
ms. The agents reached the <!-- not-a-result -->5%<!-- /not-a-result --> line in fewer trials under the measurements the search took; the
trial counts do not separate the methods by the speed of what they found (`docs/benchmarks.md`,
"Search conditions").

## How the numbers were measured

- Every measurement records the machine's load, and only measurements taken with less than the
  calibrated amount of other CPU load count (`docs/design/0004-measurement-protocol.md`).
- The best kernels and the top five of each method were re-measured in three windows on three
  different days, with the order and settings fixed before the first window
  (`results/headline/plan.json`). The settled value of a kernel is the median of its three window
  medians.
- The measurement machine is a fanless MacBook Air. It slows down under sustained load without
  reporting a thermal warning, and one window ran while the Mac was in use; both are described,
  with their effect on the numbers, in `docs/benchmarks.md`.
