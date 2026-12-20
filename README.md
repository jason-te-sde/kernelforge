# kernelforge

A kernel generator and autotuner for the Apple M2 CPU: it turns a schedule (tiling, loop order,
packing, fusion, threads) into one C++20 translation unit of NEON intrinsics, checks the kernel
against an fp64 reference before timing it, and places every measurement on a roofline measured on
the same machine. It covers GEMM (with a bias + GELU epilogue), fused attention and a
mixture-of-experts layer, and compares three ways of searching the schedule space: random search,
a cost model, and LLM agents.

## What is here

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

## Results

Every figure is the median of three window medians (`results/headline/settled.json`); each window
times every kernel in three interleaved rounds of at least 30 calls. 8 threads, fp32.

| Problem | Best kernel (ms) | PyTorch, 8 threads (ms) | PyTorch op |
| --- | --- | --- | --- |
| GEMM 2048x2048x2048 | <!-- results:headline/settled.json#entries.gemm-e0ac2b47be16.value_ns round=2 scale=1e-6 -->39.92<!-- /results --> | <!-- results:headline/settled.json#baselines.gemm-2048x2048x2048-none-t8.variants.mm.value_ns round=2 scale=1e-6 -->17.78<!-- /results --> | `torch.mm` |
| GEMM + bias + GELU, 512x4096x1024 | <!-- results:headline/settled.json#entries.gemm_mlp-0f089d8bc971.value_ns round=2 scale=1e-6 -->15.02<!-- /results --> | <!-- results:headline/settled.json#baselines.gemm-512x4096x1024-bias_gelu-t8.variants.addmm_gelu.value_ns round=2 scale=1e-6 -->6.95<!-- /results --> | `torch.addmm` + GELU |
| Attention, 8 heads, L 2048, d 64 | <!-- results:headline/settled.json#entries.attention-738846ec72c7.value_ns round=2 scale=1e-6 -->27.38<!-- /results --> | <!-- results:headline/settled.json#baselines.attention-h8-l2048-d64-noncausal-t8.variants.sdpa.value_ns round=2 scale=1e-6 -->14.68<!-- /results --> | `scaled_dot_product_attention` |
| MoE, 1024 tokens, 8 experts, top 2 | <!-- results:headline/settled.json#entries.moe-abd43fb1b14e.value_ns round=2 scale=1e-6 -->51.04<!-- /results --> | <!-- results:headline/settled.json#baselines.moe-t1024-d1024-f2048-e8-k2-none-t8.variants.moe_forward.value_ns round=2 scale=1e-6 -->34.70<!-- /results --> | our PyTorch loop over experts |

PyTorch is faster on every problem (for MoE, our own PyTorch loop over the experts), and we say
so:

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

![roofline](docs/img/roofline.svg)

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

## Reproduce

A quick check that needs no model key and times nothing: it builds `kf-bench`, compiles a fixed set
of generated kernels of every kind and the exported best kernels in `generated/`, and validates them
against the fp64 reference on small shapes.

<!-- readme-commands:quick -->
```bash
uv sync --locked
cmake --preset release
cmake --build --preset release --target kf-bench
uv run --locked kf reproduce --quick
```
<!-- /readme-commands -->

`kf reproduce --full` validates and times every shape of the experiments (hours), and
`kf reproduce --replay` re-measures the committed agent proposals; its output says "re-measured
recorded proposals". `kf report --out <dir>` renders the tables and figures from the committed
results.

## Baselines

`kernelforge.baseline.torch_moe` is the MoE layer in PyTorch operators: a loop over the experts
with `index_select` and `index_add_`. PyTorch CPU has no fused MoE operator, so this is our own
implementation and not an optimised library operator; it is the comparison point for the MoE
kernel.

## Scope

fp32, forward only, arm64 only, one machine. No GPU, no AMX (NEON only), no split-K. The agent
comparison covers GEMM only: the attention and MoE agent runs did not fit the model budget. DRAM
traffic on the roofline is modeled, not counted. The full list is in `docs/design/0008-scope.md`.

## Related work

kernelforge is a small experiment in an established direction: schedule search with cost models
(TVM, AutoTVM, Ansor, MetaSchedule, the Halide autoscheduler) and language models that write or
optimize kernels (KernelBench, AlphaEvolve, Autocomp, KernelCraft, MobileKernelBench).
`docs/related-work.md` cites them and says how this repository's setting differs.

## License

MIT, see `LICENSE`.
