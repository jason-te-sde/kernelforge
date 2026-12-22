# kernelforge

[![CI](https://github.com/jason-te-sde/kernelforge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jason-te-sde/kernelforge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

kernelforge generates and autotunes NEON kernels for the Apple M2 CPU. It turns a schedule (tiling,
loop order, packing, fusion, threads) into one C++20 source file, validates the kernel against an
fp64 reference before timing it, and searches the schedule space with random search, a cost model
or an LLM agent.

It covers GEMM (with a bias and GELU epilogue), fused attention and a mixture-of-experts layer, and
exposes the best kernels as PyTorch custom ops.

## Features

- A code generator from a validated schedule to C++20 NEON intrinsics behind a fixed C ABI
  (`include/kf/abi.h`).
- Frozen, hashed schedule spaces for each operator.
- Validation on the target shape and three ragged shapes against an fp64 reference, with derived
  tolerances. Nine deliberately broken kernels are all caught.
- A roofline from microbenchmarks on the same machine, and a cost model that ranks schedules from
  modeled memory traffic.
- Random, cost-model and LLM-agent search, compared under a rule fixed before the first run.
- PyTorch custom ops and a Transformer block built on them.
- A measurement protocol with a quiet-load gate and a final re-measurement of the best kernels in
  three windows on three days.

## Quick start

This builds `kf-bench`, compiles generated kernels of every kind and the exported best kernels in
`generated/`, and validates them on small shapes. It needs no model key and times nothing.

<!-- readme-commands:quick -->
```bash
uv sync --locked
cmake --preset release
cmake --build --preset release --target kf-bench
uv run --locked kf reproduce --quick
```
<!-- /readme-commands -->

`kf reproduce --full` validates and times every shape of the experiments, which takes hours.
`kf reproduce --replay` re-measures the committed agent proposals. `kf report --out <dir>` renders
the tables and figures from the committed results.

## Results

Best kernels against PyTorch on an Apple M2, fp32, 8 threads. Each figure is the median of three
measurement windows on different days (`results/headline/settled.json`).

| Problem | Best kernel (ms) | PyTorch, 8 threads (ms) | PyTorch op |
| --- | --- | --- | --- |
| GEMM 2048x2048x2048 | <!-- results:headline/settled.json#entries.gemm-e0ac2b47be16.value_ns round=2 scale=1e-6 -->39.92<!-- /results --> | <!-- results:headline/settled.json#baselines.gemm-2048x2048x2048-none-t8.variants.mm.value_ns round=2 scale=1e-6 -->17.78<!-- /results --> | `torch.mm` |
| GEMM + bias + GELU, 512x4096x1024 | <!-- results:headline/settled.json#entries.gemm_mlp-0f089d8bc971.value_ns round=2 scale=1e-6 -->15.02<!-- /results --> | <!-- results:headline/settled.json#baselines.gemm-512x4096x1024-bias_gelu-t8.variants.addmm_gelu.value_ns round=2 scale=1e-6 -->6.95<!-- /results --> | `torch.addmm` + GELU |
| Attention, 8 heads, L 2048, d 64 | <!-- results:headline/settled.json#entries.attention-738846ec72c7.value_ns round=2 scale=1e-6 -->27.38<!-- /results --> | <!-- results:headline/settled.json#baselines.attention-h8-l2048-d64-noncausal-t8.variants.sdpa.value_ns round=2 scale=1e-6 -->14.68<!-- /results --> | `scaled_dot_product_attention` |
| MoE, 1024 tokens, 8 experts, top 2 | <!-- results:headline/settled.json#entries.moe-abd43fb1b14e.value_ns round=2 scale=1e-6 -->51.04<!-- /results --> | <!-- results:headline/settled.json#baselines.moe-t1024-d1024-f2048-e8-k2-none-t8.variants.moe_forward.value_ns round=2 scale=1e-6 -->34.70<!-- /results --> | our PyTorch loop over experts |

PyTorch is faster on every problem. PyTorch has no fused MoE operator, so the MoE baseline is our own
loop over the experts. The best GEMM kernel reaches
<!-- results:headline/settled.json#entries.gemm-e0ac2b47be16.gflops round=0 -->430<!-- /results -->
GFLOP/s of a measured NEON peak of
<!-- results:hardware/m2.json#peak_gflops.8 round=0 -->550<!-- /results -->
GFLOP/s.

On GEMM, two of three agents (Kimi K3.1 Pro and DeepSeek V4 Pro) met the pre-registered rule: they
reached within <!-- not-a-result -->5%<!-- /not-a-result --> of the best known kernel in fewer trials than random and cost-model search.
Their kernels were no faster. Re-measured side by side under the same load, the best kernel from
random search matches the best agent kernel:
<!-- results:headline/settled.json#entries.gemm-7a66d0e243c4.value_ns round=2 scale=1e-6 -->40.47<!-- /results -->
ms against
<!-- results:headline/settled.json#entries.gemm-e0ac2b47be16.value_ns round=2 scale=1e-6 -->39.92<!-- /results -->
ms.

![roofline](docs/img/roofline.svg)

[docs/results.md](docs/results.md) has the per-problem findings and the full search comparison.
[docs/benchmarks.md](docs/benchmarks.md) has the measurement protocol.

## Documentation

- [Architecture](docs/architecture.md): one trial end to end, the modules and the kernel ABI.
- [Results](docs/results.md): what the measurements show.
- [Benchmarks](docs/benchmarks.md): hardware ceilings, timing, quiet gate and measurement windows.
- [Search](docs/search.md) and [agent runs](docs/agent.md): the pre-registered comparison and every
  run.
- [Cost model](docs/cost-model.md), [validation](docs/validation.md),
  [PyTorch ops](docs/torch-ops.md), [testing](docs/testing.md).
- [Design records](docs/design) and [related work](docs/related-work.md).

## Limitations

- fp32, forward pass only, arm64 only, measured on one machine.
- NEON only: no GPU, no AMX, no split-K.
- The agent comparison covers GEMM only.
- DRAM traffic on the roofline is modeled, not counted.

The full scope is in [ADR 0008](docs/design/0008-scope.md).

## License

MIT. See [LICENSE](LICENSE).
