# kernelforge

A C++20 NEON kernel generator and autotuner for Apple M2, with Python tooling.

Work in progress: this README is a stub and will be filled in as the project lands.

## Baselines

`kernelforge.baseline.torch_moe` is the MoE layer in PyTorch operators: a loop over the experts
with `index_select` and `index_add_`. PyTorch CPU has no fused MoE operator, so this is our own
implementation and not an optimised library operator; it is the comparison point for the MoE
kernel.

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
recorded proposals".

## Related work

kernelforge is a small experiment in an established direction: schedule search with cost models
(TVM, AutoTVM, Ansor, MetaSchedule, the Halide autoscheduler) and language models that write or
optimize kernels (KernelBench, AlphaEvolve, Autocomp, KernelCraft, MobileKernelBench).
`docs/related-work.md` cites them and says how this repository's setting differs.
