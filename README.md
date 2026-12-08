# kernelforge

A C++20 NEON kernel generator and autotuner for Apple M2, with Python tooling.

Work in progress: this README is a stub and will be filled in as the project lands.

## Baselines

`kernelforge.baseline.torch_moe` is the MoE layer in PyTorch operators: a loop over the experts
with `index_select` and `index_add_`. PyTorch CPU has no fused MoE operator, so this is our own
implementation and not an optimised library operator; it is the comparison point for the MoE
kernel.
