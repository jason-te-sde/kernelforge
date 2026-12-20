# Related work

kernelforge is a small experiment in an established direction: generate many implementations of a
kernel and let measurement, a cost model or a language model decide which to try next. None of the
ideas here is new. This page lists the closest prior work and says how this repository's setting
differs; it makes no claim of novelty. The bibliographic details below were checked against each
paper's arXiv or publisher page on 2026-12-18.

## Search and cost models over schedule spaces

- **TVM** [1] is a compiler that applies graph-level and operator-level optimizations to deep
  learning models for low-power CPUs, mobile and server GPUs and an FPGA-based accelerator, and
  explores low-level code optimizations with a learned cost model.
- **AutoTVM** [2] learns statistical cost models from measured programs and uses them to guide the
  search over a very large number of implementations of a tensor operator, transferring the model
  across workloads. The `cost` search
  here follows the same loop on a much smaller scale: predict, measure the most promising schedule,
  refit.
- **Ansor** [3] samples programs from a hierarchical representation of the search space, which
  covers more optimization combinations than earlier search strategies, and fine-tunes them with
  evolutionary search and a learned cost model, on Intel CPUs, ARM CPUs and NVIDIA GPUs.
- **MetaSchedule** [4] expresses search spaces as probabilistic programs and searches them with a
  learning-driven framework; in TVM it succeeded Ansor.
- **The Halide autoscheduler** of Adams et al. [5] runs a tree search guided by a cost model that
  combines derived features with a learned part trained on large numbers of random programs and
  schedules.

These systems compile whole models for many back-ends and train their cost models on large
measurement sets. kernelforge has one hand-written generator per kernel family, a small frozen
parameter space, and an analytic cost model (traffic, measured ceilings and micro-kernel
efficiency, `docs/cost-model.md`) with two coefficients that each run refits on its own trials.

## Language models that write or optimize kernels

- **KernelBench** [6] asks language models to write GPU kernels for PyTorch workloads and scores
  them on correctness and on speedup over PyTorch.
- **AlphaEvolve** [7] is an evolutionary coding agent: language models propose code changes and
  automated evaluators score them.
- **Autocomp** [8] drives an LLM search with correctness and performance feedback on tensor
  accelerators (Gemmini, AWS Trainium) and an NVIDIA L40S GPU. In its fifth arXiv version the GPU
  comparison includes TVM MetaSchedule as the learned-cost-model baseline, so it compares an LLM
  search with an autotuner directly.
- **KernelCraft** [9] is a benchmark for LLM agents that write low-level kernels for three emerging
  accelerators with new instruction sets, through a tool-calling feedback loop.
- **MobileKernelBench** [10] evaluates LLM-written kernels for the CPU backend of the MNN inference
  framework on mobile devices, and introduces MoKA, a multi-agent system for the task. It is the
  closest of these papers in hardware class.
- **A survey** [11] covers LLM-based and agentic approaches to kernel generation, with the datasets
  and benchmarks used to evaluate them.

## Where kernelforge sits

- **Hardware.** One Apple M2 CPU (a fanless MacBook Air), NEON intrinsics, fp32. Most of the LLM
  work above targets GPUs or accelerators; MobileKernelBench is the exception. CPU autotuning itself
  is not new: TVM and Ansor target ARM CPUs.
- **What the agent proposes.** The agent writes no code. It proposes a point in the frozen GEMM
  schedule space (`results/space/gemm.json`), the same space random and cost-model search draw
  from, and the same generator turns every proposal into C++. This gives up the open-ended code
  generation of KernelBench or AlphaEvolve in exchange for a comparison in which all three methods
  share the space, the validation and the measurement.
- **What is compared.** Trials to within 5% of the best kernel known, for random search, cost-model
  search and three LLM agents, under a rule committed before the first run (`docs/search.md`). The
  outcome and its caveats are in `docs/agent.md`: GEMM only, three runs per model, one machine, and
  no significance claim.
- **What it does not do.** It is not compared against TVM, Ansor, MetaSchedule or the Halide
  autoscheduler; its random and cost-model baselines are this repository's own, simpler
  implementations.

## References

1. Tianqi Chen et al. "TVM: An Automated End-to-End Optimizing Compiler for Deep Learning." OSDI
   2018. [usenix.org](https://www.usenix.org/conference/osdi18/presentation/chen),
   [arXiv:1802.04799](https://arxiv.org/abs/1802.04799).
2. Tianqi Chen et al. "Learning to Optimize Tensor Programs." NeurIPS 2018.
   [arXiv:1805.08166](https://arxiv.org/abs/1805.08166).
3. Lianmin Zheng et al. "Ansor: Generating High-Performance Tensor Programs for Deep Learning." OSDI
   2020. [arXiv:2006.06762](https://arxiv.org/abs/2006.06762).
4. Junru Shao et al. "Tensor Program Optimization with Probabilistic Programs." NeurIPS 2022.
   [arXiv:2205.13603](https://arxiv.org/abs/2205.13603).
5. Andrew Adams et al. "Learning to Optimize Halide with Tree Search and Random Programs." ACM
   Transactions on Graphics 38(4), SIGGRAPH 2019.
   [doi:10.1145/3306346.3322967](https://doi.org/10.1145/3306346.3322967).
6. Anne Ouyang et al. "KernelBench: Can LLMs Write Efficient GPU Kernels?" 2025.
   [arXiv:2502.10517](https://arxiv.org/abs/2502.10517).
7. Alexander Novikov et al. "AlphaEvolve: A coding agent for scientific and algorithmic discovery."
   2025. [arXiv:2506.13131](https://arxiv.org/abs/2506.13131).
8. Charles Hong et al. "Autocomp: A Powerful and Portable Code Optimizer for Tensor Accelerators."
   2025 (v5). [arXiv:2505.18574](https://arxiv.org/abs/2505.18574).
9. Jiayi Nie et al. "KernelCraft: Benchmarking for Agentic Close-to-Metal Kernel Generation on
   Emerging Hardware." 2026. [arXiv:2603.08721](https://arxiv.org/abs/2603.08721).
10. Xingze Zou et al. "MobileKernelBench: Can LLMs Write Efficient Kernels for Mobile Devices?"
    2026. [arXiv:2603.11935](https://arxiv.org/abs/2603.11935).
11. Yang Yu et al. "Towards Automated Kernel Generation in the Era of LLMs." IJCAI 2026.
    [arXiv:2601.15727](https://arxiv.org/abs/2601.15727).
