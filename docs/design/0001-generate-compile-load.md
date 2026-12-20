# 0001: Generate, compile, load

Status: accepted.

## Context

The search needs to evaluate thousands of kernel variants that differ in tile shapes, loop order,
packing, unrolling, prefetching, threads and fusion. Three ways to get a kernel for a schedule:

1. Pre-instantiate templates: a fixed set of `micro_kernel<MR, NR, ...>` instantiations compiled
   into one binary, selected at run time.
2. Let a language model write the C++ for each candidate.
3. Generate the source text of one translation unit per schedule, compile it, and load the
   library.

## Decision

Option 3. `kernelforge.codegen` turns a validated schedule into a single `.cc` file that includes
the header-only building blocks under `include/kf/kernels/`, `clang`/`g++` compiles it into a
shared library, and `kf-bench` opens it with `dlopen`.

- Option 1 multiplies instantiations with every parameter: the GEMM space has about 10^7 points,
  and loop order, packing placement and partitioning are control flow, not template arguments.
  Dispatching on them at run time puts branches in the code being measured.
- Option 2 cannot be trusted to produce a correct kernel, and the agent experiments need a
  controlled baseline: the agent proposes schedules, not code. Every kernel any method evaluates
  comes from the same generator, so differences in speed are differences in schedule.
- Option 3 costs one compile per candidate (about a second for GEMM at `-O3`), which is small next
  to timing a 2048^3 product. The emitted file is plain C++ that a reader can open.

## Consequences

- The ABI (`include/kf/abi.h`) is the only contract between harness and kernel. A library exports
  `kf_kernel_v1`, `kf_kernel_info_v1` and `kf_workspace_bytes_v1`, and receives its thread pool as
  a function table, so it needs no runtime symbol and creating a thread is detectable: a library
  with an undefined `pthread_create` is rejected (`check_forbidden_symbols`).
- Libraries are cached by the sha256 of source, compiler id and stored flags; the cache is capped
  at 2 GiB with least-recently-used eviction.
- A measurement is keyed by the kind's generator version and by `kernels_hash`, the hash of the
  `kf/` headers the emitted file includes transitively, so a header that a kernel does not include
  never invalidates its measurements.
- `kf-bench` validates before it times: a kernel never gets a speed until it has passed the target
  shape and three small validation shapes against the double-precision reference.
