# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/). The numbers of a release live in
`README.md` and `docs/results.md`, whose every measured number CI checks against the committed result
files, and in `docs/benchmarks.md`, which names the source of each number. They are not repeated here.

## [Unreleased]

### Changed

- The README is shorter. Its detailed findings, with their checked numbers, moved to
  `docs/results.md`, and `scripts/check-readme-numbers.sh` checks both files.

## [0.1.0] - 2026-12-20

The first release. Scope and its boundaries are in `docs/design/0008-scope.md`.

### Added

- A generator that turns a validated schedule into one C++20 translation unit of NEON intrinsics,
  for GEMM (with optional bias and GELU epilogue), fused and unfused attention, and a
  mixture-of-experts layer, plus the header-only building blocks they use.
- A harness (`kf-bench`) that loads a generated library, validates it against an fp64 reference
  with derived tolerances on the target shape and on irregular small shapes, and only then times
  it. Generated libraries own no threads and link no vendor library, and both are checked.
- Schedule spaces per kernel kind, frozen with a hash before the first experiment on that kind.
- Measurement protocol: a quiet gate, measurement windows, a machine lock, an append-only store
  keyed by schedule, generator version, kernel headers and compiler flags, a refusal to record a
  headline measurement from a dirty tree, and one committed list of kernels for all three headline
  windows (`kf headline --plan`).
- `kf heat-check`, which times one kernel, or several plan entries in turn (`--entry`), under
  continuous load and again after a rest: the measurement machine is fanless and slows under load
  without a thermal warning.
- `kf headline --settle`, which settles the three headline windows into one file
  (`results/headline/settled.json`): the value of every re-measured kernel (the median of its
  three window medians), the best-known kernels, the PyTorch baselines, and the search verdict
  recomputed with the re-measured values beside the search-only one. `kf export-best` and
  `kf report` read it.
- A measured roofline from microbenchmarks of the NEON peak and of memory bandwidth, a traffic
  model for each operator, and an analytic cost model.
- Three search methods on an equal trial budget: random, cost-model guided, and an agent that
  proposes schedules through hosted open models, with a spend ledger and a pre-registered
  criterion for "helped".
- Nine injected flaws, each of which validation must catch, with a control run that must pass, and
  ThreadSanitizer runs of sampled multi-threaded kernels.
- Best-known kernels exported as source under `generated/`, PyTorch custom ops over them, and a
  Transformer block compared with PyTorch end to end.
- `kf` command line (`hw`, `eval`, `search`, `analyze`, `headline`, `baseline`, `e2e`, `report`,
  `reproduce`, `export-best`, `check-flaw`, and others), and `kf reproduce --quick`,
  `--full` and `--replay`.
- Repository checks for hygiene, layering, vendor libraries, README numbers and versions, a
  preflight script that runs the whole local matrix, and CI on macOS and arm64 Linux.
