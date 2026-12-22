# Testing

How the project checks itself, and what the checks do not reach. The second half matters as much as
the first: a reader should know where the evidence stops.

## What runs where

| Layer | Where it lives | What it establishes |
| --- | --- | --- |
| C++ unit tests (GoogleTest) | `tests/cpp`, built by `tests/CMakeLists.txt` | The building blocks (micro-kernel, packing, epilogue, exp, softmax, top-k), the thread pool, the timer, the input generator, the fp64 reference, the tolerance check, the kernel loader and the JSON problem reader. |
| Python tests (pytest) | `tests/py` | Schedule spaces and validation, code generation for each kernel kind, the evaluator and store, the cost model and traffic model, the three search methods, the agent client against recorded replies, analysis and report rendering, the reference against PyTorch, and the PyTorch custom ops. The `live` marker (`pyproject.toml`) is reserved for tests that need a real, idle machine; CI and preflight deselect it. |
| Script tests | `tests/scripts` | The repository checks themselves (hygiene, layering, objects, README commands, version, preflight) are tested on throwaway trees, so a check that cannot fail is caught. |
| Generated kernels | `tests/py/test_bench.py`, `tests/py/test_tsan_generated.py` | Randomly sampled schedules of every kind are generated, compiled and validated against the fp64 reference, and under ThreadSanitizer for the multi-threaded ones. The seed is printed. |
| Injected flaws | `scripts/run-flaws.sh`, `docs/validation.md` | Each of nine deliberate flaws must be caught by validation, and the same schedules without the flaw must pass. |
| Sanitizers | the `asan` and `tsan` presets in `CMakePresets.json` | AddressSanitizer and UBSan on the C++ tests; ThreadSanitizer on the thread pool and on generated multi-threaded kernels. |
| Repository checks | `scripts/check-*.sh` | No CJK, no authorship credit and no absolute home path in any tracked file or commit message; include and output-stream boundaries; no vendor library in any built binary; every number in the README and in `docs/results.md` matches a committed result. |

Two properties are enforced by code and not only by convention (ADR 0001, ADR 0003):

- a kernel is timed only after it has passed validation against the fp64 reference, on the target
  shape and on irregular small shapes;
- a generated library that references `pthread_create` is rejected, so the thread pool is the only
  source of threads.

## Running everything

```bash
bash scripts/preflight.sh               # the full local matrix
bash scripts/preflight.sh --list        # the stage names
bash scripts/preflight.sh --only dev --only pytest
```

`scripts/preflight.sh` runs the same checks as the CI jobs, plus the version check that only the
release workflow applies, and it runs every stage even when an earlier one fails. CI
(`.github/workflows/ci.yml`) adds what a Mac cannot run: GCC and clang on Linux, clang-tidy and the
per-flaw matrix. `.github/workflows/nightly.yml` repeats the generated-kernel sweep with a wider
sample.

CI runners are shared machines, so a timing taken there means nothing. CI checks correctness and
process only. Performance numbers come from measurement windows on a quiet machine
(`docs/benchmarks.md`).

## What the suite does not cover

- **Other platforms.** Only arm64 is built, tested and measured: Apple silicon macOS and arm64
  Linux. On any other processor, CMake stops.
- **Other precisions and the backward pass.** Only fp32 forward kernels exist (ADR 0008).
- **Larger shapes.** Kernels are validated on the experiment shapes (`docs/benchmarks.md`) and
  on small irregular shapes. A shape larger than the ones the experiments use has not been run.
- **Schedules outside the frozen space.** Each space was frozen before its first experiment
  (ADR 0002). A parameter that is not in a space was never searched, so nothing is claimed about it.
- **Efficiency cores.** Single-thread measurements ask for the highest quality-of-service class
  (`src/runtime/qos.cc`), which favours the performance cores, but macOS does not guarantee where
  a thread runs. A single-thread number is not a statement about the efficiency
  cores.
- **A mistake shared by the reference and PyTorch.** The C++ fp64 reference and PyTorch are
  independent implementations and the tests compare them, so a shared error is unlikely, but the
  tests cannot rule it out.
- **Hardware counters.** Whether the performance counters were read is recorded in ADR 0007; the
  cost model and the reports do not depend on them.
