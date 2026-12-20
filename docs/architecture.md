# Architecture

kernelforge is a loop: a search method proposes a schedule, the schedule is validated, a kernel is
generated and compiled for it, the kernel is checked against an fp64 reference, and only then is it
timed. The result goes into an append-only store, and the next proposal is made with that result in
hand. This page describes the loop, the modules that implement it, and the rules the code enforces.
The reasoning behind each choice is in the ADRs under `docs/design/`.

## One trial

```mermaid
flowchart TD
    S["Searcher: random, cost model, or agent<br/>proposes a schedule as JSON"] --> V{"Schedule validation<br/>(pydantic schema and constraints)"}
    V -- "invalid" --> I["recorded as invalid<br/>(still uses one trial)"]
    V -- "ValidatedSchedule" --> Q{"Measurement store lookup<br/>key: problem, schedule hash,<br/>generator version, kernels hash,<br/>compiler, flags"}
    Q -- "hit with a quiet result" --> R["returned as it is"]
    Q -- "miss" --> L

    subgraph L ["Machine lock: one compile or timing at a time"]
        G["Generate one C++ translation unit"] --> C["Compile to a shared library<br/>(cached by content hash)"]
        C --> B["kf-bench loads it and validates it:<br/>the target shape and three irregular small shapes"]
        B -- "fails" --> X["recorded as incorrect<br/>(with the largest error);<br/>a failed compile or a crash is<br/>recorded as compile_error or crash"]
        B -- "passes: ValidatedKernel" --> T["Timing: quiet gate, warm-up, repeats"]
    end

    T --> J["Result JSON: timing statistics, GFLOP/s,<br/>derived GB/s, load snapshot"]
    J --> A["Appended to results/measurements/*.jsonl"]
    A --> S
    X --> A
    I --> S
    R --> S
```

Notes on the diagram:

- The machine lock is a file lock that covers compiling and timing, and does not cover waiting for a
  model's reply. Several agent runs can wait on a model at once while measurements still run one
  at a time (`MachineLock`, `python/kernelforge/evaluator/lock.py`).
- The store is a set of JSONL files, one per problem, indexed in memory when it is opened. It is
  never rewritten. A key's effective value is its latest quiet record, else its latest record, so a
  later quiet re-measurement supersedes a noisy one (`python/kernelforge/evaluator/store.py`).
- The same schedule gets the same measurement in every method. Differences between methods come
  from which schedules they proposed, and not from timing noise.
- The agent does not receive a number only: it receives a profile report for the trials so far
  (ADR 0006).
- A record carries a load snapshot and a `quiet` flag. Only quiet values enter analysis and
  documents (ADR 0004).

## Modules

```mermaid
flowchart LR
    subgraph Python ["Python: kernelforge"]
        search --> agent
        search --> evaluator
        agent --> evaluator
        evaluator --> codegen
        evaluator --> model
        evaluator --> bench["kf-bench (subprocess)"]
        report --> evaluator
    end
    subgraph Cpp ["C++"]
        bench --> runtime["kf_runtime"]
        gen["generated translation unit"] --> kernels["kf_kernels (headers)"]
        runtime --> abi["abi.h"]
        kernels --> abi
    end
    codegen -. "emits" .-> gen
```

| Part | Where | Role |
| --- | --- | --- |
| `schedule` | `python/kernelforge/schedule` | The schedule spaces, their hashes and freezing, and the validation that turns a raw schedule into a `ValidatedSchedule`. |
| `codegen` | `python/kernelforge/codegen` | Turns a `ValidatedSchedule` into C++ text (`codegen/neon/`) and compiles it. Only enum values and integers are substituted into the source. |
| `evaluator` | `python/kernelforge/evaluator` | The trial above: the store, the machine lock, load sampling and the quiet gate, measurement windows, and the `kf-bench` driver. |
| `model` | `python/kernelforge/model` | Pure functions: the roofline, the traffic model and the cost model. No clock, no I/O. |
| `search` | `python/kernelforge/search` | Random and cost-model search written as `propose(state, rng)`, the agent search, budgets, replay, and the analysis that turns logs into verdicts. |
| `agent` | `python/kernelforge/agent` | The client for hosted models, the prompt, the reply parser, and the spend ledger. |
| `report` | `python/kernelforge/report` | Tables, figures, kernel export, and the check that README numbers match results. |
| `torch_ops`, `baseline` | `python/kernelforge/torch_ops`, `baseline` | PyTorch custom ops over the best kernels, a Transformer block, and the PyTorch baselines (`docs/torch-ops.md`). |
| `kf_kernels` | `include/kf/kernels` | Header-only NEON building blocks: micro-kernel, packing, epilogue, exp, softmax, top-k, MoE helpers. |
| `kf_runtime`, `kf-bench`, `kf-peak`, `kf-stream` | `src/runtime`, `src/tools` | The thread pool, timer, input generator, fp64 reference, tolerance check and kernel loader, and the command-line tools that use them. |
| `abi.h` | `include/kf/abi.h` | The only contract between the harness and a generated kernel. |

The boundaries are checked, not just drawn: `scripts/check-layering.sh` fails on an include that
crosses one, and CMake targets enforce the rest.

## The kernel ABI

A generated library exports `kf_kernel_v1`, `kf_kernel_info_v1` and `kf_workspace_bytes_v1`
(ADR 0001). The harness hands the kernel a pool as a function table, so a generated library needs
no runtime symbol and owns no thread. The loader checks the ABI version and refuses a library that
does not match.

## Rules the code enforces

These are written down in the ADRs and rejected by code, since a rule that only a document states
can be broken silently.

- **No timing without validation.** On the C++ side, `time_kernel` accepts only a `ValidatedKernel`
  (`src/runtime/validation_run.h`), a type that only `validate_kernel` constructs. Python has no
  such type: it never times anything itself. The evaluator runs `kf-bench --mode validate-time`
  (`python/kernelforge/evaluator/bench.py`), which validates the kernel on the target shape and
  the irregular small shapes and times it in the same process only if every check passed, so the
  only route from Python to a timing goes through validation. Python's own type, `ValidatedSchedule`,
  guards something else: it is the only input the generator accepts.
- **The generator takes only validated schedules.** A model's explanation text never reaches the
  source.
- **Generated kernels create no threads.** After compiling, the library's undefined symbols are
  checked, and a reference to `pthread_create` is rejected.
- **Kernels do not call vendor libraries.** `scripts/check-objects.sh` fails if any binary or
  generated library links BLAS, Accelerate, oneDNN, XNNPACK or PyTorch.
- **An experiment runs only on a real model.** An agent run that writes results refuses the replay
  backend, which serves tests and `kf reproduce --replay` only.
- **The budget cannot be exceeded.** The spend ledger refuses a call that would pass the cap.
- **A frozen space does not change.** The definition of a schedule space has a hash, every result
  records it, and the analysis refuses results whose hash differs.
- **A dirty tree produces no headline.** A record taken on a tree with uncommitted changes is
  refused as a headline measurement.

## Extending

A new backend (for example a GPU one) adds a directory next to `codegen/neon/` and a timer for its
device. Search, agent, validation and the store do not know the backend and do not change. ADR 0008
records why no such backend ships in v0.1.
