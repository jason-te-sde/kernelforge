# 0008: Scope of v0.1

Status: accepted. A later change that cuts anything is added to "Cut or not run" with its date.

## Context

kernelforge generates, validates, measures and tunes C++20 NEON kernels for three operators (GEMM,
fused attention, mixture-of-experts) on one machine class: Apple M2 and arm64 Linux. The project is
one person's work with a fixed pool of inference credits, so what it does not do matters as much as
what it does. This record lists the boundaries in advance, with the reason for each, so that the
README and the other documents can leave the same things out without apology.

## Decision

### What v0.1 is

- fp32, forward only, no split-K, arm64 only (ADR 0002, ADR 0003).
- The kernel baseline is armv8-a NEON. The roofline's compute ceiling is the NEON peak that
  `kf-peak` measures, never a datasheet figure and never the matrix coprocessor (ADR 0004,
  `docs/benchmarks.md`).
- Agents propose schedules and nothing else. Every kernel any search method evaluates comes from
  the same generator (ADR 0001, ADR 0006).
- Every number the README quotes comes from a committed result file, measured on a quiet machine,
  and is checked by `scripts/check-readme-numbers.sh` (`docs/benchmarks.md`, "The README rule").

### Non-goals

| Not done | Reason |
| --- | --- |
| CUDA or any GPU backend | The credits that fund the agent runs pay for hosted inference only, and no GPU is provisioned. The architecture keeps the door open: the schedule schema and the generator are separated by backend (`codegen/neon/`), and search, agent, validation and the measurement store do not know the backend. A CUDA backend would need its own design note and its own budget. |
| Cycle-accurate simulation | It means building a microarchitectural model of the M2, which is a project of its own. An analytic cost model stands in for it, and `kf analyze` reports how well that model ranks real schedules (`docs/cost-model.md`, "Reading the numbers"). |
| An agent that writes kernel source | A model that writes C++ is wrong far more often, cannot be compared with random search on equal terms, and means executing code a model wrote. The agent proposes a schedule, which the validator accepts or rejects, and only then does the generator emit source (ADR 0001, option 2). |
| Bayesian optimisation | One model-guided search was enough, and the cost-model search was chosen because it uses the performance model the project builds anyway, so the rank agreement it reports means something about that model. |
| fp16 and bf16 | A second precision doubles the validation matrix and the schedule space. v0.1 is fp32; this ADR is where that boundary is written down. |
| x86 (AVX2, AVX-512) | The generator emits NEON intrinsics, which do not run on x86. An x86 number would need a second backend, not a rebuild. |
| Split-K | It breaks the guarantee that one schedule gives a bit-identical output at any thread count (ADR 0002, `docs/benchmarks.md`). |
| Backward pass | The project is inference only. |
| Sharding across devices | The project is single-machine. |

### Cut or not run

- **Attention and mixture-of-experts agent runs.** They were not run. The nine GEMM agent runs
  used most of the spending cap, and the remainder did not cover three more runs of any model. The
  prompts, their hashes and the frozen spaces exist, and no result does. The figures and the model
  that the pre-registered rule would have chosen are in `docs/agent.md` ("What was not run") and in
  the dated note in `docs/search.md` ("After the results"). The README's agent comparison is
  therefore a GEMM comparison, and it says so.
- **Hardware counters.** Reading the performance counters on Apple silicon needs a private
  interface and root (ADR 0007). The probe's outcome section in ADR 0007 records whether it was
  ever run. Nothing in the cost model, the search or the README depends on counters: DRAM traffic
  is modelled from the schedule and the problem shape (`docs/cost-model.md`), and every document
  that quotes it says "modelled".
- **Nothing in the PyTorch custom ops was cut.** The ops and the Transformer block are built and
  tested (`docs/torch-ops.md`); the end-to-end comparison is reported where it was measured.

## Consequences

- A reader who looks for a CUDA, x86, fp16 or backward result will not find one, and the README says
  so in one place instead of leaving the question open.
- The agent verdict covers GEMM only and covers three hosted open models. It says nothing about
  other models or other operators.
- Anything added later (a backend, a precision, a new operator) is a new ADR, not an edit to this
  one, apart from the dated lines under "Cut or not run".
