# 0005: A two-coefficient roofline cost model

Status: accepted.

## Context

The cost-model search must rank about 2,000 schedules per trial in well under a second, with no
machine time. The model must also be honest: it is one of the three methods under comparison, and a
model that fits noise would flatter it.

## Decision

The model is a roofline over three levels with a measured micro-kernel efficiency:

```
seconds = imbalance * max(flops / (peak * eff * c1), dram / (bw_dram * c2), l2 / (bw_l2 * c2))
```

- **Measured inputs.** Peak, bandwidths and per-configuration micro-kernel efficiency are
  measured (`kf hw`, `kf-microkernel`), not taken from a datasheet, so the model has no free
  parameters before the first trial.
- **Two coefficients, not more.** A refit has to be stable from a handful of points: with 10 to 100
  trials, two coefficients (one scaling the compute term, one scaling every bandwidth) can be fit
  and bounded; a coefficient per cache level or per parameter would fit noise. The bound
  [0.1, 10] keeps a bad fit from disabling a term.
- **A max, not a sum.** Compute and memory overlap in a well-blocked kernel; the max is the roofline
  assumption and matches how the ceilings were measured.
- **Per-task traffic.** The generator gives every thread its own block of C and its own packed
  buffers (rule R7), so the model sums over tasks and divides the largest task's FLOPs by the mean
  to price an uneven split.
- **Refit on the run's own trials** (rule R13). A global refit would let one run learn from another
  and make runs depend on their order; per-run refit keeps runs independent and replayable.
- **Ignored parameters** (rule R15): prefetch, prefetch distance and inner order change neither
  bytes nor FLOPs. A model that pretended to know their effect would invent it.

## Consequences

- The model cannot see effects outside bytes and FLOPs, so it will mis-rank schedules that differ
  there. The 10% random trials and the refit are the search's defence; `kf analyze` reports the
  rank agreement so the weakness is visible, not hidden.
- Changing the traffic algorithm changes proposals, so a logged cost-model run no longer replays.
  The model and the search are therefore fixed before the first experiment.
- The efficiency table is measured once on the development machine. A different machine needs a new
  table.

## Alternatives rejected

- A learned model over schedule parameters: needs far more than 100 trials per run and would be
  fit on data the comparison is meant to spend.
- Using the global measurement store to refit: couples runs (rule R13).
- A datasheet peak: the measured one is lower and is what kernels can reach.
