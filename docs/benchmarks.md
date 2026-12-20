# Benchmarks

## Hardware microbenchmarks

- `kf-peak --threads N --seconds S`: each thread runs 24 independent `vfmaq_f32` chains in an
  unrolled loop, so one iteration is 24 FMAs of 4 lanes, 8 FLOPs each. Each thread is timed over its
  own window, and the rates are summed.
- `kf-stream --kernel read|triad --bytes-per-array B --threads N --seconds S`: `B` is the size of one
  array in total, split evenly over the threads, so the working set is the same at every thread
  count.
  - `read` sums one array and counts `B` bytes per pass.
  - `triad` computes `a = b + s*c` and counts `3B` bytes per pass. Write-allocate traffic (the read
    of `a` before it is overwritten) is not counted, so the triad figure is lower than the traffic
    on the bus. Triad is recorded for reference and is not a roofline ceiling.
- Bandwidth is in GB/s with 1 GB = 1e9 bytes. Compute is in GFLOP/s with 1 GFLOP = 1e9 FLOPs.

The measurement protocol and the quiet gate are in `docs/design/0004-measurement-protocol.md`.

## MoE routing skew

The supplementary problem `moe_skew` adds 0.75 to the gate logit of expert 0 (`gate_bias = [0.75,
0, ..., 0]`), so that about half of the tokens use that expert. Realised on the primary shape
(T = 1024, E = 8, k = 2) with the search seed 1, from the fp64 reference routing:

| problem | tokens with expert 0 among their two | entries per expert (expert 0 first) |
| --- | --- | --- |
| `moe` (`skew = none`) | 27.3% | 280, 259, 243, 279, 237, 252, 240, 258 |
| `moe_skew` (`skew = half_to_one`) | 51.2% | 524, 226, 213, 247, 198, 215, 200, 225 |

Both come from `kf-ref-dump`, whose output also feeds the cost model (`expert_counts`).

The PyTorch baseline draws its own inputs with PyTorch's generator, with the same scales (rule R4:
`W_gate ~ N(0, 1/d)`) and the same bias. On them 20.8% of the tokens use expert 0 without the skew
and 44.8% with it.


# Measurement protocol

This section is committed before any headline run. It states how every figure in the README and in
`docs/` is taken, and it states no number that is not already measured and committed.

## The machine record

Every measurement record carries the machine it was taken on, and every headline result file
repeats it:

- chip, performance and efficiency core counts, L1D and L2 sizes, cache line size, from `sysctl`;
- macOS version, the compiler (first line of `--version`) and the full compile flags;
- PyTorch version and `torch.__config__.show()`, including the BLAS backend (baseline files only);
- whether the machine is on AC power, low power mode, and the thermal state from `pmset`;
- the load snapshot taken right before the timing: the other-process CPU in cores, swap growth,
  one-minute load average and memory pressure.

The compile flags are the ones in `kernelforge.codegen.compile.default_flags`, recorded with the
repository root replaced by `<repo>`:
`-std=c++20 -O3 -DNDEBUG -fPIC -shared -fno-exceptions -fvisibility=hidden`, the warning set
`-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wnon-virtual-dtor
-Wold-style-cast -Werror`, and `-I<repo>/include`. `-ffast-math`, `-march` and `-mcpu` are never
used: the baseline is armv8-a NEON (ADR 0002).

## Timing

- One timing is the monotonic clock around one call of the kernel (`std::chrono::steady_clock` in
  `kf-bench`, `time.perf_counter_ns` for PyTorch).
- Three warm-up calls precede every timing. The record holds the median, the quartiles, the
  minimum, the coefficient of variation (sample standard deviation over the mean) and every
  sample. The settings differ by purpose:
  - **Search** (the evaluator's `DEFAULT_TIMING`): at least 10 timed calls and 0.2 s of timed
    work, at most 200 calls. A search timing is cut short when the median of its first three calls
    is more than twice the best quiet time of that problem (`truncated=true`).
  - **Headline** (`kernelforge.headline.HEADLINE_TIMING`): at least 30 timed calls and 0.5 s of
    timed work, at most 200 calls. Headline measurements never truncate.
  - **Baselines** (`kernelforge.baseline.torch_bench`): at least 10 timed calls and 0.5 s of timed
    work, at most 200 calls, on PyTorch's own clock.
  - `kf-bench` run by hand uses its own defaults (10 calls, 0.5 s, at most 200); they are not the
    protocol of any of the three.
- Inputs stay resident, so the cache is warm. The inputs of the 2048x2048x2048 GEMM are larger than
  the L2, which is stated wherever its figures are quoted.
- Threads: a single-threaded kernel runs on one thread at user-interactive QoS; a multi-threaded kernel uses the thread
  count of its schedule, on a mix of performance and efficiency cores that macOS places. The
  PyTorch baselines run on 1 and on 8 threads.

## The quiet gate

A background sampler records the CPU used by processes other than ours, and swap growth, once a
second. Each timing takes the load of the 10 seconds before it. The gate has three bands
(ADR 0004; the thresholds are calibrated on an idle machine into `results/hardware/quiet.json`):

- quiet: the timing is stored with `quiet=true`;
- noisy: it is stored with `quiet=false`;
- blocked: it is not taken; inside a window the run waits, outside one it pauses.

**Only `quiet=true` values are quoted.** A noisy value never enters a table, a figure, the README
or the experience bank. A headline measurement is stricter: a noisy band counts as blocked, so a
headline record is quiet or it is not taken.

## Windows

- A measurement window is at most three hours long (`kf window open`). While one is open the other
  project on this machine runs no builds and no test suites; the controller notifies it before the
  window opens and after it closes.
- Only one compile or timing runs at a time on this machine (the machine lock).
- Search experiments and headline measurements run inside windows, mostly at night.
- There are three headline windows, on three different days. They were first planned for 20 to 28
  December 2026. On 17 December, before any headline run, they were moved to 18, 19 and 20
  December, 07:00 to 10:00 UTC, because the work before them finished early. The rule of three
  different days is unchanged.

## Headline measurements

`kf headline --plan` runs once, before the first window, and writes `results/headline/plan.json`:
the list every window times, ranked from the search records (item 2 below), with the schedule of
each entry and why it is there. It is committed before window 1 and never remade. A window writes
its records into the same store the list is ranked from, so a list ranked again after window 1
would set re-measured kernels against single search values and could change between windows; one
plan keeps all three windows on the same kernels.

`kf headline --window N` needs an open window, the committed plan and a clean working tree (no
uncommitted change outside `results/`; an uncommitted `results/tolerances.json`,
`results/hardware/quiet.json` or `results/headline/plan.json` counts, because they are inputs to
the protocol). It does the following, and writes `results/headline/window-N.json`:

1. **Determinism.** Every best kernel is validated three times and the dumped outputs must be
   byte-identical (the schedule space has no split-K, so a schedule has one reduction order). A
   difference stops the window and is a bug. This check runs first, so that no timing is spent on a
   kernel that cannot be trusted.
2. **Interleaved re-measurement.** The list is, per primary problem: the best-known schedule and the
   top five schedules of each search method; for the GEMM + bias + GELU problem, the best fused and
   the best unfused schedule; for attention, the best fused and the best unfused kernel; and the
   best schedule of its primary problem on every supplementary problem (causal attention, long
   attention, skewed MoE). The best-known schedule is defined in `docs/search.md` and computed from
   quiet records only. The list is timed in three rounds; each round times every entry once, in the
   same fixed order (rule R14). Each entry is timed with at least 30 calls, no truncation, and
   `headline=True`. The final figure of an entry is the median of all samples of its three rounds.
3. **PyTorch baselines** on 1 and on 8 threads, for every primary and supplementary problem.
4. **Counters.** Not collected: the probe of ADR 0007 was not run, so the report gives timing and
   derived metrics only. Each window file says so.

`kf baseline` times the baselines alone and writes `results/baseline/<problem id>-t<threads>.json`.

Each entry of a window file holds, per round, the record id, the samples and the load snapshot, and
for the entry the pooled median, quartiles, minimum, coefficient of variation, FLOP rate and
workspace bytes.

### Reproducibility across windows

Each best kernel is measured in all three windows. `kernelforge.headline.reproducibility` reports,
per kernel, two figures:

- the within-window coefficient of variation of its pooled samples, per window;
- the between-window spread, `(max - min) / median` of the three window medians.

A figure that is above the 5% line used by the search analysis is reported as it is. The headline
value of the best-known kernel settles the best-known time of its problem, and the search verdict
uses the re-measured values (`docs/search.md`).

### Heat

The measurement machine is a fanless MacBook Air (`Mac14,2`). Under continuous load it slows down
without `pmset -g therm` recording a thermal or performance warning, so the thermal state of every
record reads `nominal` all the same.

- Window 1 timed its three rounds back to back in about four minutes. Taking each entry's round
  median over its round 1 median, 40 of the 43 entries ran slower in round 2 and 42 in round 3; the
  median ratio was 1.05 for round 2 and 1.08 for round 3 (`results/headline/window-1.json`).
- `kf heat-check`, a diagnostic outside the headline protocol, times the best GEMM kernel of the
  plan in fresh `kf-bench` processes for 240 s without a pause, rests for 300 s, and times it five
  more times, with the headline timing settings (`results/hardware/heat-check.json`). The first
  timing had a median of 36.93 ms; the timings of the last minute of load, 43.11 ms (1.17 times
  the first); the timings after the rest, 36.35 ms. `pmset` recorded no warning before the load,
  after it, or at the end. `--entry ID` (repeatable) times the given plan entries in turn under
  one load instead, and `--tail-seconds` sets the end of the load that the summary compares with
  the first timing.

What this means for the headline figures:

- The protocol was fixed before window 1 and does not change between windows, so the three
  windows stay comparable. Their pooled medians mix samples from a cool and a warm machine, and
  are reported as they are.
- Every round times the entries in the same order, so an entry early in a round runs on a cooler
  machine than one late in it. A difference of a few percent between entries of one problem is
  not resolved by the headline figures.
- The PyTorch baselines are timed after the three rounds, on a warm machine.

## What the tables show

`kf report --out <dir>` renders the tables and figures from the committed results; it measures
nothing. Following `docs/search.md`, every table lists the raw per-run values next to the medians
and quartiles. Three notes recorded during the experiments travel with the tables they qualify:

- the cost model's quality figure is the Spearman correlation over the random runs; the
  cost-model runs choose the schedules the model predicts fastest, so their correlation shows range
  restriction;
- the bandwidth coefficient of the cost model is not identifiable at 2048x2048x2048;
- the best-known GEMM kernel's own spread is wider than the 5% line the trials are scored against,
  so the headline re-measure settles the best-known value, and a verdict computed from an
  incomplete summary is marked provisional.

## The baselines and the NEON peak

- GEMM: `torch.mm` (`torch.addmm` plus the tanh GELU for the epilogue problem), fp32.
- Attention: `torch.nn.functional.scaled_dot_product_attention` on CPU, and a naive version
  (matmul, softmax, matmul) for reference. The record says which implementation PyTorch chose.
- MoE: PyTorch CPU has no fused MoE operator. The baseline is our own implementation in PyTorch
  operators (`kernelforge.baseline.torch_moe`: a loop over the experts with `index_select` and
  `index_add_`). It is not an optimised library operator, and every table that shows it says so.

The roofline uses the **measured NEON peak** (`kf-peak`), not the hardware's maximum. The BLAS
backend of a macOS PyTorch build is usually Accelerate, whose sgemm can use Apple's matrix
coprocessor (AMX, undocumented). NEON kernels cannot reach that unit, so a PyTorch GEMM may run
several times faster than a NEON roofline allows, and the tables report that as it is. Each
baseline file records `torch.__config__.show()`; if the recorded backend is not Accelerate, this
note is dropped from the tables.

## The README rule

The README quotes only measured numbers, and where we lose, it says we lose. Every number it
quotes sits in a marked span,

```text
<!-- results:headline/window-1.json#entries.0.median_ns round=2 scale=1e-6 -->NN.NN<!-- /results -->
```

where the path is relative to `results/`, the key is a dotted path into the JSON, and the text must
equal the value after `scale` and rounding. `scripts/check-readme-numbers.sh` checks every span and
fails on a mismatch, a missing file or key, or an unclosed span.

## Exported kernels

`kf export-best` writes `generated/<problem id>.cc` for every problem that has a best-known
schedule: the generated source, led by a comment that names the problem and holds the schedule as
JSON. A problem with no search results yet (or a supplementary problem not yet measured by a
headline window) is skipped with the reason printed, never filled in. `generated/` is re-exported
after the headline windows, because the headline re-measure can change which schedule is best.
