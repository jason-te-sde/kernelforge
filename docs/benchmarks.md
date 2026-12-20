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

This section was committed before any headline run. It states how every figure in the README and in
`docs/` is taken, and it states no number that is not already measured and committed. The results
of the headline windows were added after the runs: the paragraph after "Reproducibility across
windows", the subsections "Window 2", "Settled values", "Heat" and "Search conditions", and the
separate statement of the search, headline and baseline settings in "Timing".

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

The three windows ran on 2026-12-18, 12-19 and 12-20, each from 07:00 UTC for about five minutes
(`window_id` `d5c530bdaae1`, `ae7092764cda` and `292561a605b7`). All 43 entries were quiet in every
window, and in every window the nine kernels the plan marks as best gave byte-identical outputs.
The between-window spread is above 5% for all 43 entries: its median over them is 0.172 (0.053 to
0.243, `results/headline/settled.json`, `spread`). Window 2 makes most of it: every entry was
slower in window 2 than in window 1 (median ratio 1.177, 1.046 to 1.255), while windows 3 and 1
differ by a median of 2.9% (at most 7.6%; computed from the three window files).

### Window 2

The Mac was in interactive use during window 2: a web browser was open, and it was playing video
with sound for about the second half of the window (macOS process and power-assertion listings read
right after the window closed; they are in no results file). The
other CPU load the window file records had a median of 1.09 cores over the 129 round timings,
against 0.17 in window 1 and 0.18 in window 3; every timing still passed the quiet gate, whose
calibrated limit is 2.21 cores (`results/hardware/quiet.json`, ADR 0004). The protocol counts a
quiet timing as it is, and the plan fixed before window 1 relies on medians over three windows on
different days for exactly this case, so window 2 stands. Its effect on the settled values is
small: the median of three window medians is window 3's value for 39 of the 43 entries and window
1's for the other 4. The PyTorch baselines of window 2 moved much less than the kernels (window 2
over window 1, 0.970 to 1.068), which fits the kernels' static split of the work over all eight
cores: one busy core holds up the whole kernel, while `torch.mm` and `scaled_dot_product_attention`
run largely in Accelerate. That explanation was not tested.

For window 3 the window script waited, inside the booked slot, until the Mac had had no input for
10 minutes and nothing held an audio or video wake lock; it had been idle for 39 minutes at 07:00
UTC (read from the window script's log, which is not in this repository). The protocol (gate, plan, timing) was unchanged.

### Settled values

`kf headline --settle` writes `results/headline/settled.json` from the three window files: the value
of every listed kernel (the median of its three window medians), its search value and FLOP rate, the
best-known kernel of each primary problem, the fused and unfused pair of the GEMM + bias + GELU
problem, the PyTorch baselines (the median of their three window medians), the spread, and the
search verdict under both readings `docs/search.md` defines. `kf export-best`, `kf report` and the
README take their numbers from it. The re-measure changed the best-known kernel of three problems:

| Problem | Planned best (its settled value) | Settled best | Settled value (ms) |
| --- | --- | --- | --- |
| GEMM | `e0ac2b47be16` | `e0ac2b47be16` (agent) | 39.92 |
| GEMM + bias + GELU | `75b4199cd26f` (fused, 17.74 ms) | `0f089d8bc971` (unfused) | 15.02 |
| Attention | `220fde5e5ec8` (27.50 ms) | `738846ec72c7` (random search) | 27.38 |
| MoE | `b028218a18d0` (54.57 ms) | `abd43fb1b14e` (random search) | 51.04 |

The attention pair differs by less than the spread between windows; the rule picks the lower value
all the same. Fusing the GEMM epilogue shows no measurable gain: the best fused kernel,
`721749e8feb9`, settles at 15.27 ms.

Against PyTorch, every value the median of three window medians (`settled.json`, `entries` and
`baselines`); our kernels run on 8 threads, the supplementary problems with the planned best of
their parent:

| Problem | Our kernel (ms) | PyTorch op | PyTorch, 1 thread (ms) | PyTorch, 8 threads (ms) |
| --- | --- | --- | --- | --- |
| GEMM | 39.92 | `torch.mm` | 17.85 | 17.78 |
| GEMM + bias + GELU | 15.02 | `torch.addmm` + GELU | 13.50 | 6.95 |
| Attention | 27.38 | `scaled_dot_product_attention` / naive | 45.14 / 65.51 | 14.68 / 32.19 |
| Causal attention | 14.98 | `scaled_dot_product_attention` / naive | 29.58 / 82.66 | 9.06 / 40.23 |
| Long attention (L 4096) | 112.48 | `scaled_dot_product_attention` / naive | 181.15 / 278.40 | 56.48 / 143.42 |
| MoE | 51.04 | our PyTorch loop over experts | 43.23 | 34.70 |
| Skewed MoE | 69.98 | our PyTorch loop over experts | 43.09 | 34.41 |

PyTorch on 8 threads is faster on every problem. On one thread it is still faster than our
8-thread kernels for GEMM, GEMM + bias + GELU and both MoE problems; our attention kernels are
faster than one-thread `scaled_dot_product_attention` and than the naive PyTorch attention on
either thread count.

### Heat

The measurement machine is a fanless MacBook Air (`Mac14,2`). Under continuous load it slows down
without `pmset -g therm` recording a thermal or performance warning, so the thermal state of every
record reads `nominal` all the same.

- Each window timed its three rounds back to back in about four minutes. Taking each entry's round
  median over its round 1 median (the three window files):

  | Window | Round 2 over round 1, median | Slower in round 2 | Round 3 over round 1, median | Slower in round 3 |
  | --- | --- | --- | --- | --- |
  | 1 | 1.050 | 40 of 43 | 1.080 | 42 of 43 |
  | 2 | 1.042 | 35 of 43 | 1.065 | 40 of 43 |
  | 3 | 1.053 | 42 of 43 | 1.090 | 43 of 43 |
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

## Search conditions

The search experiments did not measure every method under the same conditions. All of them used
the same kernel code, compiler flags and compiler (one key in the measurement store), but:

- the random and cost-model runs on GEMM (2026-12-08) timed their trials back to back for hours:
  compile, validate, time, next trial;
- the agent runs (2026-12-12 and 12-13) waited for the model's reply between trials. The load
  average the GEMM store records carry has a median of 5.2 for the records of 12-08 and of 1.7 and
  1.8 for those of 12-12 and 12-13 (`results/measurements/gemm-2048x2048x2048-none.jsonl`,
  `load.load1`). How long the machine rested between timings was not measured.

The headline windows re-measured the top five schedules of each method side by side. Every random
and cost-model schedule came out faster than the search had measured it, and every agent schedule
slower; the best schedule random search found, `7a66d0e243c4`, settled at 40.47 ms against
39.92 ms for the best-known one, an agent's, after search values of 55.70 and 36.12 ms
(`results/headline/settled.json`, `entries.<id>.value_ns` and `search_ns`; every schedule is listed
in `docs/agent.md`, "After the headline windows").

`kf heat-check --entry gemm-7a66d0e243c4 --entry gemm-e0ac2b47be16 --hot-seconds 1500
--rest-seconds 300 --rested-runs 3 --tail-seconds 300` timed the two schedules in turn, in fresh
`kf-bench` processes with the headline timing settings, under one load of 1,500 s, then rested
300 s and timed each three more times (`results/hardware/soak-check.json`, 2026-12-20, the Mac
idle):

| | `7a66d0e243c4` (random search) | `e0ac2b47be16` (agent, best known) |
| --- | --- | --- |
| First timing (ms) | 38.57 | 37.09 |
| Last 300 s of load, median (ms) | 49.40 | 49.54 |
| Slowdown under load | 1.28 | 1.34 |
| After the rest, median (ms) | 37.44 | 37.65 |

Over the 432 back-to-back pairs of the load, the first schedule's time over the second's has a
median of 0.995 (quartiles 0.980 and 1.006). `pmset` recorded no thermal warning at any point.

So the two schedules are equally fast, and sustained load alone slows them by 28 and 34% after 25
minutes. That accounts for a large part of the gap between the search values of random search
(timed under hours of load) and of the agents (timed under a lower load), not all of it: the search
value of `7a66d0e243c4`, 55.70 ms, is 1.49 times its rested value in this check, against 1.28 after
25 minutes of load here. The rest is not explained. The pre-registered
verdict counts trials and stands as `docs/agent.md` reports it; what the trial counts measure is
how soon each method crossed the 5% line under the measurements the search took, not which method
finds faster kernels.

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
  incomplete summary is marked provisional. With `results/headline/settled.json` present, the
  report's best-kernel, PyTorch and fusion tables and the roofline use the settled values; the
  search tables keep the search values, as `kf analyze` computes them from the search records
  only.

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
headline window) is skipped with the reason printed, never filled in. Once
`results/headline/settled.json` exists, it exports the settled best of each primary problem instead
and prints `source: settled`; supplementary problems are then not exported, since the windows
measured them only with the planned best of their parent. `generated/` was re-exported after the
headline windows (GEMM unchanged; the other three primary problems moved to their settled bests),
and the Transformer block was re-timed with those kernels (`docs/torch-ops.md`).
