# 0004: Measurement protocol and the quiet gate

Status: accepted. The "Calibration results" section is filled by the calibration run.

## Context

The development machine is an Apple M2 that other work shares. At any moment another process may
use some of its cores, and a timing taken then is slower than the kernel deserves. The search
compares kernels that differ by a few percent, so load noise has to be measured, recorded and
kept out of the analysis, without stopping every timing to check.

## Decision

### Load snapshot

`kernelforge.evaluator.load.LoadSampler` runs a background thread that takes one sample per second
into a ring buffer. A sample holds three numbers:

- the busy percentage of the whole machine, summed over cores, from psutil;
- the busy percentage of this process tree, from CPU-time deltas, so that a short-lived child such
  as `kf-bench` counts as ours and not as load;
- the swap in use.

`snapshot(window_s)` reads the buffer and never waits. Over the last `window_s` seconds it reports:

- `other_cpu_cores`: the mean of `max(0, total - own) / 100`;
- `swap_growth_bytes`: the swap in use at the end of the window minus the start, never negative;
- `load1` from `getloadavg`;
- memory pressure (`sysctl kern.memorystatus_vm_pressure_level`: 1 normal, 2 warn, 4 critical);
- whether the machine is on AC power, low power mode, and the thermal state from `pmset`.

The power, memory-pressure and thermal values change slowly and cost a subprocess each, so the
sampler refreshes them every tenth sample.

### Gate

`classify` maps a snapshot to one of three bands:

| Band | Condition | What happens |
| --- | --- | --- |
| `quiet` | other cores < `quiet_max_other_cores` and no swap growth | measured, `quiet=true` |
| `noisy` | between the two thresholds, no swap growth | measured, `quiet=false` |
| `blocked` | other cores > `blocked_above_other_cores`, or any swap growth | not measured; wait |

The defaults are 1.0 and 2.0 cores. A value exactly on a threshold is `noisy`: `quiet` is strictly
below `quiet_max`, and `blocked` is strictly above `blocked_above`. The idle baseline of this
machine can sit above 1.0 core because of resident system processes, so `kf load calibrate` records
the idle distribution and sets `quiet_max = max(1.0, p95 + 0.25)`; the result is in
`results/hardware/quiet.json`. The upper threshold stays at 2.0.

### Windows

- The timing takes the load of the 10 seconds before it. The checker does not pause to look.
- Search experiments and headline measurements run inside a measurement window of at most three
  hours, mostly at night. The window opens by writing a window file and leaving a note in the shared
  notes folder. While it is open the other project runs no builds and no test suites.
- Outside a window the runs may go on, and the `quiet` mark is recorded all the same. A `blocked`
  run outside a window pauses and resumes in the next one.
- Only one compile or timing runs at a time on this machine.

### Analysis rule

- Curves and "within 5% of the best" use the values in the measurement store, and only `quiet=true`
  values count as headline numbers.
- Before the analysis, every entry with `quiet=false` that is within 2x of the best known value is
  re-measured in a window and replaces the old value. Entries more than 2x off are not re-measured.
- Why 2x is safe: a measurement runs only when the other load is at most 2 cores, and 2 cores of
  interference cannot make a candidate that is truly within 5% of the best fall outside 2x of it.
  The 8-thread case is the exposed one, since 2 of 8 cores is 25% of the machine, still far from 2x.
- The reasoning is checked by one experiment: time a fixed kernel while two cores are kept busy
  artificially, and compare with the quiet time. If the slowdown is 2x or more, the rule becomes
  "re-measure every noisy entry" and `remeasure_all_noisy` in `quiet.json` is set to true.

### Power and thermal state

Every result file carries `machine_record()`: the chip, performance and efficiency core counts,
cache sizes, macOS version, compiler, whether the machine is on AC power, low power mode, and the
thermal state from `pmset -g therm` (`nominal`, `cpu_speed_limit=N`, or `warning`). A value the OS
does not report is stored as `null`, never guessed. Headline numbers are taken on AC power with low
power mode off. A run that shows a thermal limit is repeated after the machine cools.

### Ceilings the roofline uses

`kf hw` measures, with `kf-peak` and `kf-stream`:

- the fp32 FMA peak at 1, 4 and 8 threads;
- read bandwidth at working sets of 64 KiB (`l1`), 4 MiB (`l2`) and 256 MiB (`dram`), at 1, 4 and
  8 threads.

Each cell is the median of three runs of three seconds. Triad is recorded beside them for the docs
and is not a ceiling. The 8-thread cells use the four performance and four efficiency cores
together, so they are not a multiple of the 4-thread cells.

## Consequences

- Every measurement record is classified after the fact as well as before: the snapshot is stored,
  so the thresholds can be tightened later without re-running anything.
- A busy machine slows the work down by pausing it, not by corrupting numbers.
- `own` is computed per process, so a measurement child that outlives a sample is counted as ours.
  A child that starts and exits inside one sample interval, without being waited on in that
  interval, is counted as other load for that interval.

## Calibration results

Source files: `results/hardware/m2.json` (`kf hw`), `results/hardware/noise-check.json`
(`kf noise-check`) and `docs/img/roofline-ceilings.svg`.

Conditions: 2026-12-07, Apple M2 (4 performance + 4 efficiency cores), macOS 27.2.1, AC power, low
power mode off, thermal state nominal, memory pressure normal. During `kf hw` the other load was
0.88 cores with no swap growth, so the run is classed `quiet`. Each cell is the median of three
runs of three seconds.

| Threads | Peak (GFLOP/s) | L1 read (GB/s) | L2 read (GB/s) | DRAM read (GB/s) |
| --- | --- | --- | --- | --- |
| 1 | 111.4 | 135.7 | 91.3 | 59.1 |
| 4 | 405.9 | 462.5 | 311.5 | 64.6 |
| 8 | 549.7 | 595.0 | 412.8 | 64.3 |

Triad (recorded for reference, not a ceiling): DRAM 66.6, 67.9 and 58.2 GB/s at 1, 4 and 8 threads.

### Check of the 2x rule

`kf noise-check` times a 2048x2048x2048 GEMM, once on a quiet machine and once with two busy
processes running beside it:

| Threads | Quiet (ms) | Two busy processes (ms) | Slowdown |
| --- | --- | --- | --- |
| 8 | 157.7 | 204.9 | 1.30x |
| 1 | 697.0 | 742.2 | 1.06x |

Both slowdowns are below the 2x limit, so the rule holds: an entry more than 2x off the best known
value is not re-measured, and `remeasure_all_noisy` stays false.

### First calibration attempt

The first `kf load calibrate` took the 95th percentile of the single-second samples, but the gate
classifies the mean of the last 10 seconds. Short UI spikes in single seconds raised `idle_p95` to
1.74-1.82 cores, so `quiet_max` came out at 1.99-2.07 against `blocked_above` of 2.0: the noisy
band was empty or inverted. Ruling P16 fixes this:

- calibration uses the 95th percentile of the rolling 10-second means, the statistic the gate uses;
- `quiet_max = max(1.0, idle_p95_10s + 0.25)` and `blocked_above = max(2.0, quiet_max + 1.0)`;
- `QuietThresholds` raises `ValueError` when `quiet_max >= blocked_above`;
- `quiet.json` records both `idle_p95_1s` and `idle_p95_10s`.

### Quiet-gate thresholds

Final calibration: 150 s on 2026-12-08, AC power, `results/hardware/quiet.json`.

| Quantity | Cores |
| --- | --- |
| `idle_p95_1s` (reference only) | 2.342 |
| `idle_p95_10s` (the gate's statistic) | 1.962 |
| `quiet_max_other_cores` | 2.212 |
| `blocked_above_other_cores` | 3.212 |

`remeasure_all_noisy` is false.

Finding from the load-sampler diagnosis (`kf load diagnose`): this desktop's idle floor is
genuinely about 1-3 cores of other load (WindowServer, the UI, and kernel time that `ps` does not
attribute to any process). The sampler agrees with psutil's whole-machine reading within 0.01 cores
per sample, so the figures are not an artefact.

Consequences:

- The quiet gate accepts up to about 2.2 cores of background load.
- 8-thread results include that contention: the noise check measured 1.30x with two busy processes.
- Headline numbers therefore rely on medians, interleaved re-measurement and three windows on
  different days.
