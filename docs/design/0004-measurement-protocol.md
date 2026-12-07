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

Not yet filled. The calibration run (`kf load calibrate --seconds 60` on an idle machine, then
`kf hw`) adds here: the idle `other_cpu_cores` distribution, `idle_p95`, the resulting
`quiet_max_other_cores`, the measured ceilings, and the result of the artificial 2-core load check.
