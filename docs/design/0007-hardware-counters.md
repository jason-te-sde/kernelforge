# 0007: Hardware counters

Status: accepted. The "Probe outcome" section is filled after the probe has been run.

## Context

Cycles, instructions and L1D misses would let the cost model and the report separate "the kernel
issues too few FMAs" from "the kernel waits on memory". Apple does not document a counter API. The
tools that read the PMU on M1 and M2 use two private frameworks, `kperf` and `kperfdata`, and
configuring the counters needs root.

## Decision

- `kf::Counters` (`src/tools/counters_kperf.{h,cc}`) opens `kperf.framework` and
  `kperfdata.framework` with `dlopen` and looks the functions up with `dlsym`. Nothing links
  against them, so the build does not break on a macOS that moves a symbol, and Linux never sees
  the code. It is built only on macOS.
- It asks the kpep database of the running CPU for events by name, builds a counter configuration
  with `kpep_config_*`, takes the counters over with `kpc_force_all_ctrs_set`, programs them with
  `kpc_set_config`, switches counting on for the calling thread and reads
  `kpc_get_thread_counters`. `stop()` returns the difference since `start()` by event name.
- Events used: `FIXED_CYCLES`, `FIXED_INSTRUCTIONS` and an L1D load-miss event
  (`L1D_CACHE_MISS_LD`, with `L1D_CACHE_MISS_LD_NONSPEC` as the fallback name).
- Every failure is returned as a reason string and never aborts: the frameworks missing, a symbol
  missing, an unknown event name, or no root.
- `kf-counters-probe` runs a 1e8-FMA loop and a strided read over 64 MiB, one load per cache line.
  It prints `{"available":true,"events":{...},"counts":{...}}` or `{"available":false,"reason":...}`
  and exits 0 either way. It is run by hand with `sudo`, never by the build or the tests; the smoke
  test runs it without root and expects the `available:false` answer.
- Expected on success: cycles within a small factor of the loop's time at the core clock,
  instructions near the loop's FMA count, and L1D load misses near the number of lines touched in
  the strided loop.

## Consequences

- If the probe fails, or the user does not run it, the project reports timing and derived metrics
  only, and the counter step of the report task is skipped. Nothing else depends on counters.
- A private interface can change between macOS releases. The probe is the check, and the
  `available` flag keeps the rest of the tooling honest.

## Probe outcome

Not yet filled. After the user runs `sudo build/release/src/tools/kf-counters-probe` and returns
the JSON, record here whether the counters were available, which event names worked, and the counts
that came back (or the reason it was not available).
