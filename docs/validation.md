# Validation: the injected-flaw matrix, ThreadSanitizer and the nightly sweep

`kf-bench` validates every kernel against an fp64 reference before anything is timed. This page
records how we know that validation works: each deliberate flaw is caught, and the same schedules
without the flaw pass.

## The flaws

Each flaw is a `#if defined(KF_FLAW_<NAME>)` branch in the kernels (`include/kf/kernels/flaws.h`
lists them and refuses a build that defines two). A generated kernel carries one when it is
compiled with `default_flags(flaw=<name>)`; a C++ build carries one with `-DKF_FLAW=<name>`.

| flaw | effect | schedules | problems |
|---|---|---|---|
| `gemm_drop_k_tail` | the last partial `kc` block skips its final k step | 3 sampled `gemm` | validation shapes of `gemm` |
| `gemm_edge_tile_skip` | `edge_tile` returns without writing when `m < MR` | 3 sampled `gemm`, `pack_a=false` | validation shapes of `gemm` |
| `pack_b_stride_slip` | `pack_b` reads row `k-1` for the last k of each panel | 3 sampled `gemm`, `pack_b=true` | `gemm` |
| `partition_overlap` | adjacent `rows` tasks overlap by one `mr` panel (R9) | threads 4, partition rows, `kc` 256 | `gemm`, plus a ThreadSanitizer build |
| `gelu_wrong_constant` | 0.044715 becomes 0.44715 | `fuse_epilogue` true and false | `gemm_mlp` |
| `softmax_no_rescale` | the running output and sum are not rescaled when the row max grows | 3 sampled `attention` | validation shapes of `attention`, and `attention` |
| `causal_off_by_one` | the causal mask allows `j = i + 1` | 3 sampled `attention` | validation shapes of `attention_causal` |
| `moe_drop_overflow_tokens` | routing caps each expert at `ceil(tokens*top_k/experts)` rows and drops the rest | 3 sampled `moe` | validation shapes of `moe_skew` |
| `topk_unstable_tie` | ties go to the higher index | none | unit test `TopkTest.TiesGoToLowerIndex` |

`kf-bench` checks the problem it is given and then that problem's own validation shapes, so a
"validation shapes" entry passes each of the three small shapes as a problem of its own. Sampled
schedules come from `sample_raw` with the seeds 0, 1 and 2 (`kernelforge.evaluator.flaws`), and
every run prints its seed.

`topk_unstable_tie` is checked by a C++ unit test. Seeded MoE inputs never contain an exact tie:
the logit-margin guard redraws any token whose adjacent top-(k+1) logits are closer than 1e-3. So
only a constructed input reaches the flaw, and `kf check-flaw` configures a build with
`-DKF_FLAW=topk_unstable_tie` in `build/flaw-topk_unstable_tie` and requires that test to fail.

## Running it

```bash
bash scripts/run-flaws.sh                         # all nine flaws; exit 0 only if all are CAUGHT
bash scripts/run-flaws.sh gemm_drop_k_tail        # one flaw
bash scripts/run-flaws.sh --control               # the same schedules without any flaw: CLEAN
bash scripts/run-flaws.sh --tsan-bench build/tsan/src/kf-bench partition_overlap
```

The script calls `kf check-flaw <name> [--control] [--tsan-bench PATH]`, which prints `CAUGHT` and
exits 0 when any run is `incorrect` (no other status counts), and prints `MISSED` and exits 1 otherwise. With `--control`
every run must be `ok` (`CLEAN`), else it prints `FALSE ALARM`. `kf-bench` comes from
`$KF_BENCH_BIN`, default `build/release/src/kf-bench`. The check holds the machine lock and times
nothing.

## Results

Every flaw is CAUGHT, and every control is CLEAN. Errors are the largest `max_abs_err` that
`kf-bench` reported against the fp64 reference; the bound is the GEMM bound derived in
`src/runtime/validate.h` or the calibrated tolerance (`attention_tau` 4.2e-6,
`moe_tau` 2.0e-5).

| flaw | verdict | where it shows | error |
|---|---|---|---|
| `gemm_drop_k_tail` | CAUGHT, 3 of 3 schedules | every validation shape | 1.17 (1x1x1), 2.28 (7x13x5), 0.42 (129x67x300): 900 to 3e6 times the bound |
| `gemm_edge_tile_skip` | CAUGHT, 3 of 3 | every validation shape | non-finite: the unwritten tiles keep the NaN the harness fills the output with |
| `pack_b_stride_slip` | CAUGHT, 3 of 3 | 2048x2048x2048 | 0.58 to 1.12: 82 to 160 times the bound |
| `partition_overlap` | CAUGHT, and a data race under TSan | 2048x2048x2048 | 4.39: 611 times the bound |
| `gelu_wrong_constant` | CAUGHT, 2 of 2 | 512x4096x1024 bias_gelu | 0.093: 37 times the bound |
| `softmax_no_rescale` | CAUGHT, 3 of 3 | see below | 0.012 to 1.32: 3e3 to 3e5 times tau |
| `causal_off_by_one` | CAUGHT, 3 of 3 | every causal validation shape | 3.28: 8e5 times tau |
| `moe_drop_overflow_tokens` | CAUGHT, 3 of 3 | every skewed validation shape | 0.84 (T=1), 1.76 (T=129): 4e4 to 9e4 times tau |
| `topk_unstable_tie` | CAUGHT | `TopkTest.TiesGoToLowerIndex` | the test fails (it expects index 1 before index 2) |

One schedule shows why the plan for `softmax_no_rescale` includes the primary shape. With seed 1
the three small attention shapes are `ok`, and only `attention` with 2048 keys exposes the flaw (0.27). A flaw that the small shapes
miss is still caught, by the primary shape, before any timing.

No flaw was MISSED, so the matrix found no hole in the validator, and nothing about the flaws or
the kernels was changed to get this result.

## ThreadSanitizer on generated kernels

`kf-bench` built with the `tsan` preset loads kernels compiled with
`default_flags(repo_root(), sanitize="thread")`, so the kernel's own accesses are instrumented. The
flag is added to the flags only when asked for: the default flag list, and the hash that is part
of every measurement's store key, are unchanged.

`tests/py/test_tsan_generated.py` samples 10 schedules per kind (`gemm`, `attention`,
`attention_unfused`, `moe`) that run on more than one thread, and validates each on the validation
shapes of the kind's primary problem. Any report fails the run. As the negative control, the same
file requires a `partition_overlap` kernel to be reported as a data race with an access (`#0` frame)
in the generated library, found in the whole of stderr, and the same problem without the flaw to
show none: the job would notice a race, so a clean result means something. `KF_REQUIRE_TSAN=1`
(set in CI) makes a missing sanitizer binary fail the tests instead of skipping them. The seed is `$KF_SEED`, printed.

## CI

- `flaws` (ci.yml): one job per flaw, so each reports on its own. It builds `kf-bench` once, runs
  the flaw, and then runs the control for the same schedules.
- `tsan-generated` (ci.yml): the sampled multi-threaded schedules under ThreadSanitizer.
- `nightly.yml`: the `generated-kernels` check with 300 samples per kind (GEMM, attention, MoE)
  instead of 20, on macOS and Linux. The seed is the UTC date, printed in the log; replay a failure
  with `KF_SEED=<date> KF_SAMPLES=300`.
