# The schedule-proposing agent

This document describes the LLM agent that proposes GEMM schedules, what it saw, what it cost and
what it did. The criteria were fixed before any run in `docs/search.md` ("Verdict: did the agent
help?"); this file reports the outcome against them. Every number below comes from a committed
file, named where it is used. Each model has three runs, so nothing here is a significance claim;
the raw values are listed.

Files used throughout:

- `results/search/gemm-2048x2048x2048-none/summary.json` (`kf analyze --problem gemm`): ttw, tiers,
  wasted trials, spend, wall time, verdicts.
- `results/search/gemm-2048x2048x2048-none/agent-gemm-<model>-r<n>.jsonl`: the nine run logs.
- `results/agent/agent-gemm-<model>-r<n>.jsonl`: the transcripts (every request and reply).
- `results/agent/spend.jsonl`: the spend ledger, 1,010 charges.

## Models and request parameters

The model ids are the exact strings `GET /v1/models` listed on 2026-12-09, and the ones the API
accepted in every call:

| Model | Id | Price per million tokens, in / out (`python/kernelforge/agent/pricing.py`) |
| --- | --- | --- |
| Kimi K3.1 Pro | `kimi-k3.1-pro` | $2.00 / $10.00 |
| DeepSeek V4 Pro | `deepseek-v4-pro-0813` | $1.32 / $3.96 |
| Qwen3.8-Max | `qwen3.8-max` | $2.00 / $6.00 |

Calls go to `https://inference.do-ai.run/v1/chat/completions` with `model`, `messages` and one extra
parameter, `max_tokens: 16384`, for all three models. Nothing else is sent, so temperature and every
other sampling parameter keep each model's default.

Why 16384 (ruling P43). The first probe used `max_tokens: 4096`, which all three accepted. In the
smoke run (`tests/py/cassettes/agent_smoke.jsonl`) DeepSeek spent all 4,096 completion tokens on its
reasoning and returned an empty reply in 3 of its 5 calls, so a cap of ours would have handicapped one
model for a reason that has nothing to do with search ability. Before the freeze, one tiny call per
model confirmed that all three accept 16384, and every model got that value (the probe calls are in
the ledger as run id `probe-max-tokens-16384`).

It did not remove the problem for DeepSeek. In DeepSeek's three runs, 84 of its 392 calls returned
an empty reply after using the full 16,384 completion tokens (the transcripts in `results/agent/`
show `reply_text` empty and `usage.completion_tokens` at the cap), and each of those was re-asked.
This is why DeepSeek's cost and wall time are higher than its token price suggests. All 84 empty
replies were first attempts, so the ledger charges them as `proposal`, not `reask`: the 84 empty
calls cost $6.0775 and the 84 re-asks that followed them $2.6220 (the `cost_usd` fields of the
DeepSeek transcripts, each empty reply paired with the next attempt of the same trial). Together
that is $8.6995, or 47.7% of DeepSeek's $18.2312 (the sum of the cost of all its 392 transcript calls,
equal to its ledger total for the three runs).

Spend before the experiment (`results/agent/spend.jsonl`): discovery $0.0010 (one short
request per model with `max_tokens` 4096) plus the 16384 probe $0.0027, together $0.0037 in 6 charges;
the smoke run (2 proposals per model, `experiment: false`) $0.1603 in 9 charges.

## The prompt

Every piece of text the model reads is in `python/kernelforge/agent/prompt_template.md`, in named
blocks; a block named `name@kind` belongs to one schedule kind. The prompt hash of a kind is the
sha256 of the shared blocks, that kind's blocks, the prompt version and the history settings, so
editing one kind's text never changes another kind's hash. The hashes are frozen in the dated line in
the agent section of `docs/search.md`, committed before the first agent run:

| Kind | prompt_hash |
| --- | --- |
| `gemm` | `37ab52d34a0211eae7b15a5b7e7779afa3e875b733663315784322e42372dd0d` |
| `attention` | `abaf7b984ead07abcafde90ddc1d6b874e047434a124961eead2d24c6188993d` |
| `moe` | `5031511af85577b24c0b431b222956caaa78ad1f2007d1548df0ee8a62da5ad5` |

Each run's log header carries the hash it ran with (`prompt_hash`); all nine GEMM logs carry the
`gemm` hash above.

Each call is one system message and one user message. The system message sets the role, the reply
format (one JSON object with exactly the keys `schedule`, `rationale` and `expected_effect`) and the
rule that the schedule names every parameter. The user message has six parts:

1. The problem: shape, dtype, epilogue and the budget of 100 proposals, a repeat of an already tried
   schedule also using one.
2. The machine: measured peak GFLOP/s and bandwidths (L1, L2, DRAM) per thread count, cache sizes
   and chip, from `results/hardware/m2.json`. No micro-kernel table and no hardware counters.
3. The schedule space: the JSON Schema of the kind's schedule model, plus the rules the schema cannot
   express (the register budget `mr*nr/4 + nr/4 + ceil(mr/4) <= 32`, what kc, mc and nc are, the
   loop-order notation, which parameters only matter in some configurations).
4. What has been tried: the 5 best and the 15 most recent trials in trial order, each with its
   status, median time, GFLOP/s, share of the NEON peak, share of the attainable roofline limit,
   which limit binds, and the modeled DRAM bytes. A trial that is not `ok` has no timing; only an
   `invalid` trial carries a reason.
5. The best kernel so far, with its timing spread (median, minimum, interquartile range, CV) and its
   roofline position.
6. The reply instruction.

The model is never shown a predicted time from the cost model.

Differences between kinds: the problem sentence, the role, the constraint block and the traffic
function behind the profile numbers (`gemm_traffic`, `traffic_attention`, `traffic_moe`). The
attention and MoE prompts were written and frozen but never used for an experiment (see "What was not
run").

Size of a call (`results/agent/spend.jsonl`, the 302, 392 and 301 calls of the nine runs per model):
mean prompt tokens 5,262 (Kimi), 5,468 (DeepSeek) and 5,989 (Qwen); mean completion tokens 5,496,
9,922 and 453. The first GEMM prompt is 5,896 characters; at trial 60 of Kimi's first run it is
16,498 (`results/agent/agent-gemm-kimi-k3.1-pro-r1.jsonl`).

## Replies, re-asks and failures

A reply that is not exactly one JSON object with the three keys, or whose schedule fails validation,
is sent back with the error text and asked again, up to twice (`max_reasks = 2`). A proposal
that is still invalid after the re-asks would be an `invalid` trial; there were none. A provider
failure (overload, timeout) is not a trial and is retried; no run recorded one (no `api_failures`
field in any of the nine headers), so none is incomplete or discarded.

| Model | Calls | Re-ask calls | Re-asks caused by an empty reply | Other re-ask causes |
| --- | --- | --- | --- | --- |
| Kimi K3.1 Pro | 302 | 2 | 0 | invalid JSON 1, missing `kind` 1 |
| DeepSeek V4 Pro | 392 | 92 | 84 | missing `kind` 6, invalid JSON 2 |
| Qwen3.8-Max | 301 | 1 | 0 | two JSON objects in one reply 1 |

(Counted from the `attempt` and `reply_text` fields of the transcripts.)

## What it cost

The ledger totals $42.5933 over 1,010 charges, against the $45.00 cap: discovery and probe $0.0037,
smoke $0.1603, the nine experiment runs $42.4293. Of the last, $39.6318 is proposal calls and $2.7975
is re-asks (`purpose` `proposal` and `reask`).

| Model | Proposal calls | Re-asks | Total | Per proposal slot (300 per model) |
| --- | --- | --- | --- | --- |
| Kimi K3.1 Pro | $19.6990 | $0.0761 | $19.7751 | $0.0659 |
| DeepSeek V4 Pro | $15.5277 | $2.7035 | $18.2312 | $0.0608 |
| Qwen3.8-Max | $4.4051 | $0.0178 | $4.4229 | $0.0147 |

Per run, proposals plus re-asks (`results/agent/spend.jsonl`, grouped by `run_id`): Kimi $6.3766,
$6.9274, $6.4711; DeepSeek $6.3044, $5.9850, $5.9417; Qwen $1.4947, $1.4674, $1.4608. The
summary's `spend_usd` (per run and per model) holds the proposal calls only and leaves the
re-asks out; they are in `reask_usd`.

Wall time. `summary.json` gives each run's wall time as the span from its first to its last charge:

| Run | Seconds | Run | Seconds | Run | Seconds |
| --- | --- | --- | --- | --- | --- |
| kimi r1 | 3,022 | deepseek r1 | 9,672 | qwen r1 | 460 |
| kimi r2 | 3,266 | deepseek r2 | 10,949 | qwen r2 | 430 |
| kimi r3 | 52,702 | deepseek r3 | 9,882 | qwen r3 | 654 |

Kimi's third run was interrupted after 13 calls and resumed the next day (the logged trials were
replayed and not charged twice), so its span contains a pause of 49,626 s between two consecutive
charges; without it the run took 3,076 s. `wall_s_log` in the summary, which starts at the log
header's `started_at`, is 3 to 111 s longer than that span. The times include the measurement of each
proposal as well as the model latency.

Per model, summing the three run spans gives 58,990 s for Kimi, 30,503 s for DeepSeek and 1,544 s for
Qwen (`wall_s_charges` of each `agent:<model>` entry). Kimi's figure is mostly the overnight pause:
its active time is 9,364 s (58,990 less the 49,626 s gap).

## Results

Best known value over every run of every method on this problem: 36.118 ms (qwen3.8-max run 3,
trial index 61; schedule hash `e0ac2b47be16...`). It is a single quiet measurement inside a window
(`window_id` `993415cad223`, 2026-12-13T11:06:04Z). The three headline windows re-measured it at
39.92 ms (the median of its window medians, `results/headline/settled.json`); see "After the
headline windows" below. Because it is taken over all methods, the agent
runs moved it from 55.70 ms, the best of the 20 random and cost-model runs, and with it the ttw
values of those runs. The 5% line is 37.924 ms. Every random and cost-model run therefore has ttw
101 (not reached within 100 trials) under the search values: their best 100-trial values are
55.70 ms and above (`summary.json`, `runs.<id>.tiers`). With the re-measured values, random seed 8
reaches the line at trial 6 ("After the headline windows").

Trials to within 5% (ttw; 101 means not reached within 100 trials, rule R12), per run, and the best
time after 25, 50 and 100 trials (ms):

| Run | ttw | Best at 25 | Best at 50 | Best at 100 | Duplicates |
| --- | --- | --- | --- | --- | --- |
| kimi-k3.1-pro r1 | 14 | 36.69 | 36.34 | 36.31 | 22 |
| kimi-k3.1-pro r2 | 4 | 36.46 | 36.46 | 36.46 | 54 |
| kimi-k3.1-pro r3 | 25 | 37.80 | 36.50 | 36.16 | 14 |
| deepseek-v4-pro-0813 r1 | 48 | 38.52 | 37.14 | 36.54 | 30 |
| deepseek-v4-pro-0813 r2 | 46 | 130.07 | 37.39 | 36.31 | 14 |
| deepseek-v4-pro-0813 r3 | 59 | 130.69 | 130.69 | 36.69 | 32 |
| qwen3.8-max r1 | 101 (> 100) | 55.54 | 54.72 | 53.22 | 49 |
| qwen3.8-max r2 | 101 (> 100) | 61.06 | 61.06 | 61.06 | 93 |
| qwen3.8-max r3 | 21 | 37.19 | 37.19 | 36.12 | 66 |

Wasted trials by category: every non-`ok` trial of the nine runs is a `duplicate` (a schedule the
run had already tried, not measured again); there are no `invalid`, `incorrect`, compile-error or
crash trials. Duplicates per model: Kimi 90, DeepSeek 76, Qwen 208 of 300 trials each.

For comparison, from the same file: the median best time over runs after 25, 50 and 100 trials is
98.63, 89.96 and 71.08 ms for random search (10 runs) and 74.38, 72.29 and 66.89 ms for the
cost-model search (10 runs); for the agents it is 36.69, 36.46 and 36.31 ms (Kimi), 130.07, 37.39 and
36.54 ms (DeepSeek) and 55.54, 54.72 and 53.22 ms (Qwen). The curves (median and quartiles across
each model's runs) are `by_method["agent:<model>"].curve_median`, `curve_q1` and `curve_q3` in
`summary.json`; `kf report` draws the same median and quartile curves from the per-run curves.

### Verdict

The rule in `docs/search.md`, applied by `kf analyze` to the ttw values above (search values;
random and cost medians are both 101):

| Model | ttw per run | Median | Runs below the random median | Helped? |
| --- | --- | --- | --- | --- |
| kimi-k3.1-pro | 14, 4, 25 | 14 | 3 | yes |
| deepseek-v4-pro-0813 | 48, 46, 59 | 48 | 3 | yes |
| qwen3.8-max | 101, 101, 21 | 101 | 1 | no |

The summary is complete (no noisy record within 2x of the best is unresolved), so these verdicts are
not marked provisional. The headline re-measure has since settled the best-known value (39.92 ms),
and the verdict is the same under it ("After the headline windows").

How to read this, without claiming more than three runs allow. The rule was met for two of the three
models. Both reached the best-known region within 59 trials in every run, where no random or
cost-model run got within 5% of it in 100 (their best 100-trial value is 55.70 ms, 54% above it,
as the search measured it; the headline windows re-measured that schedule at 40.47 ms, 1.4% above
the re-measured best, so the gap mostly disappears when the schedules are re-measured side by
side: see "After the headline windows"). The pre-registered comparison counts trials, and that is
what the verdict reports; it says nothing about why. The agent is told the machine's peaks and sees
the time and roofline position of its 5 best and 15 most recent trials, which random search does
not use at all. A large
share of the agents' trials are duplicates (90, 76 and 208 of 300 for the three models). Qwen
reached the region in one run of three, and its median ttw ties the other methods' at the
sentinel, which the rule counts as not helping.

### After the headline windows (2026-12-20)

The pre-registered rule says the verdict uses the re-measured values (`docs/search.md`, "After the
headline windows", defines them). `results/headline/settled.json` holds the ttw values and the
verdict under both readings. Against the re-measured best, 39.92 ms (the 5% line is 41.92 ms):

| Run | ttw, search values | ttw, re-measured values |
| --- | --- | --- |
| kimi-k3.1-pro r1, r2, r3 | 14, 4, 25 | 5, 3, 9 |
| deepseek-v4-pro-0813 r1, r2, r3 | 48, 46, 59 | 11, 46, 59 |
| qwen3.8-max r1, r2, r3 | 101, 101, 21 | 101, 101, 5 |
| random, 10 runs | 101 in all | 101 in nine; 6 in seed 8 |
| cost, 10 runs | 101 in all | 101 in all |

The verdict is the same under both readings: Kimi and DeepSeek helped, Qwen did not. That
agreement is not an independent confirmation. The re-measured reading re-measures only the 15
listed schedules, and every agent run that reaches the line under it does so on a schedule that was
not re-measured, at its search value, while re-measuring the best-known kernel raised the line from
37.92 to 41.92 ms. That is also why the agents' ttw values fall under this reading (Kimi r1 from 14
to 5, Qwen r3 from 21 to 5). The only random run that reaches the line, seed 8, does so on a
re-measured schedule.

What the re-measure also shows is that the search measured the methods under different conditions.
The same kernel code, flags and compiler built every kernel on every date, but the random and
cost-model runs of 2026-12-08 timed their trials back to back for hours, while the agent runs of
2026-12-12 and 12-13 waited for the model between trials. The headline windows timed the top
schedules of every method side by side:

| Schedule | Found by | Search value (ms) | Re-measured value (ms) |
| --- | --- | --- | --- |
| `e0ac2b47be16` | agent (best known) | 36.12 | 39.92 |
| `7cb0b15c37f7` | agent | 36.16 | 40.26 |
| `3040614c9438` | agent | 36.17 | 40.37 |
| `2394300165fa` | agent | 36.19 | 40.63 |
| `bb02f19b5a89` | agent | 36.23 | 40.36 |
| `7a66d0e243c4` | random | 55.70 | 40.47 |
| `a3e31c42a9b7` | random | 70.58 | 42.03 |
| `81605a9b311b` | random | 64.46 | 45.58 |
| `bde4c1850783` | random | 67.71 | 46.14 |
| `bed69f049a2d` | random | 64.20 | 48.35 |
| `1ffeef3a77d6` | cost | 59.99 | 42.77 |
| `767cd163c5f0` | cost | 58.59 | 43.71 |
| `4fa0611181fa` | cost | 59.74 | 54.99 |
| `145135b8470e` | cost | 58.87 | 55.45 |
| `43c4c4d3bf49` | cost | 60.54 | 58.12 |

The agents' schedules re-measure 10 to 12% slower than the search measured them, and every random
and cost-model schedule faster, by 4 to 40%. The likeliest cause is heat: the measurement machine
slows down under sustained load (`docs/benchmarks.md`, "Heat" and "Search conditions"). So the trial
counts above say that, under the measurements the search took, the agents' proposals crossed the 5%
line sooner. They do not show that the agents find faster kernels: re-measured side by side, the
best schedule random search found is within 1.4% of the best one overall.

### Outside-window records (ruling P45)

19 GEMM measurement records were taken after the measurement window closed, on a quiet load, with
`window_id` null (`results/measurements/gemm-2048x2048x2048-none.jsonl`, `measured_at`
2026-12-12T17:12:12Z to 17:39:56Z). By the evaluator's design a quiet load measures outside a
window (a window only lets a blocked load wait), and all 19 are `quiet=true`, so they stand as
measured unless a later quiet record of the same key replaces them (a key's effective value is its
latest quiet record). They are in three runs:

| Run | Trial indices (0-based) | Records |
| --- | --- | --- |
| deepseek-v4-pro-0813 r2 | 90, 92, 94, 99 | 4 |
| kimi-k3.1-pro r3 | 2, 3, 4, 5, 6, 8, 9, 10, 11, 12 | 10 |
| qwen3.8-max r2 | 0, 1, 6, 12, 21 | 5 |

Whether any of them set a figure, with the values as first measured (effective values from the
measurement store, the same rules as the analysis):

- Qwen r2, trial 0 (59.72 ms) was that run's best at 25, 50 and 100 trials and its run best. The run's
  ttw is 101, so for the verdict it matters only if a repeat measurement were below 37.92 ms; the
  other records of that run are 151 to 190 ms. It also sets Qwen's tier values: r2 is the highest of
  the three Qwen runs at every tier, so a repeat below 55.54, 54.72 or 53.22 ms would change the
  reported Qwen median at 25, 50 or 100 trials.
- Kimi r3, trial 12 (38.73 ms) was not a ttw-setting trial or a tier best, but it is 2.1% above the 5%
  line (37.92 ms): a repeat below the line would move Kimi r3's ttw from 25 to 13 and Kimi's median
  from 14 to 13. No verdict would change.
- No other outside-window record is the best of its run, the trial that sets its run's ttw, or a
  25/50/100 tier best. Kimi r3's ttw trial and its tier bests (trials 24, 42 and 75) and DeepSeek
  r2's (trials 23, 45 and 68, ttw set at trial 45) were measured inside a window. The outside-window
  records of those two runs (DeepSeek r2 trials 90 to 99, 37.9 to 48.2 ms; Kimi r3 trials 2 to 12,
  38.7 to 173.4 ms) are none of these.
- The best-known kernel (qwen r3, trial 61) was measured inside a window.

Those two schedules were measured again inside a measurement window (`window_id` `219cd12f03dc`,
`measured_at` 2026-12-15T07:00:06Z and 07:00:10Z, `kf eval --force`, clean tree at `b4ddac3`).
Docker Desktop, which is not part of this project, was running during that window with one idle
container. The check before the window was the 30 s quiet-load sample (0.45 other cores busy), which
counts the Docker VM's CPU; a stricter check that refused to start while Docker was running had
stopped the two nights before and was dropped. Both repeats are quiet and validated, and as the latest quiet records of their keys they replace the
first values in `summary.json`:

| Run, trial | First, outside a window (ms) | Repeat, inside a window (ms) |
| --- | --- | --- |
| qwen3.8-max r2, 0 | 59.72 | 61.06 |
| kimi-k3.1-pro r3, 12 | 38.73 | 40.22 |

Neither repeat is below the 37.92 ms line, so no ttw, median or verdict changed. Qwen r2's best at
25, 50 and 100 trials is now 61.06 ms (the table above); it is still the highest of the three Qwen
runs at every tier, so the Qwen medians at 25, 50 and 100 trials are unchanged. The other 17
outside-window records still stand as measured; `null_window_trials` is now 4 (DeepSeek r2), 9
(Kimi r3) and 4 (Qwen r2).

## Three real proposals

One per model, each the proposal that set the run's ttw, copied from the committed run logs. The
rationale and expected effect are the model's own words; they are quoted, not checked, and where
they state a number (for example a register count) the number is the model's claim.

### Kimi K3.1 Pro, run 2, trial index 3 (ttw 4)

`results/search/gemm-2048x2048x2048-none/agent-gemm-kimi-k3.1-pro-r2.jsonl`; response id
`chatcmpl-455b4ed4-d79d-40e8-b0b5-920bd956df37`; measured 36.92 ms.

```json
{"fuse_epilogue": false, "inner_order": "jr_ir", "k_unroll": 1, "kc": 512, "kind": "gemm", "mc": 128, "mr": 8, "nc": 2048, "nr": 12, "outer_order": "jc_pc_ic", "pack_a": true, "pack_b": true, "partition": "tiles2d", "prefetch": "ab", "prefetch_distance": 4, "threads": 8}
```

> Retain the strong 8x12 register-resident kernel and single-step k loop, which reached 77.7% of
> peak, while doubling kc. This halves the number of k-panel passes from eight to four, reducing
> repeated C updates and packing/loop overhead. The per-microkernel packed A and B panels still fit
> comfortably in L1, and the larger packed blocks remain suitable for L2.

Expected effect: "Lower DRAM traffic and less outer-loop overhead than the 40.22 ms best trial,
potentially increasing throughput beyond 427 GFLOP/s without changing the efficient microkernel."

### DeepSeek V4 Pro, run 2, trial index 45 (ttw 46)

`results/search/gemm-2048x2048x2048-none/agent-gemm-deepseek-v4-pro-0813-r2.jsonl`; response id
`chatcmpl-e21d63e7-56f3-4d41-aaa2-2157f1f64933`; measured 37.39 ms.

```json
{"fuse_epilogue": false, "inner_order": "ir_jr", "k_unroll": 2, "kc": 512, "kind": "gemm", "mc": 128, "mr": 8, "nc": 2048, "nr": 12, "outer_order": "jc_pc_ic", "pack_a": true, "pack_b": true, "partition": "tiles2d", "prefetch": "ab", "prefetch_distance": 4, "threads": 8}
```

> The current best uses k_unroll=8 with an 8x12 micro-kernel, which leaves only 3 NEON registers
> beyond the C tile overhead. A smaller k-unroll should reduce register pressure and spilling in the
> micro-kernel while keeping the same large cache blocks.

Expected effect: "Lower register pressure and fewer spill reloads in the inner loop may improve FMA
issue rate, though less k-level ILP could offset some of that. Expect a modest speedup if the
current kernel is spill-bound."

### Qwen3.8-Max, run 3, trial index 20 (ttw 21)

`results/search/gemm-2048x2048x2048-none/agent-gemm-qwen3.8-max-r3.jsonl`; response id
`chatcmpl-405a628d-e869-4c89-a397-d58a1ca9e967`; measured 37.19 ms.

```json
{"fuse_epilogue": false, "inner_order": "jr_ir", "k_unroll": 1, "kc": 512, "kind": "gemm", "mc": 128, "mr": 8, "nc": 1024, "nr": 8, "outer_order": "jc_pc_ic", "pack_a": true, "pack_b": true, "partition": "tiles2d", "prefetch": "off", "prefetch_distance": 2, "threads": 8}
```

> Best so far (trial 17) is compute-bound at 81.3% of NEON peak with kc=256; the likely remaining
> bottleneck is instruction mix: at kc=256 each micro-kernel call runs only 256 k-steps (64 outer
> iterations of the 8x8 FMA block), so pointer updates, branch/loop overhead and A/B pointer
> arithmetic are a large fraction of issue slots, and k_unroll=2 already proved harmful (trials 6,
> 19). Doubling kc to 512 doubles the inner-loop length per call, amortizing that overhead and
> letting the pipeline stay saturated on the FMA unit. Packed B is 512x1024x4B = 2 MB, which still
> fits the shared 16 MB L2 alongside each core's packed A (128x512x4B = 256 KB), so A/B reuse is
> preserved and DRAM traffic should stay near the current ~352 MB. Keeping nc=1024 and tiles2d (both
> proven in trials 9/17) and prefetch off (trial 17 beat prefetch=ab) keeps L2 hit rate high and
> avoids useless prefetch instructions.

Expected effect: "Lower loop/pointer overhead per FMA raises effective throughput toward ~85% of peak
(median ~36.5-37.5 ms vs 38.4 ms); DRAM bytes remain ~352 MB since L2 still holds the working set; if
kc=512 causes L2 contention the trial will at least isolate kc as the limiting factor versus
micro-kernel overhead."

## What was not run

The attention and MoE agent runs were not run. Spec section 7.4 makes them budget-gated, and the nine
GEMM runs used $42.59 of the $45 cap, leaving $2.41, which does not cover three further 100-trial
runs of any of the three models (the cheapest, Qwen, cost $1.4608 to $1.4947 per GEMM run; a Kimi or
DeepSeek run costs about $6). Their prompts, hashes and kinds exist and are frozen, but there is no
result for them. The model that `select_followup_model` would have chosen from the GEMM ttw values is
`kimi-k3.1-pro` (median 14 against 48 and 101).

On 2026-12-16 a $25 addition to the budget for three Kimi runs on attention was approved and then
withdrawn before any call, because the remaining credit, which other projects share, did not cover
it (`docs/design/0006-agent.md`). No attention or MoE agent run exists; the agent comparison is
GEMM only.

## Reproducing the analysis

`kf analyze --problem gemm` reads the committed logs, the measurement store and the ledger and
rewrites `summary.json`; it times nothing and calls no model. A search with
`kf search --method agent` needs the key in `DO_MODEL_ACCESS_KEY`, spends money, and is refused with
the replay backend: an experiment never runs on recorded replies. The replay backend serves the tests
and `tests/py/cassettes/agent_smoke.jsonl`.
