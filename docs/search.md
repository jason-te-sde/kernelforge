# Search experiments: pre-registration

This file is committed before the first search experiment exists. Nothing below changes after
results exist, except the "Machine time" section, which records what the runs cost. A change to
anything else would be a new pre-registration, committed before the runs it governs, and the
results of the earlier plan stay in the repository.

## Question

On a fixed GEMM schedule space, how many trials does each method need to find a kernel within 5%
of the best one known, and does an LLM agent need fewer than random search and cost-model search?

## The space

The GEMM schedule space is frozen in `results/space/gemm.json`:

- kind `gemm`, rules version `1`
- space hash `f56f3ab9a9193196fda20a48443348c479a368c3772e1ce962b08e1b61803e35`

Every search log header carries the hash of the space it ran on. `kf analyze` and every analysis
function refuse a log whose hash differs from the frozen file.

## Methods

- **random**: every parameter is drawn independently and uniformly from its value set, tuples over
  the register budget are rejected, and schedules are drawn without replacement (rule R8).
- **cost**: each trial draws 2,000 random valid schedules, drops those already measured in this
  run, and measures the one with the lowest predicted time (ties go to the lowest schedule hash).
  With probability 0.1 the trial is a random unseen schedule instead. Every 10 trials the two
  model coefficients are refit on this run's own measured trials (rule R13). The model is described
  in `docs/cost-model.md`.
- **agent**: three models, described below. Out of scope until the agent runner exists; its plan is
  fixed here.

*Frozen 2026-12-11 before any agent run: prompt_hash("gemm") =
37ab52d34a0211eae7b15a5b7e7779afa3e875b733663315784322e42372dd0d, prompt_hash("attention") =
abaf7b984ead07abcafde90ddc1d6b874e047434a124961eead2d24c6188993d, prompt_hash("moe") =
5031511af85577b24c0b431b222956caaa78ad1f2007d1548df0ee8a62da5ad5; models kimi-k3.1-pro,
deepseek-v4-pro-0813, qwen3.8-max; request parameters max_tokens 16384, the same for every model.*

All three start from an empty history.

## Budgets and trial accounting

- One run is 100 trials. The 25- and 50-trial tiers are prefixes of the same run and cost nothing
  extra.
- A trial is one proposal slot, whatever happens to the proposal: measured, a repeat of a schedule
  already tried in this run (`duplicate`, not measured), invalid, a compile error, a crash, or
  incorrect. Wasted trials are counted by status.
- Random and cost-model search never propose a schedule they have already tried, so they have no
  duplicates by construction. An agent may repeat itself, and each repeat counts.
- Provider failures (overload, timeouts) are not trials; they are retried. A run in which more
  than 5% of calls failed is marked incomplete.
- A run that is stopped (a closed measurement window, a pause) resumes from its log. The resumed
  run is the run that was never stopped: the method is replayed over the logged trials and must
  reproduce each logged proposal exactly, or the runner refuses to continue.

## Experiments

| Operator | Random | Cost model | Agent |
| --- | --- | --- | --- |
| GEMM 2048x2048x2048 (`gemm`) | seeds 0-9 | seeds 0-9 | 3 models x 3 runs |
| Fusion pair on `gemm_mlp` (512x4096x1024, bias+GELU) | none | seed 0, `fuse_epilogue=true` and `fuse_epilogue=false` | none |
| attention primary | seeds 0-9 | seeds 0-9 | 1 model x 3 runs |
| MoE primary | seeds 0-9 | seeds 0-9 | 1 model x 3 runs |

- Random and cost-model runs on GEMM use seeds 0 to 9, one run per seed.
- Agent runs are round-robin: round 1 of each of the three models, then round 2 of each, then
  round 3. If the budget runs out, the models have the same number of finished runs, give or take
  one unstarted round. A round cut short by the spending cap is void: it is excluded from the
  verdict and reported as such.
- The attention and MoE agent model is chosen by a rule fixed now: the model with the smallest
  median trials-to-within-5% (below) on the GEMM runs. A tie goes to the model with the cheaper
  single proposal.
- Attention and MoE agent runs are dropped if they cannot start by 2026-12-19. Attention and MoE
  schedule spaces are frozen and pre-registered in their own tasks, before their first run.

**After the results (2026-12-13).** A dated record of what was not run, added in place; it changes no
rule above. The attention and MoE agent runs were not run, because the remaining budget ($2.41 of
the $45 cap) did not cover them. The rule above would have chosen `kimi-k3.1-pro`, whose median
trials-to-within-5% on the GEMM runs is 14 (deepseek-v4-pro-0813 48, qwen3.8-max 101).

**Budget added, then withdrawn (2026-12-16, before any attention agent call).** A second dated
record, added in place; it changes no rule above. $25 more was approved for three `kimi-k3.1-pro`
runs on attention, but the remaining credit, which other projects share, did not cover it, and the
extra was withdrawn before any call (`docs/design/0006-agent.md`). The attention and MoE agent runs
are not run; the cap stays at $45.

The commands are `kf search --method random|cost --problem <key> --seed <n> [--fix name=value]`;
logs go to `results/search/<problem_id>/<run_id>.jsonl`, and run ids are
`<method>-<problem key>-s<seed>` with `-fix-<name>-<value>` for each fixed parameter.
*Amended 2026-12-08 before any attention experiment: when `--kind` names a kind other than the
problem's default, the run id also carries `-kind-<kind>` after the seed, so the unfused attention
baseline (`--problem attention --kind attention_unfused`) never shares a log with the fused
runs.*

## Definitions

- **Effective time** of a schedule: the median time of its effective measurement record, where the
  effective record of a measurement key is its latest `quiet=true` record, else its latest record
  (rule R11). Only `status=ok`, `quiet=true` effective times enter any figure or verdict. A trial
  whose only timing is noisy has no value until it is re-measured.
  *Amended 2026-12-08 before any experiment: the sentence "Only `status=ok`, `quiet=true`
  effective times enter any figure or verdict" is replaced by the rule of the measurement protocol
  (design section 3.3). The best known time is computed from quiet records only. A trial's value is
  then its effective quiet time when it has one; otherwise its noisy `ok` time when that time is
  more than 2x the best known time (the load it was measured under cannot move it within 5% of the
  best), flagged noisy in the summary; otherwise it has no value. A noisy time within 2x of the
  best known time must be measured again first, and a summary written while any such record is
  unresolved is marked incomplete (`complete: false`, with the count).*
- **Best known**: the lowest effective time among every schedule tried by any run of any method on
  that operator and shape. Ties go to the lowest schedule hash.
- **Curve**: the best effective time so far after each trial.
- **Trials to within 5% (ttw)**: the number of trials after which a run's best time is at most
  1.05 times the best known time. A run that never gets there scores the integer sentinel `101`
  (rule R12), reported as "> 100" in prose.
- **Tiers**: the best time after the first 25, 50 and 100 trials of each run.
- **Rank agreement**: Spearman correlation and top-10 overlap between predicted and measured times
  over each run's measured trials, for the frozen model (all coefficients 1) and for the model
  refit on that run's trials.

Reported for every method: the raw per-run values, the median and the quartiles of the curve
across seeds, the wasted trials by status, the cost in money and wall-clock time. No significance
tests are claimed; the samples are small and every raw value is listed.

## Verdict: did the agent help?

Judged per model and per operator, on the ttw values of that model's finished runs against the
ttw values of the random runs and the cost-model runs. The rule is the code in
`python/kernelforge/search/verdict.py`, quoted:

> `agent_helped(agent, random, cost)` is true iff both:
> `median(agent) < median(random)` and `median(agent) < median(cost)`;
> and at least two agent runs are faster than the median random run:
> `sum(a < median(random) for a in agent) >= 2`.

If the rule is not met, the write-up says the agent did not help. There is no second chance, no
different tolerance and no other metric that substitutes for it.

### After the headline windows (2026-12-20)

This note defines what "the verdict uses the re-measured values" means once the three headline
windows exist. It adds to the rule above and changes none of it.

- The value of a kernel in the plan is the median of its three window medians. A kernel that was
  not timed quietly in every window has no value and is left out.
- The best known kernel of a problem is the listed kernel with the lowest value; ties go to the
  lower schedule hash. Its value is the best known time.
- A trial counts at the value of its schedule when the schedule is listed, and at its pre-headline
  search value otherwise: the latest quiet `ok` record of each key that is not a headline record,
  the lowest over the keys.
- Trials-to-within-5% (ttw) is then read against that best known time, with the same 101 sentinel,
  and `agent_helped` gives the verdict unchanged.

Two readings of the ttw values therefore exist: the search-only reading of the committed
`summary.json` files (every value from the search, best known among the tried schedules) and the
re-measured reading above. The verdict is reported under both, side by side, and a difference
between them is stated in the write-up. `results/headline/settled.json` holds both.

## Noisy timings and the re-measure rule

Search measurements are taken with the quiet gate on and inside measurement windows. A window can
still yield some `quiet=false` records. Before the analysis:

- every noisy `ok` record whose time is within 2x of the best known time is measured again, with
  the truncation threshold off, until it has a quiet record or its window closes; records more than
  2x slower cannot be the best kernel and are left alone;
- if calibration found noise too large to judge by (`remeasure_all_noisy` in
  `results/hardware/quiet.json`), every noisy `ok` record is measured again;
- the best known kernel and the top five of each method are then re-measured again, interleaved,
  in the headline windows, and the verdict uses the re-measured values.

`kf analyze --problem <key> --remeasure` works through this queue.

## Machine time

To be filled after the runs, from the measured numbers. Planning estimate before any run:
2,000 GEMM trials plus 2 fusion-pair runs of 100 trials, at roughly 5 to 15 seconds each (compile
of a new kernel, validation, timing), which is 3 to 9 hours of machine time and one to three
3-hour windows.

Measured on 2026-12-08 (PST), repo commit `7512511`, from the window script's timestamps. The
estimate column applies the 5 to 15 second planning rate above to each item.

| Item | Estimate | Measured |
| --- | --- | --- |
| GEMM random, 10 runs | 1.4 to 4.2 h | 2 h 55 min (10.5 s per trial; 897 of 1,000 trials truncated) |
| GEMM cost, 10 runs | 1.4 to 4.2 h | 1 h 23 min (5.0 s per trial; 183 of 1,000 trials truncated) |
| Fusion pair | 17 to 50 min | 12.5 min (3.8 s per trial) |
| Re-measure queue | not estimated | 1 record (on `gemm_mlp`), under 15 s |
| Windows used | 1 to 3 | 2 chained windows, 02:17 to 06:49, 4 h 32 min in all, including a 1.5 min micro-kernel table |

Random search is twice as slow per trial as cost-model search, even though it truncates more,
because it draws more slow kernels (213 of its 1,000 trials are single-threaded, against 11) and
each one still runs three untimed warm-ups and three timed runs before the truncation check.

Attention and MoE, measured on the night of 2026-12-08 to 12-09 (PST), repo commit `f1f999f`, from
the window script's timestamps. No estimate was made for these before the runs. A schedule a run
proposes again, in the same or another run, is served from the measurement store, which is why
the store holds 1,340 attention records for 2,100 trials and 1,784 MoE records for 2,000.

| Item | Measured |
| --- | --- |
| exp throughput table (`kf exp-throughput`) | 2 s |
| Attention random, 10 runs | 40.7 min (2.4 s per trial; 973 of 1,100 random trials truncated, unfused run included) |
| Attention cost, 10 runs | 11.7 min (0.7 s per trial; 250 of 1,000 trials truncated) |
| Unfused attention baseline, 1 random run | 4.8 min |
| MoE random, 10 runs | 59.6 min (3.6 s per trial; 751 of 1,000 trials truncated) |
| MoE cost, 10 runs | 41.9 min (2.5 s per trial; 277 of 1,000 trials truncated) |
| Re-measure queue | attention 1 record (7 s), MoE 15 records (31 s) |
| Windows used | 2 chained windows, 22:16 to 00:55, 2 h 39 min in all |
