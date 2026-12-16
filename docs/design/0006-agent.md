# 0006: An LLM agent on hosted open models, compared on equal terms

Status: accepted.

## Context

The project asks whether an LLM that reads a profile and proposes schedules finds good kernels
faster than random search and the cost-model search. The comparison is only worth reading if the
agent gets the same trial budget as the others, if its cost is bounded, if its transcripts can be
inspected, and if "helped" is defined before any result exists. The money is a fixed pool of credits,
capped at $45 in total; the cap was raised to $67.59 on 2026-12-16 (amendment below).

## Decision

- **Hosted open models through the OpenAI-compatible endpoint.** The agent calls Kimi K3.1 Pro,
  DeepSeek V4 Pro and Qwen3.8-Max at `https://inference.do-ai.run/v1/chat/completions`, with one
  plain HTTP client and no vendor SDK. The credits can only be spent there, the three models differ
  enough in style to make a per-model verdict worth reporting, and a plain client keeps the request
  body (model, messages, one extra parameter) fully visible. The key comes from the environment
  and appears only in the Authorization header.
- **Live and replay backends; an experiment refuses replay.** `LiveBackend` makes the calls and
  retries overload and timeouts with backoff; `ReplayBackend` serves recorded replies in order. An
  agent run that writes experiment results raises `ExperimentRequiresLiveModel` when given a replay
  backend. Replay exists for tests and for the smoke cassette, where it makes the pipeline checkable
  on CI without a key; it must never produce a result that looks like a measurement of a model.
- **A spend ledger with a hard cap.** `SpendLedger` is an append-only JSONL file, `results/agent/spend.jsonl`,
  one line per charge. The file is the state, so two processes agree. Before every call the runner
  checks that the total plus a per-call estimate stays under the cap (`CAP_USD`), and a call after
  2026-12-21T23:59:59-08:00 is refused. A charge is deduplicated by the provider's response id, so a
  resumed run that re-reads its transcript cannot pay twice, and a live reply whose id is missing or
  already in the ledger is refused. The estimate is a conservative per-model constant until 50
  proposals of the model are measured, then 1.1 times the measured mean.
- **Per-kind prompts, frozen by hash before any run.** All text the model reads is in named blocks
  of `prompt_template.md`; the hash of a kind covers the shared blocks, its own blocks, the version
  and the history settings. The hashes of `gemm`, `attention` and `moe` are written into
  `docs/search.md` before the first agent run, and each run's header carries the hash it used, so a
  later edit to the wording cannot be passed off as the experiment's prompt.
- **Equal trial budgets and round-robin rounds.** A run is 100 trials, as for the other methods; a
  repeat of an earlier proposal is a trial, and a provider failure is not. Rounds go through the
  models in turn (round 1 of each, then round 2), so a cut-off leaves every model with the same
  number of finished runs, and a round the cap interrupts is marked `discarded` and excluded.
- **The verdict is pre-registered.** `agent_helped` in `python/kernelforge/search/verdict.py`, quoted
  in `docs/search.md`: the agent's median ttw is below both the random median and the cost-model
  median, and at least two agent runs are below the random median. `kf analyze` applies it per model
  and reports every raw value; there is no second metric and no significance test.
- **One request-parameter setting for all models (ruling P43).** Every model gets `max_tokens: 16384`
  and nothing else. At 4096, DeepSeek used its whole budget on reasoning and returned an empty reply
  in 3 of 5 smoke calls, which would have scored a parameter of ours, not the model.

## Consequences

- The agent's cost is real and was larger than the plan assumed for DeepSeek: 392 calls for 300
  proposals, because 84 replies were still empty at the 16384 cap and were re-asked. The cap, the
  estimate and the ledger bound that cost; they do not remove it. Nine GEMM runs cost $42.59 of the
  $45 cap, which left no budget for the attention and MoE runs (`docs/agent.md`).
- Transcripts, logs and the ledger are committed, so every proposal is inspectable and every number
  in `docs/agent.md` can be recomputed; the models' replies cannot be reproduced, only replayed.
- The same prompt text for three models favours none, but it is not tuned to any: a model that
  would do better with another format is not given the chance.
- Runs resume from their logs and transcripts. A run that is stopped (a closed window, a pause)
  continues without a repeated call, at the price of a transcript file per run.
- The per-model verdict rests on three runs each. It can say that a model met the rule, not that it
  will again.

## Amendment (2026-12-16)

After the nine GEMM runs, with $2.41 of the $45 left, the user added $25 for further agent runs. The
cap (`CAP_USD`) is now $67.59: the $42.5933 already spent plus at most $25. That covers the three
runs of one problem with `kimi-k3.1-pro`, the model the pre-registered follow-up rule chooses (about
$6.4 to $6.9 per run on GEMM), and not a second problem. It was spent on attention, the first of the
two in the experiment table of `docs/search.md`; MoE agent runs stay not run. The choice was made and
committed before any attention agent call. Nothing else in this ADR changes: the same per-call check,
deadline, deduplication and round rules apply, and a round the new cap interrupts is still
`discarded`.

## Alternatives rejected

- **A vendor SDK or a proprietary model:** the credits are for the hosted open models, and a second
  provider would need its own spend control.
- **Replay as a fallback for a failed call:** a result then mixes recordings with live behaviour, and
  nothing in the log would say which.
- **A soft budget (warn, not stop):** a loop that retries on a bad reply can spend the pool in an
  hour; a cap that raises is the only one that holds.
- **Tuning the prompt or the parameters per model:** any gain would be a result of the tuning effort,
  not of the model, and the effort would be unequal.
- **Unequal trial budgets, or a budget in dollars:** the comparison is in trials, as for random and
  cost-model search; a dollar budget would reward the cheapest model for being cheap.
- **A different success rule after seeing results:** the rule was committed first for exactly this
  reason.
