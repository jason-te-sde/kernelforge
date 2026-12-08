# 0002: The schedule spaces

Status: accepted. The GEMM space was frozen before the first GEMM search experiment
(`results/space/gemm.json`); the attention spaces are frozen before the first attention one
(`results/space/attention.json`, `results/space/attention_unfused.json`); the MoE space is frozen
before the first MoE one (`results/space/moe.json`).

## Value sets (GEMM)

| parameter | values |
| --- | --- |
| `mr`, `nr` | 4, 8, 12, 16 each, with `mr*nr/4 + nr/4 + ceil(mr/4) <= 32` |
| `kc` | 64, 128, 192, 256, 384, 512 |
| `mc` | 32, 64, 96, 128, 192, 256 (used rounded down to a multiple of `mr`, see below) |
| `nc` | 256, 512, 1024, 2048, 4096 |
| `outer_order` | the six orders of jc, pc, ic, outermost first |
| `inner_order` | `jr_ir`, `ir_jr` |
| `pack_a`, `pack_b` | on, off |
| `k_unroll` | 1, 2, 4, 8 |
| `prefetch` | `off`, `a`, `b`, `ab` |
| `prefetch_distance` | 1, 2, 4 |
| `threads` | 1, 2, 4, 6, 8 |
| `partition` | `rows`, `cols`, `tiles2d` |
| `fuse_epilogue` | on, off |

The register budget counts the accumulators (`mr*nr/4` vectors), the B vectors (`nr/4`) and the A
vectors (`ceil(mr/4)`) against the 32 NEON registers.

## Canonicalisation

Schedules that compile to the same kernel share one representative, so they get one hash:

- `prefetch == "off"` sets `prefetch_distance = 1`;
- `threads == 1` sets `partition = "rows"`;
- a problem whose epilogue is `none` sets `fuse_epilogue = false`.

The schedule hash is the sha256 of the sorted, compact JSON of the canonical schedule.

## Sampling (rule R8)

Each parameter is drawn independently and uniformly from its value set. A tuple over the register
budget is rejected and redrawn. The two problem-independent canonicalisations are applied, and the
caller deduplicates, which gives sampling without replacement.

## Meanings fixed here

- `prefetch_distance` is counted in packed k steps: the micro-kernel prefetches the A and B data
  of step `k + distance` while it computes step `k`.
- Compile flags: `-std=c++20 -O3 -DNDEBUG -fPIC -shared -fno-exceptions -fvisibility=hidden`, the
  project warning set with `-Werror`, and `-I<repo>/include`. Never `-ffast-math`, `-march` or
  `-mcpu`: the baseline is armv8-a NEON, so the same source means the same thing on every arm64
  machine. Stored flags replace the repository root with `<repo>`.
- Each task (thread) packs its own A and B blocks into a private slice of the workspace (rule R7).
  There is no cross-thread shared packing: it keeps the kernel deterministic and simple, and the
  cost model counts the redundant packing. The workspace is `threads * task_bytes` plus 128 bytes
  of alignment slack, and 0 when neither operand is packed.
- Tasks: `rows` splits M into chunks rounded up to a multiple of `mr`, `cols` splits N into
  multiples of `nr`, and `tiles2d` uses a `gr x gc` grid where `gr` is the largest divisor of the
  thread count not above its square root. A task with no work returns at once.

- Block extents: the kernel uses `mc_eff = max(mr, mc - mc % mr)` and
  `nc_eff = max(nr, nc - nc % nr)`, so a partial tile occurs only at the edge of the matrix, never
  inside a cache block. A schedule whose `mc` or `nc` is not a multiple of `mr` or `nr` therefore
  aliases to the rounded value: for example `mr=12, mc=32` and `mr=12, mc=24` build the same
  kernel with different schedule hashes. The pack buffers and the workspace follow `mc_eff` and
  `nc_eff`. The generator version stays "1" because no experiment predates this rule.

## Freezing

`freeze(kind, root)` writes `results/space/<kind>.json` with the value sets, the rules version and
the space hash, and refuses to overwrite a file whose hash differs. Adding a kind adds entries and
never touches another kind's, and a frozen kind's rules version is never bumped.

## Attention

The fused kernel and the unfused baseline are two kinds with their own value sets, rules version
and frozen file. Both versions are "1".

### Fused (`attention`)

| parameter | values |
| --- | --- |
| `br` | 8, 16, 32, 64, 128 (query rows per block) |
| `bc` | 16, 32, 64, 128, 256 (key/value rows per block) |
| `mr`, `nr` | 4, 8, 12, 16 each, with the same register budget as GEMM |
| `exp_impl` | `libm`, `neon_poly` |
| `k_unroll` | 1, 2, 4 |
| `kv_prefetch` | off, on |
| `threads` | 1, 2, 4, 6, 8 |
| `partition` | `heads`, `q_blocks`, `heads_x_q_blocks` |

Canonicalisation: `threads == 1` sets `partition = "heads"`. The causal mask belongs to the
problem, not the schedule: a key block that is fully masked for a q block is never visited.

Meanings fixed here:

- `partition`: `heads` gives head h to task `h mod T`; `q_blocks` splits the q blocks of every
  head into T contiguous runs; `heads_x_q_blocks` numbers the (head, q block) pairs head by head
  and splits them into T contiguous runs. A task with no work returns at once.
- `mr` x `nr` is the register tile of both products. Q is read in place (unpacked rows of the
  micro-kernel's A operand); K^T and V are packed into panels of `nr` columns by `pack_b_transposed`
  and `pack_b`. A tile that is not whole (a block edge, a head dimension that is not a multiple of
  `nr`) is computed by plain loops from the raw operands, so the packed panels only ever hold whole
  tiles.
- `kv_prefetch` asks for every 128-byte line of the next key and value block (two per row at
  `d = 64`) while the current block is computed. `k_unroll` is the micro-kernel's.
- The workspace of one task is `br*bc + br*d + 2*br + 2*bc*d` floats (scores, accumulator, row max
  and sum, packed K and V), rounded up to 128 bytes and not shared with another task (rule R7),
  plus 128 bytes of alignment slack in all.
- `exp_impl = neon_poly` replaces `std::exp` by the polynomial of `exp.h`, whose relative error
  is at most 4.8e-7. Softmax is the only place either is used.

### Unfused baseline (`attention_unfused`, rule R6)

A schedule is `{"kind": "attention_unfused", "gemm": <GEMM schedule>}`; its space is the GEMM
value sets without `fuse_epilogue` (the products have no epilogue, so the flag is pinned to true
in the canonical form). The kernel runs one head at a time: `S = Q K^T`, a NEON softmax pass over
the rows of S with libm exp, then `O = P V`, all on the `threads` tasks of the GEMM schedule. The
blocking, loop order, k unroll and prefetch of the schedule apply to both products. The product
`Q K^T` always packs both operands, whatever `pack_a` and `pack_b` say, because K^T is read
through `pack_b_transposed` and a partial tile of an unpacked A would need a raw transposed B; the
flags apply to `P V`. The workspace holds the head's L x L scores and the packing slices of both
products.

Its schedule is found by its own 100-trial random search (seed 0) on the attention problem, so the
baseline gets the same tuning effort as one run of the fused kernel's search.

### Sampling

As for GEMM (rule R8), per kind: each parameter independently and uniformly, over-budget register
tiles redrawn, canonicalisations applied. A sampled unfused schedule nests its GEMM parameters
under `gemm`.

## MoE (`moe`)

One kind with its own value set, rules version ("1") and frozen file. The grouped GEMMs take the
GEMM values and constraints for their blocking; the loop order, packing and prefetch of the GEMM
space are not parameters here, because the algorithm fixes them (below).

| parameter | values |
| --- | --- |
| `mr`, `nr` | 4, 8, 12, 16 each, with the GEMM register budget |
| `kc` | 64, 128, 192, 256, 384, 512 |
| `mc` | 32, 64, 96, 128, 192, 256 (used rounded down to a multiple of `mr`) |
| `nc` | 256, 512, 1024, 2048, 4096 (used rounded down to a multiple of `nr`) |
| `k_unroll` | 1, 2, 4, 8 |
| `threads` | 1, 2, 4, 6, 8 |
| `partition` | `by_expert`, `by_tiles` |
| `fuse_gating` | on, off |
| `fuse_gelu` | on, off |
| `fuse_combine` | on, off |

Canonicalisation: `threads == 1` sets `partition = "by_expert"` (one task walks the same item list
either way). The space was not adjusted when its generator was finished: the values are the ones
of spec section 5.3.

Meanings fixed here:

- **Phases.** The kernel runs five phases, each one `parallel_for` over the tasks (a barrier
  separates them): gating, routing, the two grouped products, and the combine. Unfused variants
  add a pass each: the logits of an unfused gating are written to the workspace and read back by a
  second pass that selects the top k; an unfused GELU is a pass over H; an unfused combine is a
  pass that scales and scatters Y to the slot rows.
- **Gating** is `logits = x W_gate + bias` in fp32, one fused multiply-add per term with the k
  loop in increasing order; the top k by
  value, ties to the lower expert number; weights `exp(l_s - l_0) / sum_t exp(l_t - l_0)` over
  the chosen logits, computed in double and rounded once. The entry point instantiates `top_k` of
  1 to 4 and returns status 3 for any other (and for more than 64 experts or `top_k > experts`).
- **Routing** is one task: a counting sort of the `(token, slot)` entries by expert, stable by
  token index. Expert e owns rows `offsets[e] .. offsets[e + 1]` of the grouped matrices.
- **Items.** A product is cut into items: an `mc x nc` block of one expert's output with the whole
  K loop inside it (no split-K). `by_expert` gives expert e to task `e mod T`; `by_tiles` lists
  the items of every expert, expert by expert, and gives each task a contiguous run of `ceil(N/T)`
  of them. Both operands are always packed, by `pack_a` and `pack_b`, into the task's private
  slice of the workspace (rule R7); a partial tile uses the packed partial micro-kernel.
- **Fusions.** `fuse_gelu` applies GELU to each tile of H when its K loop ends, in the cache.
  `fuse_combine` keeps the item's block of C in the task's workspace, and when the K loop ends it
  writes `w * row` to row `token * top_k + slot` of the slot buffer, so Y never reaches memory.
  `fuse_gating` computes a token's logits and its top-k softmax in one pass.
- **Combine.** `y[t] = slot[t, 0] + slot[t, 1] + ...`, in slot order, whatever the schedule
  (rule R5). Every output element is computed by one task with an operation order that does not
  depend on the task count, so `y`, `topk_idx` and `topk_w` are bit-identical for any `threads`
  and either partition; `tests/py/test_codegen_moe.py` asserts it.
- **Workspace.** Sections, each rounded up to 128 bytes: the offsets `(E + 1) * 8` bytes, the
  permutation `T k * 4`, the grouped rows of x `T k d * 4`, H `T k d_ff * 4` and the slot buffer
  `T k d * 4`; the logits `T E * 4` when the gating is not fused and Y `T k d * 4` when the
  combine is not; then per task the packed A block (`mc_eff * kc` floats), the packed B block
  (`kc * nc_eff` floats) and, with `fuse_combine`, the block of C (`mc_eff * nc_eff` floats), each
  rounded up to 128 bytes; plus 128 bytes of alignment slack.
- **Flaws.** `moe_drop_overflow_tokens` (in `moe.h`: `route` is given a capacity of
  `ceil(T k / E)` per expert and drops the rest, whose slot rows are zero) and
  `topk_unstable_tie` (in `topk.h`: a later expert wins a tie) are the MoE ones; the GELU and
  `pack_b` flaws of the headers it includes are in its closure too. A generator refuses a flaw its
  kernel does not contain.

### Sampling

As for GEMM (rule R8): each parameter independently and uniformly, over-budget register tiles
redrawn, `threads == 1` canonicalised.
