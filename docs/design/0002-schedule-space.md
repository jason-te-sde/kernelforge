# 0002: The GEMM schedule space

Status: accepted. Frozen before the first GEMM search experiment (`results/space/gemm.json`).

## Value sets

| parameter | values |
| --- | --- |
| `mr`, `nr` | 4, 8, 12, 16 each, with `mr*nr/4 + nr/4 + ceil(mr/4) <= 32` |
| `kc` | 64, 128, 192, 256, 384, 512 |
| `mc` | 32, 64, 96, 128, 192, 256 (need not be a multiple of `mr`) |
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

## Freezing

`freeze(kind, root)` writes `results/space/<kind>.json` with the value sets, the rules version and
the space hash, and refuses to overwrite a file whose hash differs. Adding a kind adds entries and
never touches another kind's, and a frozen kind's rules version is never bumped.
