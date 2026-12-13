# Contributing

Thanks for looking. This is a small project with strict rules about evidence, so a few of them are
worth reading before you open a pull request.

## Set up

kernelforge builds on arm64 only: Apple silicon macOS and arm64 Linux. You need CMake 3.25 or newer, Ninja,
a C++20 compiler (Apple clang, GCC 14 or clang 18), and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
cmake --preset dev
cmake --build --preset dev
ctest --preset dev
uv run --locked pytest -q -m "not live"
```

`docs/testing.md` says what each layer of tests covers. No model key is needed for any of it.

## Before you push

```bash
bash scripts/preflight.sh
```

It runs the checks that CI runs, in one pass, and lists every stage that failed. `--list` shows the
stages and `--only <stage>` runs one. A pull request needs a green CI run, and the preflight is how
you find out locally first. It builds with sanitizers and compiles many kernels, so it takes a
while and it uses the machine heavily; do not run it while you are taking measurements.

## Rules

- **Tests come first.** A change to behaviour starts with a test that fails for the right reason,
  and the commit history shows the failing test before the code that fixes it. A fix for a bug
  needs a test that fails without the fix.
- **English only.** Code, identifiers, comments, documents, commit messages, issues and error
  messages. `scripts/check-hygiene.sh` rejects any CJK character in a tracked file or a commit
  message.
- **No credit lines.** The hygiene check also rejects authorship credit of any kind in files and
  commit messages: no co-author trailer, and no line that says what produced a change.
- **No absolute paths** in tracked files, result files included: paths are relative to the
  repository root (`scripts/check-hygiene.sh` enforces this). Keep email addresses out of tracked
  files too; that one is a convention, and no script checks it.
- **Layering.** Kernels (`include/kf/kernels`) include only the standard library, `<arm_neon.h>` and
  other kernel headers. Library code never writes to stdout or stderr. Kernels never call BLAS,
  Accelerate, oneDNN, XNNPACK or PyTorch (`scripts/check-layering.sh`, `scripts/check-objects.sh`).
- **Warnings are errors.** The warning set is in `cmake/KfWarnings.cmake`. Format C++ with
  `clang-format` and Python with `ruff` (`uv run --locked ruff format .`).
- **Errors.** C++ runtime and harness code throws `kf::Error` with a message that names the input
  at fault. Python raises `ValueError` subclasses for bad caller input and `AssertionError`
  subclasses for a broken internal invariant.

## Results are evidence

- A number in the README or a document must sit in a marked span that
  `scripts/check-readme-numbers.sh` can check against a committed result file. Do not type a
  number from memory.
- Measurements are taken only in a measurement window on a quiet machine, with
  `kf window open` (`docs/benchmarks.md`). Result files are append-only. A timing from a shared CI
  runner is not a result.
- A frozen schedule space (`results/space/*.json`) does not change after its first experiment. Add
  a new space or kind instead, and record the decision in an ADR.
- Agent experiments call hosted models and cost money. The tests use recorded replies and never
  need a key. If you want to run one, read ADR 0006 first.

## Commits and pull requests

- Commit messages are in the imperative and carry a type: `feat(search): ...`, `fix(torch): ...`,
  `test(agent): ...`, `docs: ...`. Say why, not only what.
- Keep one logical change per commit. Pull requests are merged with a merge commit so that the
  history keeps the failing test before the fix.
- Update `CHANGELOG.md` for anything a user would notice, and an ADR under `docs/design/` for a
  decision that someone could reasonably have made differently.
