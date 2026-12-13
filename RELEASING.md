# Releasing

A release is a `v<version>` tag on the main branch. Pushing the tag starts
`.github/workflows/release.yml`, which checks the version, builds and tests, writes the source
tarball and its sha256, and creates the GitHub release. The workflow runs on a pushed `v*` tag and
on nothing else.

## One version in three places

`project(VERSION)` in `CMakeLists.txt`, `version` in `pyproject.toml`, and the tag must be the same.
Between releases `pyproject.toml` may carry a `.devN` suffix of the next version (for example
`0.1.0.dev0`); a release needs the exact version. `uv.lock` records the package version too.

`scripts/check-version.sh` checks all of it, and the workflow runs it:

```bash
bash scripts/check-version.sh                  # CMake and pyproject agree (a .dev suffix is allowed)
bash scripts/check-version.sh --tag v0.1.0     # the release gate: exact match, and a changelog section
```

## Procedure

1. **Refresh what the headline windows change.** After the last headline window, re-run
   `uv run --locked kf export-best` so that `generated/` holds the best-known kernels, rebuild the
   PyTorch extension if you ship its numbers (`docs/torch-ops.md`), and regenerate the README and
   `docs/benchmarks.md` numbers from the committed results. `docs/benchmarks.md`, "Exported
   kernels", says when this is needed.
2. **Set the version.** Edit `project(VERSION)` and `pyproject.toml`, then run `uv lock` so that
   `uv.lock` follows. In `CHANGELOG.md`, replace "unreleased" in the section heading with the
   date, keep the heading in the form `## [X.Y.Z] - YYYY-MM-DD`, and make sure the section has
   content: it becomes the release notes. The gate rejects an undated heading.
3. **Preflight on the release commit.**

   ```bash
   bash scripts/preflight.sh --tag vX.Y.Z
   ```

   Every stage must pass, including `readme-numbers` and the version gate. The working tree must be
   clean: commit everything first, because a headline measurement from a dirty tree is refused.
4. **Push and wait for CI.** Open the pull request, and wait until every CI job is green.
5. **Merge with a merge commit**, not a squash or a rebase, so that the history keeps each failing
   test before its fix.
6. **Tag the merge commit and push the tag.**

   ```bash
   git switch main && git pull
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

7. **Watch `release.yml`.** It fails before it publishes anything if the tag is not on main, if the
   versions differ from the tag, if the changelog has no section for the version, or if the build or
   a test fails.
8. **Check the artefacts.** Download the tarball and the `.sha256` file from the release and run
   `sha256sum -c` (`shasum -a 256 -c` on macOS) on them.

## If the workflow fails

Nothing is published when `verify` or `build-test` fails. Fix the cause on main, delete the tag
locally and on the remote (`git tag -d vX.Y.Z`, `git push origin :refs/tags/vX.Y.Z`), and tag again.
If `publish` fails halfway, delete the draft or partial release in the GitHub interface first. A tag
that has been downloaded by others is never moved: cut the next patch version instead.
