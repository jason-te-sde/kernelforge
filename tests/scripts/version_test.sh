#!/usr/bin/env bash
# tests/scripts/version_test.sh
#
# Tests scripts/check-version.sh on throwaway trees: the CMake version and the pyproject version
# must agree, a tag must equal them exactly, and the changelog must have a section for the version.
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
script="$here/../../scripts/check-version.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0

expect() { # <description> <expected status> <actual status>
  if [ "$2" -eq "$3" ]; then echo "ok: $1"; else echo "FAIL: $1 (wanted $2, got $3)"; failures=$((failures + 1)); fi
}

# make_tree <dir> <cmake version> <pyproject version> <changelog heading version>
make_tree() {
  mkdir -p "$1"
  printf 'cmake_minimum_required(VERSION 3.25)\n\nproject(demo\n  VERSION %s\n  LANGUAGES CXX)\n' "$2" >"$1/CMakeLists.txt"
  printf '[project]\nname = "demo"\nversion = "%s"\n' "$3" >"$1/pyproject.toml"
  printf '# Changelog\n\n## [Unreleased]\n\n## [%s] - 2026-12-31\n\n### Added\n\n- The first line.\n- The second line.\n\n## [0.0.1] - 2026-01-01\n\n- Older.\n' "$4" >"$1/CHANGELOG.md"
}

make_tree "$work/ok" 0.1.0 0.1.0 0.1.0
make_tree "$work/dev" 0.1.0 0.1.0.dev0 0.1.0
make_tree "$work/skew" 0.1.0 0.2.0 0.1.0
make_tree "$work/nolog" 0.1.0 0.1.0 0.0.9
make_tree "$work/devjunk" 0.1.0 0.1.0.dev0abc 0.1.0
make_tree "$work/undated" 0.1.0 0.1.0 0.1.0
sed -i.bak 's/^## \[0.1.0\] - 2026-12-31$/## [0.1.0] - unreleased/' "$work/undated/CHANGELOG.md"
make_tree "$work/oneline" 0.1.0 0.1.0 0.1.0
printf 'cmake_minimum_required(VERSION 3.25)\nproject(demo VERSION 0.1.0 LANGUAGES CXX)\n' >"$work/oneline/CMakeLists.txt"

"$script" "$work/ok" >/dev/null 2>&1
expect "matching versions pass" 0 $?
"$script" "$work/dev" >/dev/null 2>&1
expect "a .dev suffix of the same release passes without a tag" 0 $?
"$script" "$work/skew" >/dev/null 2>&1
expect "different versions fail" 1 $?
"$script" --tag v0.1.0 "$work/ok" >/dev/null 2>&1
expect "a tag equal to both versions passes" 0 $?
"$script" --tag v0.1.1 "$work/ok" >/dev/null 2>&1
expect "a tag that differs fails" 1 $?
"$script" --tag 0.1.0 "$work/ok" >/dev/null 2>&1
expect "a tag without the v prefix fails" 1 $?
"$script" --tag v0.1.0 "$work/dev" >/dev/null 2>&1
expect "a tag with a .dev pyproject version fails" 1 $?
"$script" --tag v0.1.0 "$work/nolog" >/dev/null 2>&1
expect "a tag with no changelog section fails" 1 $?
"$script" "$work/devjunk" >/dev/null 2>&1
expect "a .dev suffix with trailing junk fails" 1 $?
"$script" --tag v0.1.0 "$work/undated" >/dev/null 2>&1
expect "a tag with an undated changelog heading fails" 1 $?
"$script" --tag v0.1.0 "$work/oneline" >/dev/null 2>&1
expect "a one-line project(... VERSION ...) is read" 0 $?
"$script" --bogus "$work/ok" >/dev/null 2>&1
expect "an unknown option is a usage error" 2 $?
"$script" "$work/missing" >/dev/null 2>&1
expect "a missing tree is a usage error" 2 $?

"$script" --tag v0.1.0 --notes "$work/notes.md" "$work/ok" >/dev/null 2>&1
expect "--notes with a valid tag passes" 0 $?
[ "$(cat "$work/notes.md")" = "$(printf '### Added\n\n- The first line.\n- The second line.')" ]
expect "the notes are the section body, without the next heading" 0 $?
"$script" --notes "$work/none.md" "$work/ok" >/dev/null 2>&1
expect "--notes without --tag is a usage error" 2 $?

# The release workflow runs on a pushed v* tag and on nothing else.
release="$here/../../.github/workflows/release.yml"
triggers="$(awk '/^on:/ { on = 1; next } /^[a-z]/ { on = 0 } on { print }' "$release")"
printf '%s\n' "$triggers" | grep -q 'tags: \["v\*"\]'
expect "release.yml triggers on v* tags" 0 $?
printf '%s\n' "$triggers" | grep -Eq 'branches|pull_request|workflow_dispatch|schedule'
expect "release.yml has no other trigger" 1 $?

[ "$failures" -eq 0 ] || { echo "$failures failure(s)"; exit 1; }
echo "all passed"
