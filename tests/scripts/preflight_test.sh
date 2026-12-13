#!/usr/bin/env bash
# tests/scripts/preflight_test.sh
#
# Tests scripts/preflight.sh without running the real stages: the stage list, the dry run, the
# selection options, and that a failing stage makes the whole run fail while the other stages still
# run. A stage's command can be replaced with KF_PREFLIGHT_CMD_<STAGE> (upper case, dashes as
# underscores); the tests use that to stand in for a passing and a failing stage.
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
script="$here/../../scripts/preflight.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0

expect() { # <description> <expected status> <actual status>
  if [ "$2" -eq "$3" ]; then echo "ok: $1"; else echo "FAIL: $1 (wanted $2, got $3)"; failures=$((failures + 1)); fi
}

list="$("$script" --list 2>&1)"
expect "--list succeeds" 0 $?
for stage in hygiene layering script-tests lint version dev asan tsan objects pytest readme-numbers flaws space-freeze; do
  printf '%s\n' "$list" | grep -qx "$stage"
  expect "the matrix has the stage $stage" 0 $?
done
[ "$(printf '%s\n' "$list" | head -n 1)" = "hygiene" ]
expect "the cheap checks run first" 0 $?

out="$("$script" --dry-run 2>&1)"
expect "--dry-run succeeds" 0 $?
printf '%s\n' "$out" | grep -q 'scripts/check-hygiene.sh'
expect "--dry-run prints the command of a stage" 0 $?
printf '%s\n' "$out" | grep -q 'ctest --preset tsan'
expect "--dry-run prints the tsan ctest command" 0 $?

line_of() { printf '%s\n' "$out" | grep "^$1:"; }
pins() { # <stage> <fragment>...: the dry-run line of the stage holds every fragment
  local stage=$1 fragment
  shift
  for fragment in "$@"; do
    line_of "$stage" | grep -qF -- "$fragment"
    expect "the $stage stage runs: $fragment" 0 $?
  done
}
pins hygiene "bash scripts/check-hygiene.sh"
pins layering "bash scripts/check-layering.sh"
pins script-tests "for t in hygiene layering objects readme_commands version preflight check_flaws;" "tests/scripts/\${t}_test.sh"
pins lint "clang-format --dry-run --Werror" "ruff check ." "ruff format --check ."
pins version "bash scripts/check-version.sh"
pins dev "cmake --preset dev" "cmake --build --preset dev" "ctest --preset dev"
pins asan "cmake --preset asan" "cmake --build --preset asan" "ctest --preset asan --exclude-regex"
pins tsan "cmake --preset tsan" "ctest --preset tsan --tests-regex"
pins objects "bash scripts/check-objects.sh" "build/dev/src/kf-bench" "build/dev/tests/ThreadPool_test"
pins pytest "pytest -q -m 'not live'" "build/dev/src/kf-bench"
pins readme-numbers "bash scripts/check-readme-numbers.sh"
pins flaws "bash scripts/check-flaws.sh"
pins space-freeze "tests/py/test_frozen_spaces.py"

# --tag is quoted into the command, so a hostile value is data and not shell.
"$script" --dry-run --only version --tag 'v1; touch '"$work"'/pwned' | grep -qF "check-version.sh --tag"
expect "--tag reaches the version stage" 0 $?
"$script" --only version --tag 'v1; touch '"$work"'/pwned' >/dev/null 2>&1
[ ! -e "$work/pwned" ]
expect "--tag is not interpreted by the shell" 0 $?

"$script" --only nonsense >/dev/null 2>&1
expect "an unknown stage is a usage error" 2 $?
"$script" --only >/dev/null 2>&1
expect "--only without a stage is a usage error" 2 $?
"$script" --bogus >/dev/null 2>&1
expect "an unknown option is a usage error" 2 $?

KF_PREFLIGHT_CMD_HYGIENE="true" "$script" --only hygiene >/dev/null 2>&1
expect "a passing stage exits 0" 0 $?
KF_PREFLIGHT_CMD_HYGIENE="false" "$script" --only hygiene >/dev/null 2>&1
expect "a failing stage exits 1" 1 $?

# A failure does not hide the stages after it: both run, and the run still fails.
KF_PREFLIGHT_CMD_HYGIENE="false" KF_PREFLIGHT_CMD_LAYERING="echo layering-ran >$work/ran" \
  "$script" --only hygiene --only layering >"$work/out" 2>&1
expect "a failing stage fails the run" 1 $?
[ "$(cat "$work/ran" 2>/dev/null)" = "layering-ran" ]
expect "the stage after a failure still runs" 0 $?
grep -q 'FAIL hygiene' "$work/out" && grep -q 'ok   layering' "$work/out"
expect "the summary names each stage's result" 0 $?

KF_PREFLIGHT_CMD_HYGIENE="false" "$script" --skip hygiene --only hygiene --only layering --dry-run >/dev/null 2>&1
expect "--skip removes a selected stage" 0 $?
printf '%s\n' "$("$script" --skip hygiene --list)" | grep -qx hygiene
expect "--skip with --list drops the stage" 1 $?

# The environment of a stage is the caller's: a stage command that needs a variable sees it.
KF_PREFLIGHT_CMD_HYGIENE='test "$MARKER" = seen' MARKER=seen "$script" --only hygiene >/dev/null 2>&1
expect "a stage command runs in the caller's environment" 0 $?

[ "$failures" -eq 0 ] || { echo "$failures failure(s)"; exit 1; }
echo "all passed"
