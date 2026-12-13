#!/usr/bin/env bash
# tests/scripts/check_flaws_test.sh
#
# Tests scripts/run-flaws.sh --list-controls and scripts/check-flaws.sh. The control list must come
# from run-flaws.sh's own flaw list, and the "caught" pass and the control pass must both run and
# both count toward the exit status. KF_RUN_FLAWS replaces run-flaws.sh and KF_SKIP_BUILD skips the
# builds, so the tests start no compiler.
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
runner="$here/../../scripts/run-flaws.sh"
script="$here/../../scripts/check-flaws.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0

expect() { # <description> <expected status> <actual status>
  if [ "$2" -eq "$3" ]; then echo "ok: $1"; else echo "FAIL: $1 (wanted $2, got $3)"; failures=$((failures + 1)); fi
}

all="$(grep -A12 '^all=(' "$runner" | sed -n '2,/^)/p' | grep -v '^)' | tr -d ' ')"
controls="$(bash "$runner" --list-controls)"
expect "--list-controls succeeds" 0 $?
[ "$(printf '%s\n' "$controls" | wc -l | tr -d ' ')" -eq "$(($(printf '%s\n' "$all" | wc -l) - 1))" ]
expect "every flaw but one has a control" 0 $?
printf '%s\n' "$controls" | grep -qx topk_unstable_tie
expect "topk_unstable_tie has no control run" 1 $?
for flaw in $controls; do printf '%s\n' "$all" | grep -qx "$flaw" || { echo "FAIL: $flaw is not in the flaw list"; failures=$((failures + 1)); }; done

# A fake run-flaws.sh: logs its arguments; fails the "caught" pass when FAKE_CAUGHT=fail, the
# control pass when FAKE_CONTROL=fail, and lists two controls.
cat >"$work/fake.sh" <<'EOT'
#!/usr/bin/env bash
case "$1" in
  --list-controls) printf 'alpha\nbeta\n'; exit 0 ;;
  --control) echo "control $*" >>"$FAKE_LOG"; [ "${FAKE_CONTROL:-ok}" = fail ] && exit 1; exit 0 ;;
  *) echo "caught $*" >>"$FAKE_LOG"; [ "${FAKE_CAUGHT:-ok}" = fail ] && exit 1; exit 0 ;;
esac
EOT
chmod +x "$work/fake.sh"
run() { # <caught> <control>
  : >"$work/log"
  FAKE_LOG="$work/log" FAKE_CAUGHT=$1 FAKE_CONTROL=$2 KF_SKIP_BUILD=1 KF_RUN_FLAWS="$work/fake.sh" bash "$script" >/dev/null 2>&1
}
run ok ok
expect "both passes clean exits 0" 0 $?
grep -q '^control --control alpha beta$' "$work/log"
expect "the control pass is given the derived control list" 0 $?
run fail ok
expect "a failed caught pass fails the stage" 1 $?
grep -q '^control' "$work/log"
expect "the control pass still runs after a failed caught pass" 0 $?
run ok fail
expect "a failed control pass fails the stage" 1 $?
grep -q '^caught' "$work/log"
expect "the caught pass runs before the control pass" 0 $?

[ "$failures" -eq 0 ] || { echo "$failures failure(s)"; exit 1; }
echo "all passed"
