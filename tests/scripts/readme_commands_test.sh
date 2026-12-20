#!/usr/bin/env bash
# tests/scripts/readme_commands_test.sh
#
# Tests scripts/run-readme-commands.sh on a throwaway README: it must run the marked block in
# order, stop at the first failing command, and refuse a name that no block carries.
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
script="$here/../../scripts/run-readme-commands.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0

expect() { # <description> <expected status> <actual status>
  if [ "$2" -eq "$3" ]; then echo "ok: $1"; else echo "FAIL: $1 (wanted $2, got $3)"; failures=$((failures + 1)); fi
}

cat >"$work/README.md" <<'EOT'
# Title

<!-- readme-commands:demo -->
```bash
echo first
echo second
```
<!-- /readme-commands -->

<!-- readme-commands:broken -->
```bash
echo before
false
echo after
```
<!-- /readme-commands -->
EOT

out="$("$script" demo "$work/README.md" 2>&1)"
expect "a marked block runs" 0 $?
[ "$out" = "$(printf '+ echo first\nfirst\n+ echo second\nsecond')" ]
expect "the commands run in order" 0 $?

out="$("$script" broken "$work/README.md" 2>&1)"
expect "a failing command fails the script" 1 $?
case "$out" in *after*) expect "nothing runs after the failure" 0 1 ;; *) expect "nothing runs after the failure" 0 0 ;; esac

"$script" absent "$work/README.md" >/dev/null 2>&1
expect "an unknown block is refused" 2 $?

out="$("$script" --print demo "$work/README.md" 2>&1)"
[ "$out" = "$(printf '+ echo first\n+ echo second')" ]
expect "--print lists without running" 0 $?

exit "$failures"
