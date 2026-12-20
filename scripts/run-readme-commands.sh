#!/usr/bin/env bash
# scripts/run-readme-commands.sh [--print] <name> [readme]
#
# Runs, one by one and stopping at the first failure, every command of the fenced code block that
# the README marks with `<!-- readme-commands:<name> -->` (and closes with
# `<!-- /readme-commands -->`). The clean-clone CI job uses it so that the commands the README
# tells a reader to run are the commands that are tested. With --print the commands are listed and
# not run. Exit status: 0 done, 1 a command failed, 2 usage or no such block.
set -uo pipefail

print_only=0
if [ "${1:-}" = "--print" ]; then
  print_only=1
  shift
fi
name="${1:-}"
[ -n "$name" ] || { echo "usage: run-readme-commands.sh [--print] <name> [readme]" >&2; exit 2; }
root="$(cd "$(dirname "$0")/.." && pwd)"
readme="${2:-$root/README.md}"
[ -f "$readme" ] || { echo "run-readme-commands: no such file: $readme" >&2; exit 2; }

commands="$(awk -v name="$name" '
  $0 == "<!-- readme-commands:" name " -->" { inblock = 1; next }
  $0 == "<!-- /readme-commands -->" { inblock = 0 }
  inblock && /^```/ { fenced = !fenced; next }
  inblock && fenced && NF > 0 { print }
' "$readme")"
[ -n "$commands" ] || { echo "run-readme-commands: no commands marked '$name' in $readme" >&2; exit 2; }

cd "$root" || exit 2
while IFS= read -r command; do
  echo "+ $command"
  [ "$print_only" -eq 1 ] && continue
  bash -c "$command" || { echo "run-readme-commands: failed: $command" >&2; exit 1; }
done <<<"$commands"
