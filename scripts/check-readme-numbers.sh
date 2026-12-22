#!/usr/bin/env bash
# scripts/check-readme-numbers.sh [document] [results-dir]
#
# Every number in a checked document that sits inside a `<!-- results:... -->` span must equal the
# value it names in the committed results, after the stated rounding (python/kernelforge/report/
# readme_numbers.py), a number with a unit outside a span is a mismatch, and a document with no span
# at all fails. With no document named, both README.md and docs/results.md are checked; naming one
# checks only that one. Exit status: 0 all agree, 1 a mismatch, 2 usage or missing input.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$#" -ge 1 ]; then
  documents=("$1")
else
  documents=("$root/README.md" "$root/docs/results.md")
fi
results="${2:-$root/results}"
for document in "${documents[@]}"; do
  [ -f "$document" ] || { echo "check-readme-numbers: no such file: $document" >&2; exit 2; }
done
[ -d "$results" ] || { echo "check-readme-numbers: no such directory: $results" >&2; exit 2; }
cd "$root" || exit 2
status=0
for document in "${documents[@]}"; do
  uv run --locked python -m kernelforge.report.readme_numbers --require-spans "$document" "$results"
  code=$?
  [ "$code" -gt "$status" ] && status=$code
done
exit "$status"
