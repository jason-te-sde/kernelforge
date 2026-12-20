#!/usr/bin/env bash
# scripts/check-readme-numbers.sh [readme] [results-dir]
#
# Every number in the README that sits inside a `<!-- results:... -->` span must equal the value
# it names in the committed results, after the stated rounding (python/kernelforge/report/
# readme_numbers.py), a number with a unit outside a span is a mismatch, and a README with no span
# at all fails. Exit status: 0 all agree, 1 a mismatch, 2 usage or missing input.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
readme="${1:-$root/README.md}"
results="${2:-$root/results}"
[ -f "$readme" ] || { echo "check-readme-numbers: no such file: $readme" >&2; exit 2; }
[ -d "$results" ] || { echo "check-readme-numbers: no such directory: $results" >&2; exit 2; }
cd "$root" && exec uv run --locked python -m kernelforge.report.readme_numbers --require-spans "$readme" "$results"
