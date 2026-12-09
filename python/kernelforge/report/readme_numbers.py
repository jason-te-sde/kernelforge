"""Checks that every number the README marks as measured equals the committed result it names.

A marked span looks like this, on one line:

    <!-- results:headline/window-1.json#a.b round=2 scale=1e-6 -->55.70<!-- /results -->

`path` is relative to the results directory and `#` is followed by a dotted key path whose integer
parts index lists. The text of the span must be the referenced number times `scale` (default 1),
rounded half to even to `round` decimals; thousands separators are ignored. Numbers outside a span
are not checked, which is the point: a number worth quoting is worth marking.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

_OPEN = re.compile(r"<!--\s*results:(?P<spec>[^>]*?)\s*-->")
_CLOSE = "<!-- /results -->"


def _lookup(data: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        if isinstance(data, list) and part.isdigit() and int(part) < len(data):
            data = data[int(part)]
        elif isinstance(data, dict) and part in data:
            data = data[part]
        else:
            raise KeyError(part)
    return data


def _check_span(spec: str, text: str, results_root: Path, cache: dict[Path, Any]) -> str | None:
    """None when the span is right, else the reason it is not."""
    head, *options = spec.split()
    path_text, separator, key = head.partition("#")
    if not separator or not key:
        return f"{spec!r}: expected <path>#<key>"
    settings = dict(option.partition("=")[::2] for option in options)
    if "round" not in settings:
        return f"{spec!r}: round=<decimals> is required"
    try:
        decimals = int(settings["round"])
        scale = Decimal(settings.get("scale", "1"))
    except (ValueError, InvalidOperation):
        return f"{spec!r}: round= must be an integer and scale= a number"
    path = (results_root / path_text).resolve()
    if results_root.resolve() not in path.parents:
        return f"{path_text}: outside the results directory"
    if not path.is_file():
        return f"{path_text} does not exist"
    if path not in cache:
        cache[path] = json.loads(path.read_text(encoding="utf-8"))
    try:
        value = _lookup(cache[path], key)
    except KeyError:
        return f"{path_text} has no key {key!r}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        return f"{path_text}#{key} is not a number: {value!r}"
    quantum = Decimal(1).scaleb(-decimals)
    expected = (Decimal(repr(value)) * scale).quantize(quantum, rounding=ROUND_HALF_EVEN)
    cleaned = text.strip().replace(",", "")
    try:
        shown = Decimal(cleaned)
    except InvalidOperation:
        return f"the text {text!r} is not a number (expected {expected})"
    if shown != expected or len(cleaned.partition(".")[2]) != max(decimals, 0):
        return f"the text is {text.strip()} but {path_text}#{key} gives {expected}"
    return None


def check(readme: Path, results_root: Path) -> list[str]:
    """The mismatches between the marked spans of `readme` and the results; empty when all agree."""
    readme = Path(readme)
    results_root = Path(results_root)
    problems: list[str] = []
    cache: dict[Path, Any] = {}
    for number, line in enumerate(readme.read_text(encoding="utf-8").splitlines(), start=1):
        position = 0
        while (opening := _OPEN.search(line, position)) is not None:
            closing = line.find(_CLOSE, opening.end())
            where = f"{readme.name}:{number}"
            if closing < 0:
                problems.append(f"{where}: a results span is never closed")
                break
            reason = _check_span(
                opening.group("spec"), line[opening.end() : closing], results_root, cache
            )
            if reason is not None:
                problems.append(f"{where}: {reason}")
            position = closing + len(_CLOSE)
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print(
            "usage: python -m kernelforge.report.readme_numbers README.md RESULTS_DIR",
            file=sys.stderr,
        )
        return 2
    problems = check(Path(args[0]), Path(args[1]))
    for problem in problems:
        print(problem)
    if problems:
        return 1
    print("readme numbers: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
