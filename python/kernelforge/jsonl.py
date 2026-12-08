"""Append-only JSONL files that survive a process killed in the middle of a write."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def trim_partial_line(path: Path) -> None:
    """Cuts a last line that has no newline: a write that was cut short. Reads only the tail."""
    if not path.is_file():
        return
    with open(path, "r+b") as handle:
        size = handle.seek(0, os.SEEK_END)
        if size == 0:
            return
        handle.seek(size - 1)
        if handle.read(1) == b"\n":
            return
        end = 0
        position = size
        while position > 0:
            start = max(0, position - 65536)
            handle.seek(start)
            chunk = handle.read(position - start)
            cut = chunk.rfind(b"\n")
            if cut >= 0:
                end = start + cut + 1
                break
            position = start
        handle.truncate(end)


def append_line(path: Path, record: dict[str, Any]) -> None:
    """Appends one JSON line and flushes it to disk. A partial last line is trimmed first, so
    an append never fuses with the debris of an earlier crash."""
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    trim_partial_line(path)
    with open(path, "ab") as out:
        out.write(line.encode("utf-8"))
        out.flush()
        os.fsync(out.fileno())
