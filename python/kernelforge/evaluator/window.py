"""Measurement windows: stretches of at most three hours in which long runs may wait for quiet.

An open window is a file, `$KF_CACHE_DIR/window.json`. While it is open the other project on this
machine runs no builds and no test suites; if `KF_WINDOW_NOTE_DIR` is set, each open and close is
also appended to a note there, which that project reads.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from kernelforge.paths import cache_dir

MAX_HOURS = 3.0
NOTE_FILE = "kernelforge-window.md"
_STAMP = "%Y-%m-%dT%H:%M:%SZ"


@dataclass(frozen=True)
class Window:
    id: str
    opened_at: datetime
    expires_at: datetime


def _path() -> Path:
    return cache_dir() / "window.json"


def _note(text: str) -> None:
    note_dir = os.environ.get("KF_WINDOW_NOTE_DIR")
    if not note_dir:
        return
    directory = Path(note_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / NOTE_FILE, "a", encoding="utf-8") as note:
        note.write(text + "\n")


def open_window(hours: float = 3.0, now: datetime | None = None) -> Window:
    """Opens a window of `hours` (more than 0, at most 3), replacing any open one."""
    if not 0 < hours <= MAX_HOURS:
        raise ValueError(f"hours must be above 0 and at most {MAX_HOURS}, got {hours}")
    opened = (now if now is not None else datetime.now(UTC)).replace(microsecond=0)
    window = Window(uuid.uuid4().hex[:12], opened, opened + timedelta(hours=hours))
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "id": window.id,
                "opened_at": window.opened_at.strftime(_STAMP),
                "expires_at": window.expires_at.strftime(_STAMP),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _note(f"kernelforge window {window.id} open until {window.expires_at.strftime(_STAMP)}")
    return window


def current_window(now: datetime | None = None) -> Window | None:
    """The open window, or None when there is none or it has expired."""
    path = _path()
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    window = Window(
        data["id"],
        datetime.strptime(data["opened_at"], _STAMP).replace(tzinfo=UTC),
        datetime.strptime(data["expires_at"], _STAMP).replace(tzinfo=UTC),
    )
    moment = now if now is not None else datetime.now(UTC)
    return window if moment <= window.expires_at else None


def close_window() -> None:
    """Closes the window, if one is open."""
    path = _path()
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    path.unlink()
    _note(f"kernelforge window {data['id']} closed")
