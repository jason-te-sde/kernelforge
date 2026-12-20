from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from kernelforge.evaluator.window import close_window, current_window, open_window


@pytest.fixture(autouse=True)
def cache(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("KF_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("KF_WINDOW_NOTE_DIR", raising=False)


def test_no_window_by_default():
    assert current_window() is None


def test_window_expiry():
    opened = datetime(2026, 12, 7, 22, 0, tzinfo=UTC)
    window = open_window(2.0, now=opened)
    assert window.expires_at == opened + timedelta(hours=2)
    assert current_window(now=opened + timedelta(hours=1)) == window
    assert current_window(now=opened + timedelta(hours=2, seconds=1)) is None


def test_close_window():
    open_window(1.0)
    assert current_window() is not None
    close_window()
    assert current_window() is None
    close_window()  # closing twice is fine


def test_window_is_at_most_three_hours():
    with pytest.raises(ValueError, match="hours"):
        open_window(3.5)
    with pytest.raises(ValueError, match="hours"):
        open_window(0)


def test_note_is_appended_when_a_note_dir_is_set(monkeypatch, tmp_path: Path):
    notes = tmp_path / "notes"
    notes.mkdir()
    monkeypatch.setenv("KF_WINDOW_NOTE_DIR", str(notes))
    window = open_window(1.0)
    text = (notes / "kernelforge-window.md").read_text()
    assert f"kernelforge window {window.id} open until" in text
    close_window()
    assert f"kernelforge window {window.id} closed" in (notes / "kernelforge-window.md").read_text()
