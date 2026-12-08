import subprocess
import sys
from pathlib import Path

from kernelforge.evaluator.lock import MachineLock

HOLDER = """
import sys
from kernelforge.evaluator.lock import MachineLock
with MachineLock(sys.argv[1]):
    print("held", flush=True)
    sys.stdin.readline()
"""


def test_lock_is_exclusive(tmp_path: Path):
    path = tmp_path / "machine.lock"
    child = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "held"
        mine = MachineLock(path)
        assert mine.acquire(blocking=False) is False
        child.stdin.write("\n")
        child.stdin.flush()
        child.wait(timeout=10)
        assert mine.acquire(blocking=False) is True
        mine.release()
    finally:
        child.kill()
        child.wait()


def test_lock_context_releases(tmp_path: Path):
    path = tmp_path / "sub" / "machine.lock"
    with MachineLock(path):
        assert MachineLock(path).acquire(blocking=False) is False
    other = MachineLock(path)
    assert other.acquire(blocking=False) is True
    other.release()


def test_lock_defaults_to_the_cache_dir(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("KF_CACHE_DIR", str(tmp_path))
    with MachineLock():
        assert (tmp_path / "machine.lock").is_file()
