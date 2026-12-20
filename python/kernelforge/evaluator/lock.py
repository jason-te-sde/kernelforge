"""The machine lock: one compile or timing at a time, across processes."""

from __future__ import annotations

import fcntl
from pathlib import Path
from types import TracebackType

from kernelforge.paths import cache_dir


class MachineLock:
    """An exclusive `flock` on `path` (default `$KF_CACHE_DIR/machine.lock`).

    As a context manager it blocks until the lock is free. The lock is released when the holding
    process exits, however it exits.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else cache_dir() / "machine.lock"
        self._file = None

    def acquire(self, blocking: bool = True) -> bool:
        """Takes the lock; returns False when `blocking` is false and another process holds it."""
        if self._file is not None:
            raise RuntimeError(f"{self.path.name} is already held by this object")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+b")  # noqa: SIM115 - held until release()
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            handle.close()
            return False
        except BaseException:
            handle.close()
            raise
        self._file = handle
        return True

    def release(self) -> None:
        handle, self._file = self._file, None
        if handle is None:
            return
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def __enter__(self) -> MachineLock:
        self.acquire(blocking=True)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()
