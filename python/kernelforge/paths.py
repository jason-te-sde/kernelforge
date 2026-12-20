"""Where things live. Every path the tool records is relative to the repository root."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """The repository root: the nearest ancestor of this file that holds CMakeLists.txt."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "CMakeLists.txt").is_file() and (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError(
        "cannot find the kernelforge repository root (no CMakeLists.txt above "
        f"{Path(__file__).resolve()})"
    )


def cache_dir() -> Path:
    """The compile cache root: $KF_CACHE_DIR, else ~/.cache/kernelforge."""
    override = os.environ.get("KF_CACHE_DIR")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "kernelforge"


def relative_to_repo(path: Path) -> str:
    """`path` as a POSIX string relative to the repository root, for records written to disk.

    Raises ValueError when `path` is outside the repository, because an absolute path must never
    reach a committed file.
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(repo_root()).as_posix()
    except ValueError:
        raise ValueError(f"{path} is outside the repository and cannot be recorded") from None
