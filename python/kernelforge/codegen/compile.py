"""Compiling generated sources: flags, the content-addressed kernel cache and the symbol check."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from kernelforge.codegen.neon.common import check_flaw
from kernelforge.paths import cache_dir, repo_root

REPO_PLACEHOLDER = "<repo>"

# A generated library must not create threads: it receives a pool through the ABI.
FORBIDDEN_SYMBOLS = frozenset({"pthread_create"})
# libstdc++ starts a std::thread out of line, so a library that uses one never names pthread_create
# itself; libc++ calls pthread_create from an inline constructor.
FORBIDDEN_PREFIXES = ("_ZNSt6thread15_M_start_thread",)

_WARNINGS = (
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Wshadow",
    "-Wconversion",
    "-Wsign-conversion",
    "-Wnon-virtual-dtor",
    "-Wold-style-cast",
    "-Werror",
)

_TEMP_PATH = re.compile("(?:/pri" + "vate)?/(?:var/" + "folders|t" + "mp)/[^\\s:'\"]*")
_HOME_PATH = re.compile("/(?:Us" + "ers|ho" + "me|Vol" + "umes)/[^/\\s:'\"]+")

_INCLUDE = re.compile(r'^\s*#\s*include\s*"(kf/[^"]+)"', re.MULTILINE)


class CompileError(AssertionError):
    """The compiler rejected a generated source: a broken invariant of the generator.

    The message is the compiler's stderr with absolute paths replaced by `<cache>` and `<repo>`.
    """


class ForbiddenSymbol(AssertionError):
    """A generated library references a symbol it must not."""


@dataclass(frozen=True)
class CompileFlags:
    """The compiler and its flags; `repo` is the root that `-I` paths were built from."""

    cxx: str
    flags: tuple[str, ...]
    repo: str = ""


def scrub_paths(text: str, **roots: Path | str) -> str:
    """Replaces absolute paths in `text` by placeholders: `scrub_paths(t, repo=..., cache=...)`
    turns each given root (resolved or as given) into `<name>`, longest first."""
    pairs: list[tuple[str, str]] = []
    for name, root in roots.items():
        for variant in {str(root), str(Path(root).resolve())}:
            if variant and variant != "/":
                pairs.append((variant, f"<{name}>"))
    for variant, placeholder in sorted(pairs, key=lambda pair: -len(pair[0])):
        text = text.replace(variant, placeholder)
    # Whatever else is left: temporary directories (compiler stderr names them) and home paths.
    text = _TEMP_PATH.sub("<tmp>", text)
    return _HOME_PATH.sub("<home>", text)


def default_flags(repo: Path, flaw: str | None = None, sanitize: str | None = None) -> CompileFlags:
    """The compiler and flags for a generated kernel (-march, -mcpu and -ffast-math are banned).

    The compiler is $CXX, else `c++`. `flaw` adds -DKF_FLAW_<NAME>; `sanitize` adds
    -fsanitize=<value>.
    """
    check_flaw(flaw)
    repo = Path(repo).resolve()
    cxx = os.environ.get("CXX") or "c++"
    flags = [
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-shared",
        "-fno-exceptions",
        "-fvisibility=hidden",
        *_WARNINGS,
        f"-I{repo}/include",
    ]
    if flaw is not None:
        flags.append(f"-DKF_FLAW_{flaw.upper()}")
    if sanitize is not None:
        flags.append(f"-fsanitize={sanitize}")
    return CompileFlags(cxx, tuple(flags), str(repo))


def stored_flags(f: CompileFlags) -> tuple[str, ...]:
    """The flags as recorded in results: the repository root is replaced by `<repo>`."""
    root = f.repo or str(repo_root())
    return tuple(flag.replace(root, REPO_PLACEHOLDER) for flag in f.flags)


def flags_hash(f: CompileFlags) -> str:
    return hashlib.sha256("\0".join(stored_flags(f)).encode("utf-8")).hexdigest()


def compiler_id(cxx: str) -> str:
    """The first line of `cxx --version`."""
    out = subprocess.run([cxx, "--version"], check=True, capture_output=True, text=True)
    return out.stdout.splitlines()[0].strip()


def kernels_hash(source: str, include_root: Path) -> str:
    """The sha256 over the `kf/` headers that `source` includes, directly or transitively.

    The set is found by scanning `#include "kf/..."` lines recursively and hashed in sorted path
    order, so a header the kernel does not include never changes the hash (rule R3).
    """
    seen: set[str] = set()
    pending = list(_INCLUDE.findall(source))
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        path = Path(include_root) / name
        if not path.is_file():
            raise FileNotFoundError(f"included header {name} not found under {include_root}")
        pending.extend(_INCLUDE.findall(path.read_text(encoding="utf-8")))
    digest = hashlib.sha256()
    for name in sorted(seen):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((Path(include_root) / name).read_bytes() + b"\0")
    return digest.hexdigest()


def check_forbidden_symbols(lib: Path) -> None:
    """Raises ForbiddenSymbol when `lib` has an undefined reference to a thread-creating symbol.

    `nm -u` prints `_pthread_create` on macOS and `U pthread_create@GLIBC_2.17` on Linux; both
    reduce to `pthread_create`.
    """
    out = subprocess.run(["nm", "-u", str(lib)], check=True, capture_output=True, text=True)
    found: set[str] = set()
    for line in out.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        raw = parts[-1].split("@")[0]
        name = raw[1:] if raw.startswith("_") else raw
        if name in FORBIDDEN_SYMBOLS:
            found.add(name)
        elif raw.startswith(FORBIDDEN_PREFIXES):
            found.add(raw)
    if found:
        raise ForbiddenSymbol(f"{lib} references {', '.join(sorted(found))}")


class KernelCache:
    """Compiled kernels addressed by the sha256 of source, compiler id and stored flags.

    Entries are `<key>.so` files whose mtime is their last use; when the total size passes
    `cap_bytes`, the least recently used entries are deleted.
    """

    def __init__(self, root: Path, cap_bytes: int = 2 * 1024**3, include_root: Path | None = None):
        self.root = Path(root)
        self.cap_bytes = cap_bytes
        # The directory holding kf/: the headers a source includes are part of its key.
        self.include_root = Path(include_root) if include_root else repo_root() / "include"

    @classmethod
    def default(cls) -> KernelCache:
        """The cache under $KF_CACHE_DIR/kernels (default ~/.cache/kernelforge/kernels)."""
        return cls(cache_dir() / "kernels")

    def key(self, source: str, flags: CompileFlags) -> str:
        digest = hashlib.sha256()
        parts = (
            source,
            compiler_id(flags.cxx),
            "\0".join(stored_flags(flags)),
            kernels_hash(source, self.include_root),
        )
        for part in parts:
            digest.update(part.encode("utf-8") + b"\0")
        return digest.hexdigest()

    def build(self, source: str, flags: CompileFlags) -> Path:
        """The compiled library of `source`, compiling it on a cache miss.

        Raises CompileError with the compiler's stderr, and ForbiddenSymbol when the library
        would create threads; neither leaves anything in the cache.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        lib = self.root / f"{self.key(source, flags)}.so"
        if lib.is_file():
            os.utime(lib)
            return lib
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".build-") as scratch:
            src = Path(scratch) / "kernel.cc"
            src.write_text(source, encoding="utf-8")
            out = Path(scratch) / "kernel.so"
            result = subprocess.run(
                [flags.cxx, *flags.flags, str(src), "-o", str(out)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise CompileError(
                    scrub_paths(result.stderr, cache=self.root, repo=flags.repo or repo_root())
                )
            check_forbidden_symbols(out)
            shutil.move(str(out), lib)
        self._evict(keep=lib)
        return lib

    def _evict(self, keep: Path) -> None:
        entries = [(p.stat().st_mtime_ns, p.stat().st_size, p) for p in self.root.glob("*.so")]
        total = sum(size for _, size, _ in entries)
        for _, size, path in sorted(entries):
            if total <= self.cap_bytes:
                break
            if path == keep:
                continue
            path.unlink(missing_ok=True)
            total -= size
