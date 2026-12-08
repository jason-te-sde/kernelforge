"""The compile cache, the include-closure hash and the forbidden-symbol check."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from kernelforge.codegen import generate
from kernelforge.codegen.compile import (
    CompileError,
    CompileFlags,
    ForbiddenSymbol,
    KernelCache,
    check_forbidden_symbols,
    compiler_id,
    default_flags,
    flags_hash,
    kernels_hash,
    stored_flags,
)
from kernelforge.paths import repo_root
from kernelforge.problems import GemmProblem
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import validate_schedule


def gemm_source(seed: int = 0) -> str:
    raw = sample_raw("gemm", np.random.default_rng(seed))
    return generate(validate_schedule(raw, GemmProblem(64, 64, 64, "none")))


def test_kernels_hash_ignores_unincluded_headers(tmp_path: Path):
    include = tmp_path / "include"
    shutil.copytree(repo_root() / "include", include)
    source = gemm_source()
    before = kernels_hash(source, include)
    (include / "kf" / "kernels" / "unrelated.h").write_text("// not part of any GEMM kernel\n")
    assert kernels_hash(source, include) == before
    with (include / "kf" / "kernels" / "gemm_micro.h").open("a") as header:
        header.write("// edited\n")
    assert kernels_hash(source, include) != before


def test_kernels_hash_follows_transitive_includes(tmp_path: Path):
    include = tmp_path / "include"
    (include / "kf").mkdir(parents=True)
    (include / "kf" / "a.h").write_text('#include "kf/b.h"\n')
    (include / "kf" / "b.h").write_text("// leaf\n")
    source = '#include "kf/a.h"\n'
    before = kernels_hash(source, include)
    (include / "kf" / "b.h").write_text("// leaf, edited\n")
    assert kernels_hash(source, include) != before


def test_kernels_hash_names_a_missing_header(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="kf/missing.h"):
        kernels_hash('#include "kf/missing.h"\n', tmp_path)


def test_stored_flags_replace_the_repo_root():
    flags = default_flags(repo_root())
    stored = stored_flags(flags)
    assert f"-I{repo_root()}/include" in flags.flags
    assert "-I<repo>/include" in stored
    assert not any(str(repo_root()) in f for f in stored)
    assert flags_hash(flags) == flags_hash(CompileFlags(flags.cxx, flags.flags))


def test_flaw_and_sanitizer_change_the_flags():
    base = default_flags(repo_root())
    assert (
        "-DKF_FLAW_PARTITION_OVERLAP" in default_flags(repo_root(), flaw="partition_overlap").flags
    )
    assert "-fsanitize=thread" in default_flags(repo_root(), sanitize="thread").flags
    assert flags_hash(base) != flags_hash(default_flags(repo_root(), flaw="partition_overlap"))


def test_compiler_id_is_the_first_version_line():
    ident = compiler_id(default_flags(repo_root()).cxx)
    assert ident and "\n" not in ident


def test_cache_hits_and_misses(tmp_path: Path):
    cache = KernelCache(tmp_path)
    flags = default_flags(repo_root())
    first = cache.build(gemm_source(0), flags)
    assert first.is_file()
    stamp = first.stat().st_mtime_ns
    assert cache.build(gemm_source(0), flags) == first
    assert first.stat().st_mtime_ns >= stamp
    assert cache.build(gemm_source(1), flags) != first


def test_cache_evicts_the_least_recently_used(tmp_path: Path):
    flags = default_flags(repo_root())
    probe = KernelCache(tmp_path / "probe").build(gemm_source(0), flags)
    size = probe.stat().st_size
    cache = KernelCache(tmp_path / "small", cap_bytes=int(size * 2.5))
    a = cache.build(gemm_source(0), flags)
    b = cache.build(gemm_source(1), flags)
    os.utime(a, ns=(1, 1))  # a is now the oldest
    c = cache.build(gemm_source(2), flags)
    assert not a.exists() and b.exists() and c.exists()


def test_compile_error_carries_stderr(tmp_path: Path):
    cache = KernelCache(tmp_path)
    with pytest.raises(CompileError) as info:
        cache.build("this is not C++\n", default_flags(repo_root()))
    assert "error" in str(info.value).lower()
    assert list(tmp_path.glob("*.so")) == []


THREAD_SOURCES = {
    "std_thread": ('#include <thread>\nextern "C" void spawn() { std::thread([] {}).join(); }\n'),
    "pthread": (
        "#include <pthread.h>\n"
        'extern "C" void spawn() {\n'
        "  pthread_t t;\n"
        "  pthread_create(&t, nullptr, [](void*) -> void* { return nullptr; }, nullptr);\n"
        "  pthread_join(t, nullptr);\n"
        "}\n"
    ),
}


@pytest.mark.parametrize("kind", sorted(THREAD_SOURCES))
def test_forbidden_symbol_detected(tmp_path: Path, kind: str):
    source = tmp_path / "threads.cc"
    source.write_text(THREAD_SOURCES[kind])
    lib = tmp_path / "threads.so"
    cxx = default_flags(repo_root()).cxx
    subprocess.run(
        [cxx, "-std=c++20", "-O1", "-fPIC", "-shared", "-pthread", str(source), "-o", str(lib)],
        check=True,
        capture_output=True,
    )
    with pytest.raises(ForbiddenSymbol):
        check_forbidden_symbols(lib)


def test_clean_library_passes_the_symbol_check(tmp_path: Path):
    lib = KernelCache(tmp_path).build(gemm_source(), default_flags(repo_root()))
    check_forbidden_symbols(lib)


def test_header_edits_in_the_closure_force_a_rebuild(tmp_path: Path):
    include = tmp_path / "include"
    shutil.copytree(repo_root() / "include", include)
    cache = KernelCache(tmp_path / "cache", include_root=include)
    flags = default_flags(repo_root())
    source = gemm_source()
    first = cache.build(source, flags)
    (include / "kf" / "kernels" / "unrelated.h").write_text("// nothing includes this\n")
    assert cache.build(source, flags) == first
    with (include / "kf" / "kernels" / "pack.h").open("a") as header:
        header.write("// a comment in a header of the closure\n")
    assert cache.build(source, flags) != first


def test_compile_error_is_an_assertion_error_without_absolute_paths(tmp_path: Path):
    cache = KernelCache(tmp_path / "cache")
    with pytest.raises(CompileError) as info:
        cache.build("this is not C++\n", default_flags(repo_root()))
    assert isinstance(info.value, AssertionError)
    assert str(tmp_path) not in str(info.value) and str(repo_root()) not in str(info.value)
    assert "<cache>" in str(info.value)


def test_stored_flags_use_the_repo_that_was_passed(tmp_path: Path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    flags = default_flags(other)
    assert not any(str(other.resolve()) in f for f in stored_flags(flags))
    assert "-I<repo>/include" in stored_flags(flags)


def test_default_flags_reject_unknown_flaws():
    with pytest.raises(ValueError, match="flaw"):
        default_flags(repo_root(), flaw="not_a_flaw")


def test_forbidden_symbol_is_an_assertion_error():
    assert issubclass(ForbiddenSymbol, AssertionError)


def test_scrub_paths_hides_temporary_and_home_directories():
    from kernelforge.codegen.compile import scrub_paths

    tmp = "/var/" + "folders/zz/abc/T/kf-1/kernel.cc"
    private = "/pri" + "vate" + tmp
    posix = "/t" + "mp/build-x/kernel.cc"
    home = "/Us" + "ers/someone/proj/x.cc"
    volume = "/Vol" + "umes/Drive/proj/y.cc"
    text = f"{volume}:2\n{tmp}:3: error\n{private}:4\n{posix}:5 '{home}'"
    out = scrub_paths(text)
    assert "folders" not in out and "build-x" not in out and "someone" not in out
    assert "Drive" not in out
    assert out.count("<tmp>") == 3 and "<home>" in out
