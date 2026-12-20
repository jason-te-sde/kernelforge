import subprocess
from pathlib import Path

import pytest

from kernelforge import __version__, paths
from kernelforge.cli import main


def test_version():
    result = subprocess.run(["kf", "--version"], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == f"kernelforge {__version__}"


def test_version_matches_pyproject():
    import tomllib

    pyproject = tomllib.loads((paths.repo_root() / "pyproject.toml").read_text())
    assert __version__ == pyproject["project"]["version"]


def test_version_comes_from_package_metadata(monkeypatch):
    import importlib
    import importlib.metadata

    import kernelforge

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.9.9")
    try:
        importlib.reload(kernelforge)
        assert kernelforge.__version__ == "9.9.9"
    finally:
        monkeypatch.undo()
        importlib.reload(kernelforge)


def test_version_flag_exits_zero_in_process(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"kernelforge {__version__}"


def test_unknown_flag_is_a_usage_error():
    with pytest.raises(SystemExit) as exit_info:
        main(["--no-such-flag"])
    assert exit_info.value.code == 2


def test_repo_root_holds_the_cmake_project():
    assert (paths.repo_root() / "CMakeLists.txt").is_file()


def test_relative_to_repo_is_posix_and_relative():
    recorded = paths.relative_to_repo(paths.repo_root() / "include" / "kf" / "abi.h")
    assert recorded == "include/kf/abi.h"


def test_relative_to_repo_rejects_outside_paths(tmp_path: Path):
    with pytest.raises(ValueError, match="outside the repository"):
        paths.relative_to_repo(tmp_path / "x")


def test_cache_dir_honours_the_environment(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("KF_CACHE_DIR", str(tmp_path))
    assert paths.cache_dir() == tmp_path
    monkeypatch.delenv("KF_CACHE_DIR")
    assert paths.cache_dir() == Path.home() / ".cache" / "kernelforge"


def test_window_commands_round_trip(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("KF_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("KF_WINDOW_NOTE_DIR", raising=False)
    assert main(["window", "status"]) == 0
    assert '"open": false' in capsys.readouterr().out
    assert main(["window", "open", "--hours", "1"]) == 0
    assert '"open": true' in capsys.readouterr().out
    assert main(["window", "status"]) == 0
    assert '"open": true' in capsys.readouterr().out
    assert main(["window", "close"]) == 0
    assert main(["window", "status"]) == 0
    assert '"open": false' in capsys.readouterr().out


def test_space_freeze_refuses_unknown_kind():
    with pytest.raises(SystemExit) as exit_info:
        main(["space", "freeze", "--kind", "nope"])
    assert exit_info.value.code == 2


def test_export_best_prints_its_source(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    assert main(["export-best", "--out", str(tmp_path / "out")]) == 0
    assert "source: search" in capsys.readouterr().out
