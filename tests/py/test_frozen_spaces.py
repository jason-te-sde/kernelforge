import json

from kernelforge.paths import repo_root
from kernelforge.schedule.space import space_hash


def test_gemm_space_is_frozen():
    assert (repo_root() / "results" / "space" / "gemm.json").is_file()


def test_frozen_spaces_match_definitions():
    files = sorted((repo_root() / "results" / "space").glob("*.json"))
    assert files
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["space_hash"] == space_hash(data["kind"]), (
            f"{path.name} is frozen; the {data['kind']} space definition must not change"
        )
