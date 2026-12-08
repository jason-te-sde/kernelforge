"""The GEMM generator: determinism, formatting and the flaws it can emit."""

import subprocess

import numpy as np
import pytest

from kernelforge.codegen import GENERATOR_VERSIONS, generate
from kernelforge.codegen.compile import default_flags
from kernelforge.paths import repo_root
from kernelforge.problems import GemmProblem
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import validate_schedule

PROBLEM = GemmProblem(129, 67, 300, "bias_gelu")


def validated(seed: int, problem=PROBLEM):
    return validate_schedule(sample_raw("gemm", np.random.default_rng(seed)), problem)


def test_generate_is_deterministic():
    for seed in range(5):
        assert generate(validated(seed)) == generate(validated(seed))


def test_generated_source_is_formatted(tmp_path):
    for seed in range(20):
        path = tmp_path / f"kernel{seed}.cc"
        path.write_text(generate(validated(seed)))
        result = subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "clang-format",
                f"--style=file:{repo_root() / '.clang-format'}",
                "--dry-run",
                "--Werror",
                str(path),
            ],
            capture_output=True,
            text=True,
            cwd=repo_root(),
        )
        assert result.returncode == 0, f"seed {seed}:\n{result.stderr[:2000]}"


def test_source_carries_the_schedule_hash_and_generator_version():
    vs = validated(1)
    source = generate(vs)
    assert vs.hash in source
    assert f'"{GENERATOR_VERSIONS["gemm"]}"' in source
    assert "Co-Authored" not in source


def test_unfused_epilogue_gets_a_separate_pass():
    raw = sample_raw("gemm", np.random.default_rng(2), fixed={"fuse_epilogue": False})
    source = generate(validate_schedule(raw, PROBLEM))
    assert source.count("parallel_for") == 2


def test_flaws_change_the_source_and_unknown_flaws_are_refused():
    raw = sample_raw("gemm", np.random.default_rng(4), fixed={"threads": 4, "partition": "rows"})
    vs = validate_schedule(raw, PROBLEM)
    plain = generate(vs)
    assert generate(vs, flaw="gemm_drop_k_tail") != plain
    assert generate(vs, flaw="partition_overlap") != plain
    with pytest.raises(ValueError, match="flaw"):
        generate(vs, flaw="no_such_flaw")


def test_partition_overlap_needs_row_tasks():
    raw = sample_raw("gemm", np.random.default_rng(4), fixed={"threads": 4, "partition": "cols"})
    with pytest.raises(ValueError, match="partition_overlap"):
        generate(validate_schedule(raw, PROBLEM), flaw="partition_overlap")


def test_default_flags_are_the_documented_set():
    flags = default_flags(repo_root()).flags
    for banned in ("-ffast-math", "-march", "-mcpu"):
        assert not any(f.startswith(banned) for f in flags)
    assert {"-std=c++20", "-O3", "-DNDEBUG", "-fPIC", "-shared", "-fno-exceptions"} <= set(flags)
    assert "-fvisibility=hidden" in flags and "-Werror" in flags
    assert "-DKF_FLAW_GEMM_DROP_K_TAIL" in default_flags(repo_root(), flaw="gemm_drop_k_tail").flags


@pytest.mark.parametrize("flaw", [None, "gemm_drop_k_tail", "partition_overlap"])
@pytest.mark.parametrize("packing", [(True, True), (False, False), (True, False), (False, True)])
@pytest.mark.parametrize("fuse", [True, False])
def test_every_emitted_variant_is_formatted_and_compiles(
    tmp_path, kernel_cache, flaw, packing, fuse
):
    raw = sample_raw(
        "gemm",
        np.random.default_rng(9),
        fixed={
            "pack_a": packing[0],
            "pack_b": packing[1],
            "fuse_epilogue": fuse,
            "threads": 4,
            "partition": "rows",
        },
    )
    path = tmp_path / "kernel.cc"
    source = generate(validate_schedule(raw, PROBLEM), flaw=flaw)
    path.write_text(source)
    # The variant must also build under the full warning set with -Werror.
    kernel_cache.build(source, default_flags(repo_root(), flaw=flaw))
    result = subprocess.run(
        [
            "uv",
            "run",
            "--locked",
            "clang-format",
            f"--style=file:{repo_root() / '.clang-format'}",
            "--dry-run",
            "--Werror",
            str(path),
        ],
        capture_output=True,
        text=True,
        cwd=repo_root(),
    )
    assert result.returncode == 0, result.stderr[:2000]


HEADERS = {
    "jc": "for (int64_t jc =",
    "pc": "for (int64_t pc =",
    "ic": "for (int64_t ic =",
}


def run_block_lines(source: str) -> list[str]:
    lines = source.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("void run_block"))
    return lines[start:]


@pytest.mark.parametrize(
    "order", ["jc_pc_ic", "jc_ic_pc", "pc_jc_ic", "pc_ic_jc", "ic_jc_pc", "ic_pc_jc"]
)
def test_packing_sits_under_the_inner_most_loop_it_depends_on(order):
    raw = sample_raw("gemm", np.random.default_rng(6), fixed={"outer_order": order})
    raw.update(pack_a=True, pack_b=True)
    lines = run_block_lines(generate(validate_schedule(raw, PROBLEM)))
    position = {
        name: next(i for i, line in enumerate(lines) if HEADERS[name] in line) for name in HEADERS
    }
    assert sorted(position, key=position.get) == order.split("_")
    pack_a = next(i for i, line in enumerate(lines) if "k::pack_a" in line)
    pack_b = next(i for i, line in enumerate(lines) if "k::pack_b" in line)
    depth = {name: d for d, name in enumerate(order.split("_"))}
    names = order.split("_")

    def under(pack_line: int, a: str, b: str) -> None:
        inner = max((a, b), key=lambda n: depth[n])
        deeper = names[depth[inner] + 1 :]
        assert pack_line > position[inner]
        assert all(pack_line < position[n] for n in deeper), (order, pack_line)

    under(pack_a, "ic", "pc")
    under(pack_b, "jc", "pc")
    macro = next(i for i, line in enumerate(lines) if "macro_kernel(g," in line)
    assert macro > max(position.values())


@pytest.mark.parametrize("inner", ["jr_ir", "ir_jr"])
def test_parameters_appear_as_scheduled(inner):
    raw = sample_raw(
        "gemm",
        np.random.default_rng(7),
        fixed={"inner_order": inner, "prefetch": "b", "prefetch_distance": 4, "threads": 6},
    )
    source = generate(validate_schedule(raw, PROBLEM))
    assert "constexpr int kPf = 2;" in source
    assert "constexpr int64_t kPfDistance = 4;" in source
    assert "constexpr int64_t kThreads = 6;" in source
    macro = source[source.index("void macro_kernel") :]
    first, second = inner.split("_")
    assert macro.index(f"int64_t {first} =") < macro.index(f"int64_t {second} =")


def test_block_extents_are_whole_tiles():
    raw = sample_raw("gemm", np.random.default_rng(1), fixed={"mr": 12, "nr": 8, "mc": 32})
    source = generate(validate_schedule(raw, PROBLEM))
    assert "constexpr int64_t kMc = 24;" in source
    assert f"constexpr int64_t kNc = {raw['nc'] - raw['nc'] % 8};" in source


# The GEMM measurements already committed are keyed by the generator version, the schedule hash
# and the hash of the headers the kernel includes. A new operator must not move any of them, so
# these values stay fixed (ruling P26): if one changes, GEMM's results no longer match its code.
GEMM_SOURCES_SHA256 = "8add219850233dad791c14577849449f8ab7438fa9102cd92e01ad2d3e12d0d7"
GEMM_KERNELS_HASH = "074fcf488def9f73d71bfcaee0f609f3040ed234e1fd0433a3f0e713915e2b6a"


def test_gemm_output_is_byte_identical_to_what_the_committed_results_were_measured_with():
    import hashlib

    digest = hashlib.sha256()
    for problem in (PROBLEM, GemmProblem(64, 64, 64, "none")):
        for seed in range(12):
            digest.update(generate(validated(seed, problem)).encode())
    assert digest.hexdigest() == GEMM_SOURCES_SHA256
    assert GENERATOR_VERSIONS["gemm"] == "1"


def test_gemm_kernels_hash_covers_no_attention_header():
    from kernelforge.codegen.compile import kernels_hash

    source = generate(validated(0))
    assert kernels_hash(source, repo_root() / "include") == GEMM_KERNELS_HASH
