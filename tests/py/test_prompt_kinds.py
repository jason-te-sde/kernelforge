"""The agent prompt per schedule kind (ruling P28)."""

import json
from pathlib import Path

import numpy as np
import pytest

from kernelforge import paths
from kernelforge.agent import prompt
from kernelforge.model.hardware import Hardware
from kernelforge.model.traffic_attention import traffic_attention
from kernelforge.model.traffic_moe import traffic_moe
from kernelforge.problems import PRIMARY, GemmProblem, MoeProblem
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.types import AttentionSchedule, MoeSchedule
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.state import Trial
from search_fakes import ns_of

FIXTURE = Path(__file__).parent / "fixtures" / "agent_gemm_messages.json"
HW = prompt.load_hw_summary(paths.repo_root())
KINDS = ("gemm", "attention", "moe")
COUNTS = [300, 200, 250, 250, 300, 200, 250, 298]  # sums to tokens * top_k = 2048
MOE = PRIMARY["moe"]


def trials(problem, kind, n=4):
    out = []
    for i in range(n):
        raw = sample_raw(kind, np.random.default_rng(i))
        vs = validate_schedule(raw, problem)
        out.append(Trial(i, raw, "ok", vs.hash, ns_of(vs.hash) * 1000, f"r{i}", {}))
    out.append(
        Trial(n, {"__invalid__": "x"}, "invalid", None, None, None, {"error": "kc: not allowed"})
    )
    return out


def render(problem, history=(), best=None):
    kind = prompt.kind_of_problem(problem)
    return prompt.build_messages(
        problem,
        HW,
        prompt.schedule_schema(kind),
        list(history),
        best,
        expert_counts=COUNTS if isinstance(problem, MoeProblem) else None,
    )


# --- GEMM is byte-identical to what 8bb352b produced ------------------------------------------


def gemm_cases():
    rows = {}
    for name, problem in (
        ("gemm", PRIMARY["gemm"]),
        ("gemm_mlp", PRIMARY["gemm_mlp"]),
        ("gemm_bias", GemmProblem(129, 67, 300, "bias")),
    ):
        schema = prompt.schedule_schema("gemm")
        history = trials(problem, "gemm", 8)
        timing = {
            "median_ns": history[0].median_ns,
            "min_ns": 5,
            "p25_ns": 6,
            "p75_ns": 9,
            "cv": 0.0312345,
        }
        best = prompt.best_profile(problem, HW, history[0], timing)
        rows[name] = {
            "empty": prompt.build_messages(problem, HW, schema, [], None),
            "full": prompt.build_messages(problem, HW, schema, history, best),
        }
    return rows


def test_gemm_messages_are_byte_identical_to_the_pinned_fixture():
    pinned = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert json.loads(json.dumps(gemm_cases())) == pinned


# --- per-kind hashes ---------------------------------------------------------------------------


def edit(monkeypatch, block):
    template = prompt._template()
    marker = f"<!-- block: {block} -->"
    assert marker in template
    monkeypatch.setattr(prompt, "_template", lambda: template.replace(marker, marker + "\nEDIT"))


def hashes():
    return {kind: prompt.prompt_hash(kind) for kind in KINDS}


def test_each_kind_has_its_own_hash_and_unknown_kinds_are_refused():
    assert len(set(hashes().values())) == 3
    for bad in ("attention_unfused", "nope"):
        with pytest.raises(ValueError, match="no prompt"):
            prompt.prompt_hash(bad)


@pytest.mark.parametrize("kind", ["attention", "moe"])
def test_editing_a_kind_own_block_leaves_the_other_hashes_alone(monkeypatch, kind):
    before = hashes()
    own = [n for n in prompt.block_names(kind) if n.endswith(f"@{kind}")]
    assert own
    for name in own:
        edit(monkeypatch, name)
        after = hashes()
        assert after[kind] != before[kind], name
        assert all(after[k] == before[k] for k in KINDS if k != kind), name
        monkeypatch.undo()


def test_editing_a_gemm_block_leaves_attention_and_moe_alone(monkeypatch):
    before = hashes()
    for name in (n for n in prompt.block_names("gemm") if n.endswith("@gemm")):
        edit(monkeypatch, name)
        after = hashes()
        assert after["gemm"] != before["gemm"], name
        assert after["attention"] == before["attention"] and after["moe"] == before["moe"], name
        monkeypatch.undo()


def test_editing_a_shared_block_changes_every_hash(monkeypatch):
    before = hashes()
    shared = [n for n in prompt.block_names("gemm") if "@" not in n]
    assert {"system", "user", "reask", "no_history", "no_best"} <= set(shared)
    for name in shared:
        edit(monkeypatch, name)
        after = hashes()
        assert all(after[k] != before[k] for k in KINDS), name
        monkeypatch.undo()


def test_a_kind_hash_covers_exactly_the_blocks_its_prompt_uses(monkeypatch):
    """Every block a kind's hash covers shows up in what the model reads, and no block of
    another kind does."""
    import dataclasses

    template = prompt._template()
    problems = {
        "gemm": [PRIMARY["gemm"], PRIMARY["gemm_mlp"], GemmProblem(8, 8, 8, "bias")],
        "attention": [
            PRIMARY["attention"],
            dataclasses.replace(PRIMARY["attention"], causal=True),
        ],
        "moe": [MOE, dataclasses.replace(MOE, skew="half_to_one")],
    }
    marks = list(prompt._BLOCK.finditer(template))
    for kind in KINDS:
        names = set(prompt.block_names(kind))
        out = []
        for mark, following in zip(marks, [*marks[1:], None], strict=True):
            name = mark.group(1)
            body = template[mark.end() : following.start() if following else len(template)]
            tag = f"SENTINEL<{name}>" if name in names else f"OTHERKIND<{name}>"
            out.append(f"<!-- block: {name} -->\n{body.strip()} {tag}\n\n")
        rendered = "".join(out)
        monkeypatch.setattr(prompt, "_template", lambda text=rendered: text)
        seen = prompt.reask_message("e")
        for problem in problems[kind]:
            for history in ([], trials(problem, kind, 2)):
                seen += json.dumps(render(problem, history))
        for name in names:
            assert f"SENTINEL<{name}>" in seen, (kind, name)
        assert "OTHERKIND" not in seen, kind
        monkeypatch.undo()


# --- attention and MoE prompts -----------------------------------------------------------------


def test_the_attention_prompt_follows_the_five_items():
    problem = PRIMARY["attention"]
    history = trials(problem, "attention", 4)
    best = prompt.best_profile(problem, HW, history[0], {"median_ns": history[0].median_ns})
    system, user = (m["content"] for m in render(problem, history, best))
    assert "fused attention" in system and "FlashAttention" in system
    assert "heads=8" in user and "seq_len=2048" in user and "head_dim=64" in user
    assert "no mask" in user
    assert json.dumps(AttentionSchedule.model_json_schema(), indent=2, sort_keys=True) in user
    assert "register budget" in user and "exp_impl" in user
    for field in ("median_ns", "gflops", "pct_neon_peak", "pct_attainable", "bound", "dram_bytes"):
        assert field in user
    assert "peak_gflops" in user and "bw_gbps" in user
    assert "counters" not in user and "predicted" not in user and "cost model" not in user
    assert '"kind": "attention"' in user  # the history rows show the schedules


def test_the_moe_prompt_follows_the_five_items():
    history = trials(MOE, "moe", 4)
    system, user = (m["content"] for m in render(MOE, history, None))
    assert "mixture-of-experts" in system
    for fact in ("tokens=1024", "d_model=1024", "d_ff=2048", "experts=8", "top_k=2"):
        assert fact in user
    assert json.dumps(MoeSchedule.model_json_schema(), indent=2, sort_keys=True) in user
    assert "fuse_gating" in user and "by_expert" in user
    assert "not biased" in user
    for field in ("median_ns", "gflops", "pct_neon_peak", "pct_attainable", "bound", "dram_bytes"):
        assert field in user
    assert "counters" not in user and "predicted" not in user


def test_the_skewed_moe_problem_says_so():
    import dataclasses

    skewed = dataclasses.replace(MOE, skew="half_to_one")
    assert "biased towards expert 0" in render(skewed)[1]["content"]


def test_a_causal_attention_problem_says_so():
    import dataclasses

    causal = dataclasses.replace(PRIMARY["attention"], causal=True)
    assert "causal mask" in render(causal)[1]["content"]


def test_attention_profile_comes_from_traffic_attention():
    problem = PRIMARY["attention"]
    trial = trials(problem, "attention", 1)[0]
    hw = Hardware.from_dict(HW)
    schedule = validate_schedule(trial.raw, problem).schedule
    expected = traffic_attention(schedule, problem, hw)
    got = prompt.trial_profile(problem, hw, trial)
    assert got["gflops"] == round(expected.flops / trial.median_ns, 2)
    assert got["dram_bytes"] == int(expected.dram_bytes)
    assert set(got) == {"gflops", "pct_neon_peak", "pct_attainable", "bound", "dram_bytes"}


def test_moe_profile_comes_from_traffic_moe_with_the_routing():
    trial = trials(MOE, "moe", 1)[0]
    hw = Hardware.from_dict(HW)
    schedule = validate_schedule(trial.raw, MOE).schedule
    expected = traffic_moe(schedule, MOE, hw, COUNTS)
    got = prompt.trial_profile(MOE, hw, trial, COUNTS)
    assert got["gflops"] == round(expected.flops / trial.median_ns, 2)
    assert got["dram_bytes"] == int(expected.dram_bytes)
    one_expert = [2048, 0, 0, 0, 0, 0, 0, 0]  # experts that get no token cost nothing
    other = prompt.trial_profile(MOE, hw, trial, one_expert)
    assert other["dram_bytes"] != got["dram_bytes"]


def test_a_moe_prompt_without_the_routing_is_refused():
    with pytest.raises(ValueError, match="expert_counts"):
        prompt.build_messages(MOE, HW, prompt.schedule_schema("moe"), [], None)
    trial = trials(MOE, "moe", 1)[0]
    with pytest.raises(ValueError, match="expert_counts"):
        prompt.trial_profile(MOE, Hardware.from_dict(HW), trial)


def test_the_schema_of_each_kind_is_its_model_json_schema():
    assert prompt.schedule_schema("attention") == AttentionSchedule.model_json_schema()
    assert prompt.schedule_schema("moe") == MoeSchedule.model_json_schema()
    with pytest.raises(ValueError, match="no prompt"):
        prompt.schedule_schema("attention_unfused")


def test_history_rows_of_every_kind_use_the_declared_fields():
    hw = Hardware.from_dict(HW)
    for kind, problem in (
        ("gemm", PRIMARY["gemm"]),
        ("attention", PRIMARY["attention"]),
        ("moe", MOE),
    ):
        for trial in trials(problem, kind, 3):
            row = prompt._row(problem, hw, trial, COUNTS)
            assert set(row) <= set(prompt.ROW_FIELDS)


@pytest.mark.parametrize("name", ["gemm", "attention", "moe"])
def test_rendering_is_stable_per_kind(name):
    problem = PRIMARY[name]
    history = trials(problem, name, 3)
    assert render(problem, history) == render(problem, history)


def moe_block():
    return prompt._blocks()["constraints@moe"]


def test_the_moe_fusion_flags_are_described_as_the_kernel_does_them():
    text = moe_block()
    description = MoeSchedule.model_json_schema()["description"]
    for words in (text, description):
        assert "epilogue of the product before it" not in words
        assert "logits and the top-k softmax" in words  # fuse_gating: one pass per token
        assert "reads them back" in words  # ... instead of two passes through the workspace
        assert "epilogue of the first product" in words  # fuse_gelu
        assert "straight to its slot row" in words  # fuse_combine
    assert "fuse_gating" in text and "fuse_gelu" in text and "fuse_combine" in text


def test_the_moe_block_sizes_are_said_to_round_down():
    text = moe_block()
    assert "rounded down to a multiple" in text
    assert "mc=32 with mr=12 behaves as 24" in text


def test_the_moe_docstring_change_leaves_the_frozen_space_alone():
    from kernelforge.schedule.space import space_hash

    frozen = json.loads((paths.repo_root() / "results" / "space" / "moe.json").read_text())
    assert frozen["space_hash"] == space_hash("moe")
