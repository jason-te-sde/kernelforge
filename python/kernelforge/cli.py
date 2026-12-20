"""The `kf` command line."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from kernelforge import __version__, paths
from kernelforge.schedule.space import VALUE_SETS

HARDWARE_JSON = "results/hardware/m2.json"
QUIET_JSON = "results/hardware/quiet.json"
NOISE_JSON = "results/hardware/noise-check.json"
HEAT_JSON = "results/hardware/heat-check.json"
MICROKERNEL_JSON = "results/hardware/microkernel.json"
AGENT_DIR = "results/agent"
SMOKE_TRIALS = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kf", description="NEON kernel generator and autotuner for Apple M2."
    )
    parser.add_argument("--version", action="version", version=f"kernelforge {__version__}")
    commands = parser.add_subparsers(dest="command")

    hw = commands.add_parser("hw", help="measure the compute peak and bandwidth ceilings")
    hw.add_argument("--seconds", type=float, default=3.0, help="seconds per run (default 3)")
    hw.add_argument("--runs", type=int, default=3, help="runs per cell, median taken (default 3)")
    hw.add_argument("--out", type=Path, default=None, help=f"result file (default {HARDWARE_JSON})")
    hw.add_argument(
        "--tool-dir", type=Path, default=None, help="directory of kf-peak and kf-stream"
    )
    hw.add_argument("--plot", type=Path, default=None, help="also write the ceilings plot (SVG)")

    exp = commands.add_parser(
        "exp-throughput",
        help="measure exp_libm and exp_neon_poly (ns per element) into the micro-kernel file",
    )
    exp.add_argument("--seconds", type=float, default=0.2, help="seconds per repeat (default 0.2)")
    exp.add_argument("--repeats", type=int, default=5, help="repeats, median taken (default 5)")
    exp.add_argument("--out", type=Path, default=None, help=f"default {MICROKERNEL_JSON}")
    exp.add_argument("--tool-dir", type=Path, default=None, help="directory of kf-microkernel")

    calibrate = commands.add_parser(
        "calibrate", help="derive a tolerance from validation runs (no timing)"
    )
    calibrate_commands = calibrate.add_subparsers(dest="calibrate_command", required=True)
    attention = calibrate_commands.add_parser(
        "attention", help="tau_att: four times the largest libm error (spec 8.2)"
    )
    attention.add_argument("--out", type=Path, default=None, help="also write the report here")
    moe = calibrate_commands.add_parser(
        "moe", help="tau_moe: four times the largest error over the MoE calibration set"
    )
    moe.add_argument("--out", type=Path, default=None, help="also write the report here")

    load = commands.add_parser("load", help="machine load tools")
    load_commands = load.add_subparsers(dest="load_command", required=True)
    quiet = load_commands.add_parser("calibrate", help="calibrate the quiet gate on idle")
    quiet.add_argument("--seconds", type=float, default=60.0)
    quiet.add_argument("--out", type=Path, default=None, help=f"default {QUIET_JSON}")

    evaluate = commands.add_parser("eval", help="evaluate one schedule on a primary problem")
    evaluate.add_argument("--problem", required=True, help="a key of PRIMARY, e.g. gemm")
    evaluate.add_argument("--schedule", type=Path, required=True, help="a schedule JSON file")
    evaluate.add_argument("--headline", action="store_true", help="quiet loads and clean tree only")
    evaluate.add_argument("--no-quiet-gate", action="store_true", help="CI only: do not gate")
    evaluate.add_argument("--force", action="store_true", help="measure again even if stored")

    window = commands.add_parser("window", help="measurement windows")
    window_commands = window.add_subparsers(dest="window_command", required=True)
    opened = window_commands.add_parser("open", help="open a window (at most 3 hours)")
    opened.add_argument("--hours", type=float, default=3.0)
    window_commands.add_parser("close", help="close the window")
    window_commands.add_parser("status", help="show the open window, if any")

    noise = commands.add_parser("noise-check", help="slowdown of a kernel beside busy processes")
    noise.add_argument("--problem", default="gemm", help="a key of PRIMARY (default gemm)")
    noise.add_argument("--out", type=Path, default=None, help=f"default {NOISE_JSON}")

    heat = commands.add_parser(
        "heat-check", help="slowdown of the planned best kernel under load and after a rest"
    )
    heat.add_argument("--problem", default="gemm", help="a problem key of the headline plan")
    heat.add_argument("--hot-seconds", type=float, default=240.0, help="continuous load")
    heat.add_argument(
        "--rest-seconds", type=float, default=300.0, help="idle time before the rested runs"
    )
    heat.add_argument("--rested-runs", type=int, default=5)
    heat.add_argument(
        "--entry",
        action="append",
        default=None,
        metavar="ID",
        help="a plan entry id to time (repeat to time several in turn); default: the best of "
        "--problem",
    )
    heat.add_argument(
        "--tail-seconds",
        type=float,
        default=60.0,
        help="the end of the load that the summary compares with the first timing",
    )
    heat.add_argument("--out", type=Path, default=None, help=f"default {HEAT_JSON}")

    check = commands.add_parser(
        "check-flaw",
        help="prove that the validation catches one deliberate flaw (CAUGHT, exit 0, or MISSED)",
    )
    check.add_argument("flaw", help="one of the names in include/kf/kernels/flaws.h")
    check.add_argument(
        "--control",
        action="store_true",
        help="build the same schedules without the flaw and require every one to be ok",
    )
    check.add_argument(
        "--tsan-bench",
        type=Path,
        default=None,
        help="partition_overlap: a ThreadSanitizer kf-bench; a reported race is a catch too",
    )

    space = commands.add_parser("space", help="schedule spaces")
    space_commands = space.add_subparsers(dest="space_command", required=True)
    freeze = space_commands.add_parser("freeze", help="write results/space/<kind>.json")
    freeze.add_argument("--kind", required=True, choices=sorted(VALUE_SETS))
    search = commands.add_parser("search", help="run one search on a primary problem")
    search.add_argument("--method", required=True, choices=["random", "cost", "agent"])
    search.add_argument("--problem", required=True, help="a key of PRIMARY, e.g. gemm")
    search.add_argument("--kind", default=None, help="schedule kind (default: the problem's)")
    search.add_argument("--seed", type=int, default=None, help="random and cost runs: 0-9")
    search.add_argument(
        "--fix", action="append", default=[], metavar="NAME=VALUE", help="hold a parameter fixed"
    )
    search.add_argument(
        "--models", default=None, help="agent runs: three model ids, comma-separated"
    )
    search.add_argument("--rounds", type=int, default=None, help="agent runs: rounds per model")
    search.add_argument(
        "--smoke",
        action="store_true",
        help="agent runs: 2 trials per model, logged under results/agent/smoke and kept out of "
        "analysis; measured into a scratch store, without the quiet gate",
    )
    search.add_argument("--budget", type=int, default=100, help="trials (pre-registered: 100)")
    search.add_argument("--no-quiet-gate", action="store_true", help="CI only: do not gate")

    analyze = commands.add_parser("analyze", help="summarise the search runs of a problem")
    analyze.add_argument("--problem", required=True, help="a key of PRIMARY, e.g. gemm")
    analyze.add_argument(
        "--remeasure",
        action="store_true",
        help="measure the noisy records within 2x of the best known again, until none is left "
        "or the window closes (no summary)",
    )
    analyze.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="write the summary even while noisy records within 2x of the best are unresolved",
    )
    analyze.add_argument("--no-quiet-gate", action="store_true", help="CI only: do not gate")

    headline = commands.add_parser(
        "headline", help="the final measurements of one window: re-measure, baselines, determinism"
    )
    headline_mode = headline.add_mutually_exclusive_group(required=True)
    headline_mode.add_argument("--window", type=int, choices=[1, 2, 3])
    headline_mode.add_argument(
        "--plan",
        action="store_true",
        help="fix the list all three windows time; run once before window 1 and commit it",
    )
    headline_mode.add_argument(
        "--settle",
        action="store_true",
        help="read the windows into results/headline/settled.json (times nothing)",
    )

    baseline = commands.add_parser("baseline", help="time the PyTorch baselines")
    baseline.add_argument("--problem", action="append", default=None, help="a problem key")
    baseline.add_argument("--threads", type=int, action="append", default=None)
    baseline.add_argument("--out", type=Path, default=None, help="default results/baseline")

    e2e = commands.add_parser(
        "e2e", help="time a Transformer block with the kernelforge ops and with PyTorch"
    )
    e2e.add_argument("--threads", type=int, default=8)
    e2e.add_argument("--repeats", type=int, default=30)
    e2e.add_argument("--out", type=Path, default=None, help="default results/e2e/block.json")

    report = commands.add_parser("report", help="render tables and figures from committed results")
    report.add_argument("--out", type=Path, required=True, help="directory to write into")

    reproduce = commands.add_parser("reproduce", help="rebuild and re-check the claims")
    mode = reproduce.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="validate on small shapes, no timing")
    mode.add_argument("--full", action="store_true", help="every section 5.4 shape, hours")
    mode.add_argument("--replay", action="store_true", help="re-measure the committed proposals")

    export = commands.add_parser("export-best", help="write the best-known kernels as sources")
    export.add_argument("--out", type=Path, default=None, help="default generated/")

    diagnose = load_commands.add_parser(
        "diagnose",
        help="print the sampler's load figures next to psutil's whole-machine busy cores",
    )
    diagnose.add_argument("--seconds", type=int, default=30)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "hw":
        from kernelforge.evaluator import hwchar

        out = args.out if args.out is not None else paths.repo_root() / HARDWARE_JSON
        result = hwchar.hw_command(out, args.seconds, args.runs, args.tool_dir)
        if args.plot is not None:
            from kernelforge.model.hardware import Hardware
            from kernelforge.report.plots import plot_roofline_ceilings

            plot_roofline_ceilings(Hardware.from_dict(result), args.plot)
        print(json.dumps({"wrote": _shown(out), "load_class": result["load_class"]}))
    elif args.command == "calibrate":
        from kernelforge.evaluator import calibrate

        if args.calibrate_command == "moe":
            report = calibrate.calibrate_moe(args.out)
        else:
            report = calibrate.calibrate_attention(args.out)
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
    elif args.command == "exp-throughput":
        from kernelforge.evaluator import hwchar

        out = args.out if args.out is not None else paths.repo_root() / MICROKERNEL_JSON
        entry = hwchar.exp_throughput_command(out, args.seconds, args.repeats, args.tool_dir)
        print(json.dumps({"wrote": _shown(out), "ns_per_element": entry["ns_per_element"]}))
    elif args.command == "load" and args.load_command == "diagnose":
        from kernelforge.evaluator import hwchar

        reference = hwchar.WholeMachineReference()
        source = hwchar.default_cpu_source()
        print("sample  reference  total  own  other  excess  (cores)")
        for i, row in enumerate(hwchar.diagnose(source, reference.busy_cores, args.seconds)):
            print(
                f"{i:6d}  {row['reference_cores']:9.2f}  {row['total_cores']:5.2f}  "
                f"{row['own_cores']:3.2f}  {row['other_cores']:5.2f}  {row['excess']:6.2f}"
            )
    elif args.command == "load":
        from kernelforge.evaluator import hwchar

        out = args.out if args.out is not None else paths.repo_root() / QUIET_JSON
        result = hwchar.calibrate_command(out, args.seconds)
        print(json.dumps({"wrote": _shown(out), **result}))
    elif args.command == "eval":
        return _eval_command(args)
    elif args.command == "window":
        return _window_command(args)
    elif args.command == "noise-check":
        return _noise_command(args)
    elif args.command == "heat-check":
        return _heat_command(args)
    elif args.command == "check-flaw":
        return _check_flaw_command(args)
    elif args.command == "search":
        return _search_command(args)
    elif args.command == "analyze":
        return _analyze_command(args)
    elif args.command == "headline":
        return _headline_command(args)
    elif args.command == "baseline":
        return _baseline_command(args)
    elif args.command == "e2e":
        return _e2e_command(args)
    elif args.command == "report":
        return _report_command(args)
    elif args.command == "reproduce":
        return _reproduce_command(args)
    elif args.command == "export-best":
        return _export_command(args)
    elif args.command == "space":
        from kernelforge.schedule.space import freeze

        print(json.dumps({"wrote": _shown(freeze(args.kind, paths.repo_root()))}))
    return 0


def _check_flaw_command(args: argparse.Namespace) -> int:
    from kernelforge.codegen.neon.common import KNOWN_FLAWS
    from kernelforge.evaluator import flaws

    if args.flaw not in KNOWN_FLAWS:
        print(
            f"kf check-flaw: unknown flaw {args.flaw!r}: one of {', '.join(KNOWN_FLAWS)}",
            file=sys.stderr,
        )
        return 2
    try:
        passed = flaws.check_flaw(
            args.flaw,
            control=args.control,
            tsan_bench=flaws.tsan_bench_from(args.tsan_bench),
            report=print,
        )
    except ValueError as error:
        print(f"kf check-flaw: {error}", file=sys.stderr)
        return 2
    return 0 if passed else 1


def _make_evaluator(store, quiet_gate: bool):  # noqa: ANN001, ANN202
    """An Evaluator on the real machine, with its load sampler running (the caller stops it)."""
    import time

    from kernelforge.codegen.compile import KernelCache, default_flags
    from kernelforge.evaluator import hwchar
    from kernelforge.evaluator.bench import bench_binary
    from kernelforge.evaluator.evaluator import Evaluator
    from kernelforge.evaluator.load import LoadSampler

    root = paths.repo_root()
    sampler = LoadSampler()
    sampler.start()
    if quiet_gate:
        time.sleep(3.0)  # let the ring buffer hold a few samples before the first judgement
    evaluator = Evaluator(
        store,
        sampler,
        KernelCache.default(),
        default_flags(root),
        bench_binary(),
        root,
        quiet_gate=quiet_gate,
        thresholds=hwchar.load_thresholds(root / QUIET_JSON),
    )
    return evaluator, sampler


def _expert_counts(problem) -> list[int] | None:  # noqa: ANN001
    """The tokens each expert receives under the reference routing of the search inputs, for a MoE
    problem; None for any other. The fp64 reference is computed once and cached."""
    from kernelforge.evaluator.bench import bench_binary
    from kernelforge.evaluator.evaluator import INPUT_SEED
    from kernelforge.evaluator.routing import moe_expert_counts
    from kernelforge.problems import MoeProblem

    if not isinstance(problem, MoeProblem):
        return None
    return moe_expert_counts(
        problem, INPUT_SEED, bench_binary().parent / "kf-ref-dump", paths.cache_dir() / "reference"
    )


def _eval_command(args: argparse.Namespace) -> int:
    from kernelforge.evaluator.store import MeasurementStore
    from kernelforge.problems import PRIMARY
    from kernelforge.schedule.validate import validate_schedule

    if args.problem not in PRIMARY:
        raise SystemExit(f"kf eval: unknown problem {args.problem!r}: one of {sorted(PRIMARY)}")
    raw = json.loads(args.schedule.read_text(encoding="utf-8"))
    vs = validate_schedule(raw, PRIMARY[args.problem])
    evaluator, sampler = _make_evaluator(
        MeasurementStore(paths.repo_root()), quiet_gate=not args.no_quiet_gate
    )
    try:
        result = evaluator.evaluate(vs, headline=args.headline, force_remeasure=args.force)
    finally:
        sampler.stop()
    print(json.dumps(asdict(result)))
    return 0


def _model_inputs(root: Path):  # noqa: ANN202
    """The measured hardware and micro-kernel efficiencies the cost model needs."""
    from kernelforge.evaluator.machine import load_hardware, load_micro_efficiency

    for name in (HARDWARE_JSON, MICROKERNEL_JSON):
        if not (root / name).is_file():
            raise SystemExit(
                f"kf: {name} is missing: run `kf hw` and `kf-microkernel` (see docs/cost-model.md)"
            )
    hw = load_hardware(root / HARDWARE_JSON)
    return hw, load_micro_efficiency(root / MICROKERNEL_JSON, hw)


def _make_agent_backend():  # noqa: ANN202
    """The live backend. The key must be set: nothing is logged before this succeeds."""
    from kernelforge.agent.client import ACCEPTED_EXTRA_PARAMS, LiveBackend, MissingApiKey

    backend = LiveBackend(extra_params=ACCEPTED_EXTRA_PARAMS)
    try:
        backend.require_key()
    except MissingApiKey as error:
        raise SystemExit(f"kf search: {error}") from None
    return backend


def _agent_search_command(args: argparse.Namespace) -> int:
    from kernelforge.agent import prompt
    from kernelforge.agent.pricing import PRICES
    from kernelforge.agent.spend import SpendLedger
    from kernelforge.evaluator.evaluator import PausedOutsideWindow
    from kernelforge.evaluator.store import MeasurementStore
    from kernelforge.problems import PRIMARY, problem_id
    from kernelforge.search.agent_search import completed_rounds, run_agent_rounds

    if args.seed is not None:
        raise SystemExit("kf search: --seed does not apply to --method agent")
    if args.fix:
        raise SystemExit("kf search: --fix does not apply to --method agent")
    if not args.models:
        raise SystemExit("kf search: --method agent needs --models (comma-separated model ids)")
    if args.smoke and args.rounds not in (None, 1):
        raise SystemExit("kf search: --smoke is one round")
    if not args.smoke and (args.rounds is None or args.rounds < 1):
        raise SystemExit("kf search: --method agent needs --rounds (at least 1)")
    problem = PRIMARY[args.problem]
    if args.kind is not None and args.kind != prompt.kind_of_problem(problem):
        raise SystemExit(
            f"kf search: the agent searches kind {prompt.kind_of_problem(problem)!r} on problem "
            f"{args.problem!r}, not {args.kind!r}"
            + (
                " (the unfused baseline is searched by random search only)"
                if args.kind == "attention_unfused"
                else ""
            )
        )
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for model in models:
        if model not in PRICES:
            raise SystemExit(f"kf search: unknown model {model!r}: one of {sorted(PRICES)}")
    if len(set(models)) != len(models):
        raise SystemExit("kf search: --models lists a model twice")
    backend = _make_agent_backend()  # before any log is written
    counts = _expert_counts(problem)  # the reference routing; None unless the problem is MoE
    root = paths.repo_root()
    ledger = SpendLedger(root / AGENT_DIR / "spend.jsonl")
    scratch = None
    if args.smoke:
        # Smoke measurements go to a scratch store, so no unquiet record reaches results/.
        import tempfile

        scratch = tempfile.TemporaryDirectory(prefix="kf-smoke-")
        store = MeasurementStore(Path(scratch.name))
        log_dir = root / AGENT_DIR / "smoke"
    else:
        store = MeasurementStore(root)
        log_dir = root / "results" / "search" / problem_id(PRIMARY[args.problem])
    evaluator, sampler = _make_evaluator(store, quiet_gate=not (args.no_quiet_gate or args.smoke))
    paused = False
    produced: list[Path] = []
    try:
        produced = run_agent_rounds(
            models,
            args.problem,
            1 if args.smoke else args.rounds,
            ledger,
            evaluator,
            log_dir,
            backend=backend,
            experiment=not args.smoke,
            hw_summary=prompt.load_hw_summary(root),
            store=store,
            expert_counts=counts,
            budget=SMOKE_TRIALS if args.smoke else 100,
            smoke=args.smoke,
        )
    except PausedOutsideWindow as error:
        paused = True
        print(f"kf search: paused: {error}", file=sys.stderr)
    finally:
        sampler.stop()
        if scratch is not None:
            scratch.cleanup()
    print(
        json.dumps(
            {
                "logs": [_shown(p) for p in produced if p.is_file()],
                "rounds_completed": (
                    len([p for p in produced if p.is_file()]) // len(models)
                    if args.smoke
                    else completed_rounds(models, args.problem, args.rounds, log_dir)
                ),
                "spend_usd": round(ledger.total(), 4),
                "paused": paused,
            }
        )
    )
    return 0


def _search_command(args: argparse.Namespace) -> int:
    from kernelforge.evaluator.evaluator import PausedOutsideWindow
    from kernelforge.evaluator.store import MeasurementStore
    from kernelforge.problems import PRIMARY, problem_id
    from kernelforge.search.cost_search import CostModelSearch
    from kernelforge.search.random_search import RandomSearch
    from kernelforge.search.runner import RunSpec, make_run_id, read_log, run_search
    from kernelforge.search.state import kind_of, kinds_of, parse_fixed

    if args.problem not in PRIMARY:
        raise SystemExit(f"kf search: unknown problem {args.problem!r}: one of {sorted(PRIMARY)}")
    if args.method == "agent":
        return _agent_search_command(args)
    if args.seed is None:
        raise SystemExit(f"kf search: --method {args.method} needs --seed")
    problem = PRIMARY[args.problem]
    default_kind = kind_of(problem)
    kind = args.kind if args.kind is not None else default_kind
    if kind not in kinds_of(problem):
        raise SystemExit(
            f"kf search: problem {args.problem!r} is tuned by kind(s) "
            f"{', '.join(kinds_of(problem))}, not {kind!r}"
        )
    try:
        fixed = parse_fixed(kind, args.fix)
    except ValueError as error:
        raise SystemExit(f"kf search: {error}") from None
    root = paths.repo_root()
    if args.method == "cost":
        hw, eff = _model_inputs(root)
        method = CostModelSearch(hw, eff, kind, fixed=fixed, expert_counts=_expert_counts(problem))
    else:
        method = RandomSearch(kind, fixed=fixed)
    spec = RunSpec(
        make_run_id(
            args.method,
            args.problem,
            seed=args.seed,
            fixed=fixed,
            kind=None if kind == default_kind else kind,
        ),
        args.method,
        args.problem,
        args.seed,
        None,
        args.budget,
        fixed,
        kind,
    )
    log_dir = root / "results" / "search" / problem_id(problem)
    evaluator, sampler = _make_evaluator(MeasurementStore(root), quiet_gate=not args.no_quiet_gate)
    paused = False
    try:
        log_path = run_search(spec, method, evaluator, log_dir)
    except PausedOutsideWindow as error:
        paused = True
        log_path = log_dir / f"{spec.run_id}.jsonl"
        print(f"kf search: paused: {error}", file=sys.stderr)
    finally:
        sampler.stop()
    done = len(read_log(log_path).trials) if log_path.is_file() else 0
    print(
        json.dumps(
            {"run_id": spec.run_id, "log": _shown(log_path), "trials": done, "paused": paused}
        )
    )
    return 0


def _analyze_command(args: argparse.Namespace) -> int:
    from kernelforge.evaluator.evaluator import PausedOutsideWindow
    from kernelforge.evaluator.store import MeasurementStore
    from kernelforge.problems import PRIMARY
    from kernelforge.search import analysis

    if args.problem not in PRIMARY:
        raise SystemExit(f"kf analyze: unknown problem {args.problem!r}: one of {sorted(PRIMARY)}")
    root = paths.repo_root()
    store = MeasurementStore(root)
    try:
        if args.remeasure:
            evaluator, sampler = _make_evaluator(store, quiet_gate=not args.no_quiet_gate)
            try:
                from kernelforge.evaluator import window

                report = analysis.remeasure(
                    store,
                    args.problem,
                    lambda vs: evaluator.evaluate(vs, truncate=False, force_remeasure=True),
                    keep_going=lambda: window.current_window() is not None,
                )
            except PausedOutsideWindow as error:
                print(f"kf analyze: paused: {error}", file=sys.stderr)
                report = {"paused": True}
            finally:
                sampler.stop()
            print(json.dumps({"remeasure": report}))
            return 0
        hw, eff = _model_inputs(root)
        counts = _expert_counts(PRIMARY[args.problem])
        summary = analysis.summarize(store, args.problem, hw, eff, counts)
        if not summary["complete"] and not args.allow_incomplete:
            raise SystemExit(
                f"kf analyze: {summary['unresolved_noisy_within_2x']} noisy records within 2x of "
                f"the best known time are not measured again: run "
                f"`kf analyze --problem {args.problem} --remeasure` in a measurement window "
                "(or pass --allow-incomplete for a summary marked incomplete)"
            )
    except ValueError as error:
        raise SystemExit(f"kf analyze: {error}") from None
    out = analysis.write_summary(store, args.problem, summary)
    print(
        json.dumps(
            {
                "wrote": _shown(out),
                "best_known": summary["best_known"],
                "complete": summary["complete"],
                "unresolved_noisy_within_2x": summary["unresolved_noisy_within_2x"],
            }
        )
    )
    return 0


def _headline_command(args: argparse.Namespace) -> int:
    from kernelforge import headline
    from kernelforge.evaluator.evaluator import PausedOutsideWindow
    from kernelforge.evaluator.store import DirtyTreeError

    if args.settle:
        from kernelforge import paths
        from kernelforge.report.settled import write_settled

        try:
            written = write_settled(paths.repo_root())
        except ValueError as error:
            print(f"kf headline: {error}", file=sys.stderr)
            return 1
        print(json.dumps({"wrote": _shown(written)}))
        return 0
    try:
        out = headline.write_plan() if args.plan else headline.run_headline(args.window)
    except (headline.WindowRequired, DirtyTreeError, PausedOutsideWindow, ValueError) as error:
        print(f"kf headline: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"wrote": _shown(out)}))
    return 0


def _baseline_command(args: argparse.Namespace) -> int:
    from kernelforge import headline
    from kernelforge.evaluator.evaluator import PausedOutsideWindow
    from kernelforge.evaluator.store import MeasurementStore
    from kernelforge.search.best import all_problems

    problems = all_problems()
    keys = args.problem or list(problems)
    unknown = [k for k in keys if k not in problems]
    if unknown:
        raise SystemExit(f"kf baseline: unknown problem(s) {unknown}: one of {sorted(problems)}")
    root = paths.repo_root()
    out = args.out if args.out is not None else root / "results" / "baseline"
    evaluator, sampler = _make_evaluator(MeasurementStore(root), quiet_gate=True)
    try:
        written = headline.run_baselines(
            {k: problems[k] for k in keys},
            args.threads or list(headline.BASELINE_THREADS),
            out,
            evaluator=evaluator,
        )
    except PausedOutsideWindow as error:
        print(f"kf baseline: paused: {error}", file=sys.stderr)
        return 1
    finally:
        sampler.stop()
    print(json.dumps({"wrote": [_shown(p) for p in written]}))
    return 0


def _e2e_command(args: argparse.Namespace) -> int:
    from kernelforge.evaluator.evaluator import PausedOutsideWindow
    from kernelforge.evaluator.store import MeasurementStore

    try:
        from kernelforge.torch_ops import e2e
    except ImportError as error:
        print(
            f"kf e2e: the native module is not built ({error}); see docs/torch-ops.md",
            file=sys.stderr,
        )
        return 1
    root = paths.repo_root()
    out = args.out if args.out is not None else root / e2e.RESULT
    evaluator, sampler = _make_evaluator(MeasurementStore(root), quiet_gate=True)
    try:
        written = e2e.run_e2e(out, evaluator=evaluator, threads=args.threads, repeats=args.repeats)
    except PausedOutsideWindow as error:
        print(f"kf e2e: paused: {error}", file=sys.stderr)
        return 1
    except (e2e.StaleBuildError, ValueError) as error:
        print(f"kf e2e: {error}", file=sys.stderr)
        return 1
    finally:
        sampler.stop()
    print(json.dumps({"wrote": _shown(written)}))
    return 0


def _report_command(args: argparse.Namespace) -> int:
    from kernelforge.problems import PRIMARY
    from kernelforge.report.build import build_report

    try:
        counts = _expert_counts(PRIMARY["moe"])  # the MoE roofline point needs the routing
    except (FileNotFoundError, OSError):
        counts = None  # kf-ref-dump is not built: the MoE point is left out
    written = build_report(paths.repo_root(), args.out, counts)
    print(json.dumps({"wrote": [_shown(p) for p in written]}))
    return 0


def _reproduce_command(args: argparse.Namespace) -> int:
    from kernelforge import reproduce
    from kernelforge.codegen.compile import KernelCache
    from kernelforge.evaluator.bench import bench_binary
    from kernelforge.evaluator.evaluator import PausedOutsideWindow
    from kernelforge.evaluator.store import MeasurementStore

    root = paths.repo_root()
    if args.quick:
        status, lines = reproduce.quick(root, KernelCache.default(), bench_binary())
        print("\n".join(lines))
        return status
    # --full and --replay time kernels, in a scratch store: these are not search data.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="kf-reproduce-") as scratch:
        evaluator, sampler = _make_evaluator(MeasurementStore(Path(scratch)), quiet_gate=True)
        try:
            if args.full:
                status, lines = reproduce.full(root, evaluator)
            else:
                counts, lines = reproduce.replay(root, evaluator)
                status = 0 if counts["ok"] == counts["proposals"] else 1
            print("\n".join(lines))
            return status
        except PausedOutsideWindow as error:
            print(f"kf reproduce: paused: {error}", file=sys.stderr)
            return 1
        finally:
            sampler.stop()


def _export_command(args: argparse.Namespace) -> int:
    from kernelforge.evaluator.store import MeasurementStore
    from kernelforge.report.export import export_best

    root = paths.repo_root()
    out = args.out if args.out is not None else root / "generated"
    result = export_best(MeasurementStore(root), root, out)
    print(f"source: {result['source']}")
    for name in result["exported"]:
        print(f"exported {_shown(out / name)}")
    for key, reason in sorted(result["skipped"].items()):
        print(f"skipped {key}: {reason}")
    return 0


def _window_command(args: argparse.Namespace) -> int:
    from kernelforge.evaluator import window

    if args.window_command == "open":
        window.open_window(args.hours)
    elif args.window_command == "close":
        window.close_window()
    current = window.current_window()
    print(
        json.dumps(
            {"open": current is not None}
            if current is None
            else {
                "open": True,
                "id": current.id,
                "expires_at": current.expires_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
    )
    return 0


def _noise_command(args: argparse.Namespace) -> int:
    import tempfile

    from kernelforge.evaluator.noise import NOISE_SCHEDULE, busy_loops, noise_check
    from kernelforge.evaluator.store import MeasurementStore
    from kernelforge.problems import PRIMARY, problem_id
    from kernelforge.schedule.validate import validate_schedule

    root = paths.repo_root()
    problem = PRIMARY[args.problem]
    out = args.out if args.out is not None else root / NOISE_JSON
    # A scratch store: these timings are not search data and must not enter the real one.
    with tempfile.TemporaryDirectory(prefix="kf-noise-") as scratch:
        store = MeasurementStore(Path(scratch))
        quiet_eval, sampler = _make_evaluator(store, quiet_gate=True)
        loaded_eval, loaded_sampler = _make_evaluator(store, quiet_gate=False)

        def measure(threads: int, loaded: bool) -> int:
            vs = validate_schedule({**NOISE_SCHEDULE, "threads": threads}, problem)
            evaluator = loaded_eval if loaded else quiet_eval
            result = evaluator.evaluate(vs, truncate=False, force_remeasure=True)
            if result.median_ns is None:
                raise SystemExit(f"kf noise-check: the noise schedule gave {result.status}")
            return result.median_ns

        try:
            record = noise_check(measure, busy_loops, out, root / QUIET_JSON, problem_id(problem))
        finally:
            sampler.stop()
            loaded_sampler.stop()
    print(json.dumps({"wrote": _shown(out), "remeasure_all_noisy": record["remeasure_all_noisy"]}))
    return 0


def _heat_command(args: argparse.Namespace) -> int:
    import time

    from kernelforge import headline
    from kernelforge.codegen import generate
    from kernelforge.codegen.compile import KernelCache, default_flags
    from kernelforge.evaluator.bench import BenchResult, bench_binary, run_bench
    from kernelforge.evaluator.evaluator import INPUT_SEED, TOLERANCES_FILE
    from kernelforge.evaluator.heat import heat_check
    from kernelforge.evaluator.lock import MachineLock
    from kernelforge.evaluator.machine import machine_record, parse_therm, run_text
    from kernelforge.problems import problem_id
    from kernelforge.schedule.validate import validate_schedule

    root = paths.repo_root()
    out = args.out if args.out is not None else root / HEAT_JSON
    try:
        entries, _ = headline.load_plan(root)
    except ValueError as error:
        raise SystemExit(f"kf heat-check: {error}") from error
    if args.entry:
        by_id = {e.id: e for e in entries}
        for entry_id in args.entry:
            if entry_id not in by_id:
                raise SystemExit(f"kf heat-check: {entry_id} is not an entry of the headline plan")
        chosen = [by_id[entry_id] for entry_id in dict.fromkeys(args.entry)]
    else:
        best = next(
            (e for e in entries if e.problem_key == args.problem and "best" in e.roles), None
        )
        if best is None:
            raise SystemExit(
                f"kf heat-check: the headline plan has no best entry for {args.problem}"
            )
        chosen = [best]
    kernels = []
    for entry in chosen:
        vs = validate_schedule(entry.raw, entry.problem)
        kernels.append((entry, vs, KernelCache.default().build(generate(vs), default_flags(root))))
    exe = bench_binary()

    # Each timing is a fresh kf-bench process, timed as the headline times it. Nothing is stored.
    def measure_one(entry: Any, vs: Any, lib: Any) -> Callable[[], list[int]]:
        def measure() -> list[int]:
            result = run_bench(
                exe,
                lib,
                vs.problem,
                seed=INPUT_SEED,
                mode="validate-time",
                timing=dict(headline.HEADLINE_TIMING),
                workers=vs.schedule.threads,
                reference_cache=paths.cache_dir() / "reference",
                tolerances=root / TOLERANCES_FILE,
            )
            if not isinstance(result, BenchResult) or result.status != "ok":
                raise SystemExit(f"kf heat-check: {entry.id} did not time cleanly: {result}")
            return list(result.timing["samples_ns"])

        return measure

    measures = {entry.id: measure_one(entry, vs, lib) for entry, vs, lib in kernels}

    def thermal() -> str | None:
        return parse_therm(run_text(["pmset", "-g", "therm"]))

    several = len(chosen) > 1
    meta = {
        "problem": problem_id(chosen[0].problem),
        "entry": [e.id for e in chosen] if several else chosen[0].id,
        "schedule_hash": [e.schedule_hash for e in chosen] if several else chosen[0].schedule_hash,
        "plan": headline.PLAN_FILE.as_posix(),
        "timing": dict(headline.HEADLINE_TIMING),
        "machine": machine_record(),
    }
    with MachineLock():
        record = heat_check(
            measures,
            time.monotonic,
            time.sleep,
            thermal,
            out,
            meta,
            hot_s=args.hot_seconds,
            rest_s=args.rest_seconds,
            rested_runs=args.rested_runs,
            tail_s=args.tail_seconds,
        )
    summary = record["summary"]
    shown: dict[str, Any] = {"wrote": _shown(out)}
    if several:
        shown["entries"] = {
            entry_id: {
                "hot_slowdown": round(per["hot_slowdown"], 3),
                "rested_slowdown": round(per["rested_slowdown"], 3),
            }
            for entry_id, per in summary["entries"].items()
        }
        if "pairs" in summary:
            shown["hot_ratio_median"] = round(summary["pairs"]["hot_ratio_median"], 3)
    else:
        shown["hot_slowdown"] = round(summary["hot_slowdown"], 3)
        shown["rested_slowdown"] = round(summary["rested_slowdown"], 3)
    print(json.dumps(shown))
    return 0


def _shown(path: Path) -> str:
    """The path as printed: relative to the repository when it is inside it."""
    try:
        return paths.relative_to_repo(path)
    except ValueError:
        return path.name
