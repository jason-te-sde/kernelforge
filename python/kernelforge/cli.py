"""The `kf` command line."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from kernelforge import __version__, paths

HARDWARE_JSON = "results/hardware/m2.json"
QUIET_JSON = "results/hardware/quiet.json"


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

    load = commands.add_parser("load", help="machine load tools")
    load_commands = load.add_subparsers(dest="load_command", required=True)
    calibrate = load_commands.add_parser("calibrate", help="calibrate the quiet gate on idle")
    calibrate.add_argument("--seconds", type=float, default=60.0)
    calibrate.add_argument("--out", type=Path, default=None, help=f"default {QUIET_JSON}")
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
    elif args.command == "load":
        from kernelforge.evaluator import hwchar

        out = args.out if args.out is not None else paths.repo_root() / QUIET_JSON
        result = hwchar.calibrate_command(out, args.seconds)
        print(json.dumps({"wrote": _shown(out), **result}))
    return 0


def _shown(path: Path) -> str:
    """The path as printed: relative to the repository when it is inside it."""
    try:
        return paths.relative_to_repo(path)
    except ValueError:
        return path.name
