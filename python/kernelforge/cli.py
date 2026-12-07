"""The `kf` command line."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from kernelforge import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kf", description="NEON kernel generator and autotuner for Apple M2."
    )
    parser.add_argument("--version", action="version", version=f"kernelforge {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    return 0
