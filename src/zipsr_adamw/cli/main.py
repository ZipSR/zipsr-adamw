# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unified `zipsr` CLI dispatcher (`doctor`, `bench`, `convert`, `plan-memory`, `export-delta`, `skill`)."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def _dispatch(subcommand: str, args: list[str]) -> int:
    if subcommand == "doctor":
        from .doctor import main as doctor_main

        return int(doctor_main(args))
    if subcommand == "bench":
        from .bench import main as bench_main

        return int(bench_main(args))
    if subcommand == "convert":
        from .convert import main as convert_main

        return int(convert_main(args))
    if subcommand == "plan-memory":
        from .plan_memory import main as plan_main

        return int(plan_main(args))
    if subcommand == "export-delta":
        from .export_delta import main as export_main

        return int(export_main(args))
    if subcommand == "skill":
        from .skill import main as skill_main

        return int(skill_main(args))
    raise ValueError(f"Unsupported zipsr subcommand: {subcommand!r}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr",
        description="Unified ZipSR-AdamW command-line interface.",
        add_help=True,
    )
    parser.add_argument(
        "subcommand",
        choices=("doctor", "bench", "convert", "plan-memory", "export-delta", "skill"),
        help="Subcommand to execute.",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the selected subcommand.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(argv) if argv is not None else sys.argv[1:]
    if not raw or raw[0] in ("-h", "--help"):
        _build_parser().parse_args(raw or ["--help"])
        return 0
    if raw[0] == "--version":
        from .. import __version__

        print(f"zipsr-adamw {__version__}")
        return 0
    parser = _build_parser()
    ns = parser.parse_args(raw)
    forwarded = list(ns.args)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    return _dispatch(ns.subcommand, forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
