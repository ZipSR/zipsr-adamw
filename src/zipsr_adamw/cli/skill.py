# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Bundled Agent Skill inspection and safe export CLI (`zipsr skill`)."""
from __future__ import annotations

import argparse
import importlib.resources as ir
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SKILL_RESOURCE_ROOT = "data/skill"


def _iter_skill_files() -> list[tuple[Path, bytes]]:
    root = ir.files("zipsr_adamw").joinpath(_SKILL_RESOURCE_ROOT)
    collected: list[tuple[Path, bytes]] = []

    def _walk(node: Any, rel: Path) -> None:
        for child in sorted(node.iterdir(), key=lambda item: item.name):
            child_rel = rel / child.name
            if child.is_dir():
                _walk(child, child_rel)
            elif child.is_file():
                collected.append((child_rel, child.read_bytes()))

    _walk(root, Path())
    if not any(rel.as_posix() == "SKILL.md" for rel, _ in collected):
        raise RuntimeError("Bundled data/skill/SKILL.md is missing from package data.")
    return collected


def _check_no_nul(raw_path: str) -> None:
    if "\x00" in raw_path:
        raise ValueError("Refusing NUL byte in export destination path.")


def _atomic_write_skill_file(path: Path, data: bytes) -> None:
    from ..sync.checkpoint_io import _reject_symlink

    _reject_symlink(path, "skill export output")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def print_skill_markdown() -> str:
    """Return the bundled `SKILL.md` markdown text via `importlib.resources`."""
    node = ir.files("zipsr_adamw").joinpath(_SKILL_RESOURCE_ROOT).joinpath("SKILL.md")
    return node.read_text(encoding="utf-8")


def export_skill_bundle(dest_dir: str | Path) -> list[Path]:
    """Safely export the bundled Agent Skill directory without traversal or symlink escapes."""
    from ..sync.checkpoint_io import _validate_safe_path

    raw = str(dest_dir)
    _check_no_nul(raw)
    if not raw.strip():
        raise ValueError("Refusing empty or whitespace-only export destination path.")
    base = _validate_safe_path(Path(raw), "skill export directory")
    base.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for rel, payload in _iter_skill_files():
        target = _validate_safe_path(rel, "skill export file", base_dir=base)
        _atomic_write_skill_file(target, payload)
        written.append(target)
    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr skill",
        description="Print or safely export the bundled ZipSR-AdamW Agent Skill.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--print", dest="do_print", action="store_true", help="Print SKILL.md to stdout.")
    group.add_argument("--export", metavar="DIR", help="Safely export SKILL.md and references/ into DIR.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    ns = _build_parser().parse_args(list(argv) if argv is not None else None)
    if ns.do_print:
        print(print_skill_markdown(), end="")
        return 0
    written = export_skill_bundle(str(ns.export))
    print(f"Exported {len(written)} skill files to {Path(str(ns.export))}")
    return 0


__all__ = ["export_skill_bundle", "main", "print_skill_markdown"]
