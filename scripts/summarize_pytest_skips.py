#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Classify pytest `-rs` SKIPPED lines by reason (`no_gpu`, `optional_dep`, `platform`, `other`)."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

_SKIP_LINE_RE = re.compile(r"^SKIPPED\s+(?:\[(\d+)\]\s+)?([^:]+(?::\d+)?):\s*(.+)$")


def classify_skip_reason(reason: str) -> str:
    low = reason.lower()
    if any(tok in low for tok in ("cuda", "rocm", "gpu", "hip", "mps", "no device")):
        return "no_gpu"
    if any(
        tok in low
        for tok in (
            "not installed",
            "missing",
            "no module",
            "triton",
            "deepspeed",
            "safetensors",
            "transformers",
            "z3",
            "tla",
            "optional",
        )
    ):
        return "optional_dep"
    if any(tok in low for tok in ("platform", "linux", "darwin", "windows", "x86_64", "aarch64")):
        return "platform"
    return "other"


def summarize_skip_text(text: str) -> dict[str, object]:
    counts: Counter[str] = Counter()
    samples: dict[str, list[str]] = {}
    for raw in text.splitlines():
        m = _SKIP_LINE_RE.match(raw.strip())
        if m is None:
            continue
        n_hits = int(m.group(1)) if m.group(1) else 1
        loc, reason = m.group(2), m.group(3).strip()
        cat = classify_skip_reason(reason)
        counts[cat] += n_hits
        bucket = samples.setdefault(cat, [])
        if len(bucket) < 3:
            bucket.append(f"{loc}: {reason}")
    return {"total_skipped": sum(counts.values()), "categories": dict(sorted(counts.items())), "samples": samples}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    text = Path(args[0]).read_text(encoding="utf-8") if args else sys.stdin.read()
    print(json.dumps(summarize_skip_text(text), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
