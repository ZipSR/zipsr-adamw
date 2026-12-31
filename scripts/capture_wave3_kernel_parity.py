# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Capture pre-refactor GPU kernel outputs into `tests/fixtures/kernel_parity/<vendor>/*.pt`."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "kernel_parity"


def _load_parity_mod() -> object:
    path = REPO_ROOT / "tests" / "gpu" / "test_kernel_bitwise_parity_gpu.py"
    spec = importlib.util.spec_from_file_location("wave3_parity_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _preserve_moe3d_4slot_monitor(data: dict[str, dict[str, torch.Tensor]]) -> dict[str, dict[str, torch.Tensor]]:
    # Preserve the legacy 4-slot monitor_row/monitor_cnt fixture contract (GUARD-W2B5-FIX-03 Option A).
    out: dict[str, dict[str, torch.Tensor]] = {}
    for case_name, case_tensors in data.items():
        new_case: dict[str, torch.Tensor] = {}
        for tname, t in case_tensors.items():
            if tname in ("monitor_row", "monitor_cnt") and t.ndim == 1 and t.shape[0] > 4:
                new_case[tname] = t[:4].clone()
            else:
                new_case[tname] = t
        out[case_name] = new_case
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture GPU kernel parity fixtures.")
    ap.add_argument(
        "--suites",
        default="",
        help="Comma-separated suite names to capture (default: all).",
    )
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: GPU required to capture Wave 3 kernel parity fixtures.")
    dev = torch.device("cuda", 0)
    mod = _load_parity_mod()
    vendor = str(mod._detect_fixture_vendor())  # type: ignore[attr-defined]
    out_dir = FIXTURE_DIR / vendor
    out_dir.mkdir(parents=True, exist_ok=True)
    collectors = dict(mod.COLLECTORS)  # type: ignore[attr-defined]
    wanted = [s.strip() for s in args.suites.split(",") if s.strip()] if args.suites else list(collectors.keys())
    unknown = [s for s in wanted if s not in collectors]
    if unknown:
        raise SystemExit(f"ERROR: unknown suites {unknown}; expected subset of {list(collectors.keys())}")
    total_bytes = 0
    for name in wanted:
        fn = collectors[name]
        data = fn(dev)  # type: ignore[operator]
        if name == "triton_moe3d":
            data = _preserve_moe3d_4slot_monitor(data)
        out_path = out_dir / f"{name}.pt"
        torch.save(data, out_path)
        sz = out_path.stat().st_size
        total_bytes += sz
        print(f"CAPTURED {vendor}/{name}: {len(data)} cases, {sz} bytes -> {vendor}/{out_path.name}")
    print(f"VENDOR={vendor}")
    print(f"TOTAL_FIXTURE_BYTES={total_bytes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
