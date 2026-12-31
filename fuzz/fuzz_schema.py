#!/usr/bin/env python3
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
"""ClusterFuzzLite / atheris harness targeting `zipsr_meta` and `load_state_dict`.

Ensures untrusted or corrupted optimizer metadata fails closed with `ValueError`
(or `KeyError`/`TypeError`) without crashes, OOM allocations, recursion bombs, or hangs.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import torch
import torch.nn as nn

try:
    import atheris
except ImportError:
    atheris = None

if atheris is not None:
    with atheris.instrument_imports():
        from zipsr_adamw import ZipSRAdamW
        from zipsr_adamw.core.schema import (
            SUPPORTED_MODES,
            build_state_meta,
            migrate_v1_state_dict,
            validate_state_meta,
            validate_state_tensor_dtypes,
        )
else:
    from zipsr_adamw import ZipSRAdamW
    from zipsr_adamw.core.schema import (
        SUPPORTED_MODES,
        build_state_meta,
        migrate_v1_state_dict,
        validate_state_meta,
        validate_state_tensor_dtypes,
    )

_MAX_JSON_DEPTH = 16
_MODEL = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
_OPT = ZipSRAdamW(_MODEL.parameters(), lr=1e-3, mode="bf16_sr_noeco", min_numel=128)
_EXPECTED_META = build_state_meta(
    mode="bf16_sr_noeco",
    block_size=128,
    philox_rounds=7,
    use_l1_lut=True,
    use_cautious=True,
    cautious_2d_only=True,
    m_nf4_sr=False,
    emb_state_fp32=False,
    triton_kernel_version="v3",
    expert_chunked_3d=False,
    ema_world_size=1,
)
_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def _json_depth_within_limit(obj: Any, *, max_depth: int = _MAX_JSON_DEPTH) -> bool:
    """Iterative depth check avoiding Python recursion on deeply nested JSON payloads."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            return False
        seen += 1
        if seen > 1024:
            return False
        if isinstance(cur, dict):
            if len(cur) > 64:
                return False
            for val in cur.values():
                if isinstance(val, (dict, list)):
                    stack.append((val, depth + 1))
        elif isinstance(cur, list):
            if len(cur) > 64:
                return False
            for val in cur:
                if isinstance(val, (dict, list)):
                    stack.append((val, depth + 1))
    return True


def _raw_json_nesting_ok(raw: str, *, max_depth: int = _MAX_JSON_DEPTH) -> bool:
    """Iterative pre-parse bracket depth bound preventing stdlib `json.loads` recursion bombs."""
    depth = 0
    in_str = False
    esc = False
    for ch in raw:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                return False
        elif ch in "}]":
            depth = max(0, depth - 1)
    return True


def _make_synthetic_state(b0: int, b1: int) -> dict[int, dict[str, Any]]:
    """Build lightweight synthetic optimizer state entries to exercise tensor deserialization."""
    variant = b0 % 4
    dt = _DTYPES[b1 % len(_DTYPES)]
    if variant == 0:
        # Packed 4-bit block-128 state for 16x16 (= 256 elems, 2 blocks).
        m_scale = torch.full((2,), float("nan") if (b1 & 1) else 0.1, dtype=torch.float32)
        v_scale = torch.full((2,), -1.0 if (b1 & 2) else 0.01, dtype=torch.float32)
        return {
            0: {
                "step": int(b1 % 16) + 1,
                "m_q": torch.zeros((2, 64), dtype=dt if (b1 & 4) else torch.uint8),
                "m_scale": m_scale,
                "v_q": torch.zeros((2, 64), dtype=torch.uint8),
                "v_scale": v_scale,
                "param_shape": (16, 16),
            }
        }
    if variant == 1:
        # FP32 exp_avg / exp_avg_sq state with optional dtype/shape mutation.
        sh = (16, 16) if (b1 & 1) == 0 else (8, 8)
        return {
            0: {
                "step": int(b1 % 8) + 1,
                "exp_avg": torch.zeros(sh, dtype=dt),
                "exp_avg_sq": torch.zeros(sh, dtype=torch.float32),
            }
        }
    if variant == 2:
        # Wrongly shaped packed entry.
        return {
            0: {
                "step": 1,
                "m_q": torch.zeros(1 + (b1 % 7), dtype=dt),
                "v_q": torch.zeros(1, dtype=torch.uint8),
            }
        }
    return {}


def _fuzz_one_meta(raw_meta: Any) -> None:
    if isinstance(raw_meta, dict):
        try:
            validate_state_meta(raw_meta, _EXPECTED_META)
        except (ValueError, TypeError, KeyError):
            pass


def _fuzz_one_load(data: bytes) -> None:
    if len(data) < 2 or len(data) > 4096:
        return
    raw_text = data.decode("utf-8", errors="ignore")
    decoded: Any = None
    if _raw_json_nesting_ok(raw_text):
        try:
            decoded = json.loads(raw_text)
        except ValueError:
            decoded = None

    b0, b1 = data[0], data[1]
    synth_state = _make_synthetic_state(b0, b1)
    base_pg = [
        {
            "params": [0],
            "lr": 1e-3,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "weight_decay": 0.0,
        }
    ]

    if isinstance(decoded, dict) and _json_depth_within_limit(decoded):
        _fuzz_one_meta(decoded)
        if len(decoded) <= 32:
            sd_v1: dict[str, Any] = {"state": synth_state, "param_groups": [], "zipsr_meta": decoded}
            try:
                migrate_v1_state_dict(sd_v1)
            except (ValueError, TypeError, KeyError):
                pass
            sd_load = {"state": synth_state, "param_groups": base_pg, "zipsr_meta": decoded}
            try:
                _OPT.load_state_dict(sd_load)
            except (ValueError, TypeError, KeyError):
                pass

    mode = SUPPORTED_MODES[b0 % len(SUPPORTED_MODES)] if (b0 & 1) else f"bad_{b0}"
    mutated = dict(_EXPECTED_META)
    if (b0 >> 1) & 1:
        mutated["schema_version"] = b1
    if (b0 >> 2) & 1:
        mutated["block_size"] = 1 << (b1 % 10)
    if (b0 >> 3) & 1:
        mutated["mode"] = mode
    _fuzz_one_meta(mutated)

    if synth_state:
        sd_synth = {"state": synth_state, "param_groups": base_pg, "zipsr_meta": dict(_EXPECTED_META)}
        try:
            _OPT.load_state_dict(sd_synth)
        except (ValueError, TypeError, KeyError):
            pass

    dt = _DTYPES[b1 % len(_DTYPES)]
    fake_state = {0: {"m_q": torch.zeros(1, dtype=dt), "v_q": torch.zeros(1, dtype=torch.uint8)}}
    try:
        validate_state_tensor_dtypes(fake_state)
    except (ValueError, TypeError):
        pass


def TestOneInput(data: bytes) -> None:
    _fuzz_one_load(data)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)
    require_atheris = "--require-atheris" in args
    smoke_mode = "--smoke" in args
    if require_atheris and atheris is None:
        print("ERROR: --require-atheris set but atheris is not installed.", file=sys.stderr)
        return 2
    if smoke_mode or atheris is None:
        deep_nested = b'{"a":' + (b"[" * 560) + b"0" + (b"]" * 560) + b"}"
        seeds = [
            b'{"schema_version": 999}',
            b'{"schema_version": 2, "block_size": 64, "mode": "fp32_master"}',
            b'{"mode": "invalid"}',
            bytes([0x00, 0x00, 0x01, 0x02]),
            bytes([0x01, 0x03, 0x01, 0x02]),
            bytes([0x02, 0x05, 0x00, 0x00]),
            bytes([0xFF, 0x03, 0x01, 0x02]),
            bytes([0x07, 0x02, 0x00, 0x00]),
            deep_nested,
        ]
        for s in seeds:
            TestOneInput(s)
        print("FUZZ_SCHEMA_SMOKE_OK", len(seeds))
        return 0
    fuzz_args = [a for a in args if a != "--require-atheris"]
    atheris.Setup(fuzz_args, TestOneInput)
    atheris.Fuzz()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
