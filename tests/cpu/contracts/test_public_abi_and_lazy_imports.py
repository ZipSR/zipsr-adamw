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
"""Frozen PUBLIC_ABI snapshot, lazy-import isolation, external PR lock, and serialization tests."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from tests.conftest import REPO_ROOT, SRC_ROOT

ABI_SNAPSHOT_PATH: Path = REPO_ROOT / "docs" / "PUBLIC_ABI.json"

_BLOCKED_OPTIONAL_DEPS: tuple[str, ...] = (
    "axolotl",
    "vllm",
    "sglang",
    "safetensors",
    "bitsandbytes",
    "trl",
    "verl",
    "torchao",
    "infinity",
    "megatrain",
    "wandb",
    "opentelemetry",
    "prometheus_client",
    "transformer_engine",
    "torchtitan",
    "diffusers",
    "lerobot",
    "draccus",
    "swift",
    "llamafactory",
    "zstandard",
    "peft",
    "liger_kernel",
)


def _load_snapshot() -> dict[str, Any]:
    return json.loads(ABI_SNAPSHOT_PATH.read_text(encoding="utf-8"))


def _canon_default(val: Any) -> tuple[bool, str | None]:
    if val is inspect.Parameter.empty:
        return False, None
    if type(val) is object:
        return True, "<SENTINEL>"
    if (
        isinstance(val, dataclasses._MISSING_TYPE)
        or val is dataclasses._HAS_DEFAULT_FACTORY
        or repr(val) == "<factory>"
    ):
        return True, "<FACTORY>"
    if isinstance(val, torch.dtype):
        return True, str(val)
    if val is None or isinstance(val, (bool, int, float, str)):
        return True, repr(val)
    if isinstance(val, tuple) and all(
        x is None or isinstance(x, (bool, int, float, str)) for x in val
    ):
        return True, repr(val)
    raise AssertionError(f"Unsupported default value in PUBLIC_ABI signature: {val!r}")


def _extract_params(obj: Any) -> list[dict[str, Any]]:
    sig = inspect.signature(obj)
    params: list[dict[str, Any]] = []
    for name, param in sig.parameters.items():
        has_default, default_canonical = _canon_default(param.default)
        params.append(
            {
                "name": name,
                "kind": param.kind.name,
                "has_default": has_default,
                "default_canonical": default_canonical,
            }
        )
    return params


def test_top_level_public_abi_matches_snapshot() -> None:
    snap = _load_snapshot()
    pkg = importlib.import_module("zipsr_adamw")

    assert sorted(pkg.__all__) == snap["top_level_all"]
    assert len(pkg.__all__) == 15

    for sym, spec in snap["top_level_exports"].items():
        obj = getattr(pkg, sym)
        kind = spec["kind"]
        if kind == "constant":
            assert sym == "__version__"
            assert isinstance(obj, str)
        elif kind == "class":
            assert inspect.isclass(obj), f"{sym} expected class"
            assert obj.__module__ == spec["defining_module"], sym
            assert _extract_params(obj) == spec["params"], f"Signature drift on {sym}"
        elif kind == "function":
            assert callable(obj) and not inspect.isclass(obj), f"{sym} expected function"
            assert obj.__module__ == spec["defining_module"], sym
            assert _extract_params(obj) == spec["params"], f"Signature drift on {sym}"
        else:
            raise AssertionError(f"Unknown export kind {kind!r} for {sym}")


def test_plugin_api_and_core_schema_match_snapshot() -> None:
    snap = _load_snapshot()
    papi_spec = snap["plugin_api"]
    papi = importlib.import_module(papi_spec["module"])

    for sym in papi_spec["frozen_exports"]:
        assert hasattr(papi, sym), f"Missing plugin_api export: {sym}"
    assert len(papi_spec["frozen_exports"]) == 10
    assert papi.ENTRY_POINT_GROUP == papi_spec["entry_point_group"]
    assert papi.ENV_KERNEL_BACKEND == papi_spec["env_kernel_backend"]
    assert dict(papi.STATE_LAYOUT_CONTRACT) == papi_spec["state_layout_contract"]
    assert sorted(papi.SUPPORTED_SCALAR_ABIS) == papi_spec["supported_scalar_abis"]

    schema_spec = snap["core_schema"]
    schema = importlib.import_module(schema_spec["module"])
    assert int(schema.ZIPSR_STATE_SCHEMA_VERSION) == schema_spec["state_schema_version"]
    assert list(schema.REQUIRED_META_KEYS) == schema_spec["required_meta_keys"]
    assert len(schema_spec["required_meta_keys"]) == 9
    assert len(schema_spec["conditional_meta_keys"]) == 8
    assert list(schema.SUPPORTED_MODES) == schema_spec["supported_modes"]
    assert {k: str(v) for k, v in sorted(schema.STATE_KEY_EXPECTED_DTYPES.items())} == (
        schema_spec["state_key_expected_dtypes"]
    )
    meta_sample = schema.build_state_meta(
        mode="bf16_sr_noeco",
        block_size=128,
        philox_rounds=7,
        use_l1_lut=True,
        use_cautious=True,
        cautious_2d_only=True,
        m_nf4_sr=False,
        emb_state_fp32=False,
        m_codebook="dyn4",
        cautious_max_scale=4.0,
        fp32_island_cautious=True,
    )
    for key in schema_spec["conditional_meta_keys"]:
        if key != "param_shapes":
            assert key in meta_sample, (
                f"Conditional schema key missing from build_state_meta: {key}"
            )


def test_import_zipsr_adamw_isolated_blocks_23_optional_deps() -> None:
    assert len(_BLOCKED_OPTIONAL_DEPS) == 23
    probe = r"""
import importlib.abc
import json
import sys

src_dir = sys.argv[1]
blocked = set(json.loads(sys.argv[2]))

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in blocked:
            raise ImportError(f"blocked optional dep: {fullname}")
        return None

sys.meta_path[:0] = [Blocker()]
sys.path[:0] = [src_dir]

import zipsr_adamw

loaded_pkg = sorted(m for m in sys.modules if m == "zipsr_adamw" or m.startswith("zipsr_adamw."))
assert loaded_pkg == ["zipsr_adamw"], f"Unexpected eager submodule load: {loaded_pkg}"
loaded_blocked = sorted(m for m in sys.modules if m.split(".")[0] in blocked)
assert loaded_blocked == [], f"Unexpected optional dependency load: {loaded_blocked}"
print("LAZY_IMPORT_OK")
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            probe,
            str(SRC_ROOT.parent),
            json.dumps(list(_BLOCKED_OPTIONAL_DEPS)),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "LAZY_IMPORT_OK" in proc.stdout


def test_external_pr_locks_and_state_subclass_module() -> None:
    snap = _load_snapshot()
    pr_lock = snap["external_pr_locks"]["huggingface_lerobot_pr_5829"]

    grouping_mod = importlib.import_module(pr_lock["grouping_function"]["module"])
    split_fn = getattr(grouping_mod, pr_lock["grouping_function"]["name"])
    assert _extract_params(split_fn) == pr_lock["grouping_function"]["params"]

    lerobot_spec = pr_lock["lerobot_module"]
    lerobot_mod = importlib.import_module(lerobot_spec["module"])
    assert sorted(lerobot_mod.__all__) == lerobot_spec["all_exports"]
    for sym in lerobot_spec["required_exports"]:
        assert hasattr(lerobot_mod, sym), f"Missing lerobot export: {sym}"

    opt_params = _extract_params(lerobot_mod.ZipSRLeRobotOptimizer)
    assert opt_params == lerobot_spec["optimizer_init_params"]
    st_param = next(p for p in opt_params if p["name"] == "safetensors_compat")
    assert st_param == {
        "name": "safetensors_compat",
        "kind": "KEYWORD_ONLY",
        "has_default": True,
        "default_canonical": "True",
    }

    pkg = importlib.import_module("zipsr_adamw")
    assert (
        pkg.ZipSRState4Bit.__module__ == snap["serialization_invariants"]["ZipSRState4Bit_module"]
    )
