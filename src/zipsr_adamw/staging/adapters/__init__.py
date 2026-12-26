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
"""Quarantined third-party framework adapters pending upstream integration."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "DiffusersHostEMAAdapter", "DiffusersZipSRBundle", "ZipSRAxolotlPlugin",
    "ZipSRHostOptimizer", "ZipSRMultimodalOptimizerCallback",
    "attach_zipsr_to_megatrain", "build_diffusers_zipsr_bundle",
    "build_llamafactory_zipsr_optimizer", "patch_llamafactory_custom_trainer",
    "register_llamafactory_v1_plugin", "register_ms_swift_optimizer",
    "unfreeze_llamafactory_stage",
]  # fmt: skip

_MAP = {
    ".axolotl": frozenset({"ZipSRAxolotlPlugin"}),
    ".diffusers": frozenset({"DiffusersHostEMAAdapter", "DiffusersZipSRBundle", "build_diffusers_zipsr_bundle"}),
    ".llamafactory": frozenset({"build_llamafactory_zipsr_optimizer", "patch_llamafactory_custom_trainer", "register_llamafactory_v1_plugin", "unfreeze_llamafactory_stage"}),
    ".megatrain": frozenset({"ZipSRHostOptimizer", "attach_zipsr_to_megatrain"}),
    ".ms_swift": frozenset({"ZipSRMultimodalOptimizerCallback", "register_ms_swift_optimizer"}),
}  # fmt: skip


def __getattr__(name: str) -> Any:
    for mod, names in _MAP.items():
        if name in names:
            val = getattr(importlib.import_module(mod, __name__), name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
