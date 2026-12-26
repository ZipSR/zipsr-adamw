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
"""Single canonical device kernel tree (lazy PEP 562 namespace)."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "BackendProfile", "DEFAULT_BLOCKS_PER_PROGRAM", "TRITON_ZIPSR_AVAILABLE",
    "WEIGHT_MODE_BF16_INT8_KAHAN", "WEIGHT_MODE_BF16_RTN_ECO050", "WEIGHT_MODE_BF16_SR_NOECO",
    "WEIGHT_MODE_FP32_MASTER", "build_zipsr_v3_l1_tables", "derive_expert_seed",
    "detect_active_expert_mask", "init_moe3d_expert_state", "launch_zipsr_moe3d_step",
    "launch_zipsr_multitensor_step", "launch_zipsr_single_step", "moe_expert_state_geometry",
    "resolve_backend_profile", "step_moe3d_cpu_ref", "triton_launch_kwargs",
    "validate_triton_kernel_dtypes", "view_moe_experts_2d", "zipsr_adamw_4bit_moe3d_v3_kernel",
]  # fmt: skip

_BACKEND = frozenset(
    __all__[:8] + ["resolve_backend_profile", "triton_launch_kwargs", "validate_triton_kernel_dtypes"]
)  # fmt: skip
_TRITON_V3 = frozenset({"launch_zipsr_multitensor_step", "launch_zipsr_single_step"})
_MOE3D = frozenset(__all__) - _BACKEND - _TRITON_V3


def __getattr__(name: str) -> Any:
    if name in _BACKEND:
        mod = ".backend"
    elif name in _TRITON_V3:
        mod = ".triton_v3"
    elif name in _MOE3D:
        mod = ".triton_moe3d"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(mod, __name__), name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
