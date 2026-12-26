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
"""Host-side Polyak / EDM2 / SWA EMA package."""

from __future__ import annotations

from ...core.primitives import unwrap_local as _unwrap_local
from .aggregators import ShadowAggregator, _MAX_SCRATCH_F32_ELEMS
from .dcp import _HostEMADCPStateful, _materialize_dtensor
from .engine import HostPolyakEMA
from .multi_ema import HostEDM2MultiEMA
from .schedules import (
    EDM2_MAX_SIGMA_REL,
    DecaySchedule,
    EMAMode,
    SWAWeightMode,
    edm2_exp_to_std,
    edm2_std_to_exp,
)

__all__ = [
    "EDM2_MAX_SIGMA_REL",
    "DecaySchedule",
    "EMAMode",
    "HostEDM2MultiEMA",
    "HostPolyakEMA",
    "SWAWeightMode",
    "ShadowAggregator",
    "_HostEMADCPStateful",
    "_MAX_SCRATCH_F32_ELEMS",
    "_materialize_dtensor",
    "_unwrap_local",
    "edm2_exp_to_std",
    "edm2_std_to_exp",
]
