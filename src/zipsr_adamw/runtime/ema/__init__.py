# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Host-side Polyak / EDM2 / SWA EMA package."""
from __future__ import annotations
from ...core.primitives import unwrap_local as _unwrap_local
from .aggregators import _MAX_SCRATCH_F32_ELEMS, ShadowAggregator
from .engine import HostPolyakEMA, _HostEMADCPStateful, _materialize_dtensor
from .schedules import (
    EDM2_MAX_SIGMA_REL,
    DecaySchedule,
    EMAMode,
    HostEDM2MultiEMA,
    SWAWeightMode,
    edm2_exp_to_std,
    edm2_std_to_exp,
    solve_dual_regime_kkt,
    solve_dual_regime_weights,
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
    "solve_dual_regime_kkt",
    "solve_dual_regime_weights",
]
