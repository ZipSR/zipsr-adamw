# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Layer-4 telemetry metric schema, RLVR slot aliases, and canary logit digest."""
from __future__ import annotations

import torch

MONITOR_NUM_METRICS: int = 16
MONITOR_METRIC_KEYS: tuple[str, ...] = (
    "zipsr/sub_ulp_update_ratio",
    "zipsr/cautious_active_rate",
    "zipsr/m_scale_log_mean",
    "zipsr/v_scale_log_mean",
    "zipsr/lagged_clip_triggered",
    "zipsr/hsdp_hash_drift_flag",
    "zipsr/cold_expert_skip_ratio",
    "zipsr/nonfinite_step_flag",
    "zipsr/step_weight_flip_ratio",
    "zipsr/delta_overflow_block_ratio",
    "zipsr/anchor_staleness_lambda",
    "zipsr/update_ulp_snr_rho",
    "zipsr/reserved_slot_12",
    "zipsr/reserved_slot_13",
    "zipsr/reserved_slot_14",
    "zipsr/reserved_slot_15",
)
RLVR_MONITOR_SLOT_ALIASES: dict[str, str] = {
    "zipsr/rlvr_policy_entropy": "zipsr/reserved_slot_12",
    "zipsr/rlvr_ref_kl": "zipsr/reserved_slot_13",
    "zipsr/rlvr_spec_accept_rate": "zipsr/reserved_slot_14",
    "zipsr/sync_canary_logit_hash_drift": "zipsr/reserved_slot_15",
}
_METRIC_NAME_TO_IDX: dict[str, int] = {}
for _idx, _full_key in enumerate(MONITOR_METRIC_KEYS):
    _METRIC_NAME_TO_IDX[_full_key] = _idx
    _METRIC_NAME_TO_IDX[_full_key.split("/", 1)[1]] = _idx
for _alias_key, _slot_key in RLVR_MONITOR_SLOT_ALIASES.items():
    _slot_idx = _METRIC_NAME_TO_IDX[_slot_key]
    _METRIC_NAME_TO_IDX[_alias_key] = _slot_idx
    _METRIC_NAME_TO_IDX[_alias_key.split("/", 1)[1]] = _slot_idx
def compute_canary_logit_hash(logits: torch.Tensor) -> int:
    """Return a deterministic 64-bit bit-pattern digest for reload canary logit drift checks."""
    import hashlib
    from ...sync.safetensors_stream import tensor_raw_bytes_view
    raw = tensor_raw_bytes_view(logits)
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8, person=b"zipsr-canary").digest(), "little")
