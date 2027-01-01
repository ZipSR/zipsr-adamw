# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""`NVIDIA-NeMo/RL v0.8.0` & `Automodel v0.7.0` factory, IPC-ZMQ bridge, and `#5606/#5588` guards."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from ...optim import ZipSRAdamW
from ...runtime.builder import build_zipsr_adamw
from ...sync.bridges import DerivedPackedWeightCache, notify_post_inplace_sync

NEMO_RL_TARGET_VERSION: str = "0.8.0"
NEMO_AUTOMODEL_TARGET_VERSION: str = "0.7.0"


def _flatten_passed_params(params: Iterable[Any]) -> list[torch.Tensor]:
    items = list(params)
    if not items:
        raise ValueError("NeMo Automodel optimizer factory received empty params iterable.")
    out: list[torch.Tensor] = []
    for entry in items:
        if isinstance(entry, Mapping):
            grp_ps = entry.get("params")
            if grp_ps is None:
                raise ValueError("Parameter group mapping missing 'params' key.")
            sub = [grp_ps] if isinstance(grp_ps, torch.Tensor) else list(grp_ps)
            out.extend(sub)
        elif isinstance(entry, torch.Tensor):
            out.append(entry)
        else:
            raise TypeError(f"Expected Tensor or param-group dict in params, got {type(entry).__name__}.")
    if not out:
        raise ValueError("NeMo Automodel optimizer factory received zero parameter tensors.")
    return out


def build_nemo_automodel_optimizer_factory(
    model: nn.Module,
    *,
    mode: str = "bf16_sr_noeco",
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    **kwargs: Any,
) -> tuple[Callable[..., ZipSRAdamW], dict[str, Any]]:
    """Bind a `factory(params=..., **kwargs)` closure for `Automodel` `OptimizerFromFactoryConfig`."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be an nn.Module, got {type(model).__name__}.")
    owned_ids = {id(p) for p in model.parameters()}
    clean_kw: dict[str, Any] = {
        "mode": str(mode),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        **kwargs,
    }

    def _bound_automodel_factory(params: Iterable[Any] | None = None, **call_kw: Any) -> ZipSRAdamW:
        if params is not None:
            tensors = _flatten_passed_params(params)
            foreign = [i for i, p in enumerate(tensors) if id(p) not in owned_ids]
            if foreign:
                raise ValueError(
                    f"Passed params contain {len(foreign)} tensor(s) not owned by bound model; "
                    "refusing to bypass Emb32/LN32 grouping."
                )
        merged = dict(clean_kw)
        merged.update(call_kw)
        merged.setdefault("create_step_controller", False)
        return build_zipsr_adamw(model, **merged).optimizer

    return _bound_automodel_factory, dict(clean_kw)


def validate_nemo_automodel_guards(
    *,
    checkpoint_input_offload: bool = False,
    state_format: str = "packed",
    split_mxfp8: bool = False,
    allow_subclass_gpu_resident: bool = False,
    cache_full_attention: bool = False,
    checkpoint_group_size: int = 0,
    attn_backend: str = "sdpa",
) -> dict[str, Any]:
    """Fail-closed checks for `Automodel` PR `#5606` (subclass offload skip) and PR `#5588`."""
    uses_subclass = bool(split_mxfp8) or str(state_format).strip().lower() == "subclass"
    if checkpoint_input_offload and uses_subclass and not allow_subclass_gpu_resident:
        raise ValueError(
            "NEMO_PR5606_SUBCLASS_OFFLOAD_SKIPPED: CheckpointInputOffload skips torch.Tensor subclasses; "
            "pass allow_subclass_gpu_resident=True only after accounting for GPU-resident subclass memory."
        )
    if cache_full_attention:
        if isinstance(checkpoint_group_size, bool) or int(checkpoint_group_size) <= 0:
            raise ValueError(
                f"NEMO_PR5588_INVALID_GROUP_SIZE: cache_full_attention=True requires checkpoint_group_size > 0, "
                f"got {checkpoint_group_size!r}."
            )
        if str(attn_backend).strip().lower() != "te":
            raise ValueError(
                f"NEMO_PR5588_REQUIRES_TE_BACKEND: cache_full_attention=True requires attn_backend='te', "
                f"got {attn_backend!r}."
            )
    return {
        "pr5606_subclass_guard_ok": True,
        "pr5588_cache_full_attention_ok": True,
        "auto_ac_off_headroom_warning": bool(cache_full_attention),
        "subclass_gpu_resident_acknowledged": bool(
            checkpoint_input_offload and uses_subclass and allow_subclass_gpu_resident
        ),
    }


def sync_nemo_rl_via_ipc_zmq(
    worker: Any,
    model: nn.Module,
    *,
    weight_version: int,
    derived_cache: DerivedPackedWeightCache | None = None,
    post_inplace_sync_hooks: Sequence[Callable[[int, Mapping[str, torch.Tensor]], None]] | None = None,
) -> bool:
    """Invoke `VllmGenerationWorker.update_weights_via_ipc_zmq()`, fail-closed on `RefitAborted`."""
    sync_fn = getattr(worker, "update_weights_via_ipc_zmq", None)
    if not callable(sync_fn):
        raise ValueError("NeMo-RL worker must expose callable update_weights_via_ipc_zmq().")
    try:
        updated = bool(sync_fn())
    except Exception as exc:
        if type(exc).__name__ == "RefitAborted":
            raise
        raise RuntimeError(f"NeMo-RL IPC-ZMQ weight refit failed: {exc}") from exc
    if not updated:
        return False
    synced_map = {str(name): param.detach() for name, param in model.named_parameters()}
    hooks: list[Callable[[int, Mapping[str, torch.Tensor]], None]] = list(post_inplace_sync_hooks or ())
    if derived_cache is not None:
        hooks.insert(0, derived_cache.on_inplace_sync)
    notify_post_inplace_sync(hooks, int(weight_version), synced_map)
    return True


__all__ = [
    "NEMO_AUTOMODEL_TARGET_VERSION",
    "NEMO_RL_TARGET_VERSION",
    "build_nemo_automodel_optimizer_factory",
    "sync_nemo_rl_via_ipc_zmq",
    "validate_nemo_automodel_guards",
]
