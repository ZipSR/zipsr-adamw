# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Layer-0 parameter gradient source resolution and persistent `main_grad` guards."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch

from .primitives import unwrap_local

__all__ = (
    "clear_main_grads",
    "resolve_param_grad",
    "validate_main_grad_controller_compat",
    "validate_use_main_grad",
)


def validate_use_main_grad(use_main_grad: Any) -> bool:
    """Strictly require a boolean `use_main_grad` flag (reject truthy strings/ints/None)."""
    if not isinstance(use_main_grad, bool):
        raise TypeError(
            f"use_main_grad must be a bool, got {type(use_main_grad).__name__}: {use_main_grad!r}"
        )
    return use_main_grad


def validate_main_grad_controller_compat(use_main_grad: bool, step_controller: Any) -> None:
    """Fail closed when `use_main_grad=True` is paired with incompatible backward controllers."""
    if not use_main_grad or step_controller is None:
        return
    ctrl_bk = getattr(step_controller, "_backend", step_controller)
    accum_mode = getattr(step_controller, "accum_mode", None)
    if (
        bool(getattr(step_controller, "step_in_backward", False))
        or bool(getattr(ctrl_bk, "step_in_backward", False))
        or accum_mode == "step_in_backward"
        or type(ctrl_bk).__name__ == "FSDP2StepInBackwardController"
    ):
        raise ValueError(
            "use_main_grad=True is incompatible with step_in_backward=True "
            "(post_accumulate_grad_hook binds p.grad rather than persistent p.main_grad)."
        )
    if (
        bool(getattr(step_controller, "use_transient_fp32_grad", False))
        or bool(getattr(ctrl_bk, "use_transient_fp32_grad", False))
        or accum_mode == "transient_fp32"
    ):
        raise ValueError(
            "use_main_grad=True is incompatible with use_transient_fp32_grad=True "
            "(transient FP32 accumulation hooks bind p.grad rather than persistent p.main_grad)."
        )


def _validate_main_grad_tensor(
    p: torch.Tensor,
    mg: torch.Tensor,
    pg: torch.Tensor | None,
) -> torch.Tensor:
    p_loc = unwrap_local(p)
    mg_loc = unwrap_local(mg)
    if pg is not None and pg is not mg:
        pg_loc = unwrap_local(pg)
        if pg_loc.device != mg_loc.device or pg_loc.data_ptr() != mg_loc.data_ptr():
            raise RuntimeError(
                "Both p.grad and a distinct p.main_grad buffer are populated under "
                "use_main_grad=True; refusing ambiguous dual-gradient update."
            )
    if mg.is_sparse or mg_loc.is_sparse:
        raise RuntimeError("p.main_grad must be dense under use_main_grad=True.")
    if torch.is_complex(mg) or torch.is_complex(mg_loc):
        raise RuntimeError("p.main_grad must not be complex under use_main_grad=True.")
    if not mg_loc.is_floating_point():
        raise RuntimeError(
            f"p.main_grad must be floating-point under use_main_grad=True, got {mg_loc.dtype}."
        )
    if mg_loc.shape != p_loc.shape:
        raise RuntimeError(
            f"p.main_grad shape mismatch: {tuple(mg_loc.shape)} != {tuple(p_loc.shape)}."
        )
    if mg_loc.device != p_loc.device:
        raise RuntimeError(
            f"p.main_grad device mismatch: {mg_loc.device} != {p_loc.device}."
        )
    return mg


def resolve_param_grad(
    p: torch.Tensor,
    *,
    use_main_grad: bool = False,
    grad_override: torch.Tensor | None = None,
    transient_overrides: Mapping[int, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Resolve active gradient tensor with fail-closed `p.main_grad` handling."""
    if grad_override is not None:
        return grad_override
    if transient_overrides is not None:
        ov = transient_overrides.get(id(p))
        if ov is not None:
            return ov
    mg = getattr(p, "main_grad", None)
    pg = getattr(p, "grad", None)
    if mg is not None:
        if not use_main_grad:
            if pg is not None:
                return pg
            if isinstance(mg, torch.Tensor):
                raise RuntimeError(
                    "Detected p.main_grad while p.grad is None with use_main_grad=False; "
                    "pass use_main_grad=True (e.g., TransformerEngine fuse_wgrad_accumulation=True) "
                    "or bridge p.main_grad to p.grad to prevent silent skipped updates."
                )
            return None
        if not isinstance(mg, torch.Tensor):
            raise TypeError(
                f"p.main_grad must be a torch.Tensor under use_main_grad=True, "
                f"got {type(mg).__name__}."
            )
        return _validate_main_grad_tensor(p, mg, pg)
    return pg


def clear_main_grads(param_groups: Iterable[dict[str, Any]], *, set_to_none: bool) -> None:
    """Zero persistent `p.main_grad` buffers in-place without breaking slab `data_ptr()`."""
    del set_to_none
    for group in param_groups:
        for p in group.get("params", ()):
            mg = getattr(p, "main_grad", None)
            if isinstance(mg, torch.Tensor):
                mg.zero_()
            if hasattr(p, "grad_added_to_main_grad"):
                p.grad_added_to_main_grad = False
