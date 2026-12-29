# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-copy grouped 3D MoE adapter (256+ experts) with device-masked static stepping."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from ..core.moe_lazy_decay import normalize_active_expert_mask


class GroupedExpert3DAdapter:
    """Compact `[E, R, C]` view adapter for 256+ expert MoE layers (`_grouped_mm` / TE)."""

    def __init__(self, weight_3d: torch.Tensor) -> None:
        if not isinstance(weight_3d, torch.Tensor) or weight_3d.ndim != 3:
            raise ValueError(f"GroupedExpert3DAdapter expects a 3D [E, R, C] tensor, got {type(weight_3d).__name__}")
        self.weight_3d = weight_3d
        self.num_experts = int(weight_3d.shape[0])
        self.rows = int(weight_3d.shape[1])
        self.cols = int(weight_3d.shape[2])

    @classmethod
    def from_grouped_param_list(cls, experts: Sequence[nn.Parameter]) -> tuple[GroupedExpert3DAdapter, torch.Tensor]:
        """Pack a list of uniform 2D `[R, C]` expert parameters into one compact `[E, R, C]` buffer."""
        if not experts:
            raise ValueError("experts sequence must be non-empty.")
        ref = experts[0]
        if ref.ndim != 2:
            raise ValueError(f"Expected 2D expert weights, got shape {tuple(ref.shape)}")
        for exp in experts:
            if exp.shape != ref.shape or exp.dtype != ref.dtype or exp.device != ref.device:
                raise ValueError("All expert weights must share identical shape, dtype, and device.")
        packed = torch.stack([e.detach() for e in experts], dim=0).contiguous()
        return cls(packed), packed

    def expert_slice(self, expert_id: int) -> torch.Tensor:
        """Return a zero-copy 2D `[R, C]` view for `expert_id`."""
        eid = int(expert_id)
        if eid < 0 or eid >= self.num_experts:
            raise IndexError(f"expert_id {eid} out of range [0, {self.num_experts})")
        return self.weight_3d[eid]

    def build_static_active_mask(
        self,
        grad_3d: torch.Tensor,
        active_expert_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return a device-resident `{0, 1}` mask of shape `[E]` with zero host syncs."""
        if active_expert_mask is not None:
            return normalize_active_expert_mask(
                active_expert_mask, self.num_experts, self.weight_3d.device
            )
        return (grad_3d.reshape(self.num_experts, -1) != 0).any(dim=1).to(dtype=torch.uint8)

    def sync_back_to_param_list(self, experts: Sequence[nn.Parameter]) -> None:
        """Copy updated compact `[E, R, C]` slices back into legacy 2D expert parameters."""
        if len(experts) != self.num_experts:
            raise ValueError(f"Expected {self.num_experts} expert targets, got {len(experts)}")
        with torch.no_grad():
            for i, exp in enumerate(experts):
                exp.copy_(self.weight_3d[i])


def _safe_batched_polar_step(upd: torch.Tensor, ns_steps: int, eps: float) -> torch.Tensor:
    """Homogeneity-safe NS-5 step avoiding `0/0` NaNs on zero/inactive expert slabs."""
    f32 = upd.to(dtype=torch.float32)
    frob = torch.linalg.vector_norm(f32.reshape(f32.shape[0], -1), dim=1)
    is_nz = frob > float(eps)
    x = f32 / torch.where(is_nz, frob, torch.ones_like(frob)).view(-1, 1, 1)
    if int(x.shape[-2]) > int(x.shape[-1]):
        x = x.transpose(-2, -1)
    for _ in range(int(ns_steps)):
        gram = x @ x.transpose(-2, -1)
        x = 3.4445 * x + (-4.7750 * gram + 2.0315 * (gram @ gram)) @ x
    if int(f32.shape[-2]) > int(f32.shape[-1]):
        x = x.transpose(-2, -1)
    return torch.where(is_nz.view(-1, 1, 1), x, torch.zeros_like(x))


def _update_masked_momentum(
    grad_3d: torch.Tensor,
    momentum_3d: torch.Tensor,
    m_bool: torch.Tensor,
    beta: float,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    g_f32, mom_f32 = grad_3d.to(dtype=torch.float32), momentum_3d.to(dtype=torch.float32)
    mom_new = torch.where(m_bool, float(beta) * mom_f32 + (1.0 - float(beta)) * g_f32, mom_f32)
    upd = g_f32.lerp(mom_new, float(beta)) if nesterov else mom_new
    return mom_new, torch.where(m_bool, upd, torch.zeros_like(upd))


def _apply_masked_polar_update(
    weight_3d: torch.Tensor,
    ortho: torch.Tensor,
    m_bool: torch.Tensor,
    lr_t: torch.Tensor | float,
    wd_t: torch.Tensor | float,
) -> torch.Tensor:
    lr_v = (lr_t if isinstance(lr_t, torch.Tensor) else torch.tensor(float(lr_t), device=weight_3d.device)).to(torch.float32)
    wd_v = (wd_t if isinstance(wd_t, torch.Tensor) else torch.tensor(float(wd_t), device=weight_3d.device)).to(torch.float32)
    w_f32 = weight_3d.to(dtype=torch.float32)
    return torch.where(m_bool, w_f32 * (1.0 - lr_v * wd_v) - lr_v * ortho, w_f32)


@torch.no_grad()
def step_grouped_moe3d_polar_masked(
    weight_3d: torch.Tensor,
    grad_3d: torch.Tensor,
    momentum_3d: torch.Tensor,
    active_expert_mask: torch.Tensor | None = None,
    *,
    lr_t: torch.Tensor | float,
    wd_t: torch.Tensor | float = 0.0,
    beta: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Capturable static-grid 3D MoE Muon step with zero host syncs and inactive-expert guard."""
    if weight_3d.ndim != 3 or grad_3d.shape != weight_3d.shape or momentum_3d.shape != weight_3d.shape:
        raise ValueError("weight_3d, grad_3d, and momentum_3d must have matching 3D [E, R, C] shapes.")
    mask_u8 = GroupedExpert3DAdapter(weight_3d).build_static_active_mask(grad_3d, active_expert_mask)
    m_bool = (mask_u8 != 0).view(-1, 1, 1)
    mom_new, upd_masked = _update_masked_momentum(grad_3d, momentum_3d, m_bool, beta, nesterov)
    ortho = _safe_batched_polar_step(upd_masked, ns_steps=ns_steps, eps=eps)
    momentum_3d.copy_(mom_new.to(dtype=momentum_3d.dtype))
    weight_3d.copy_(_apply_masked_polar_update(weight_3d, ortho, m_bool, lr_t, wd_t).to(dtype=weight_3d.dtype))
    return mask_u8


def build_grouped_mm_view(adapter: GroupedExpert3DAdapter, offs: torch.Tensor) -> dict[str, Any]:
    """Return metadata describing a `torch._grouped_mm` compatible compact `[E, R, C]` binding."""
    return {
        "weight_3d": adapter.weight_3d,
        "num_experts": adapter.num_experts,
        "offs": offs,
        "has_torch_grouped_mm": hasattr(torch, "_grouped_mm"),
    }


__all__ = [
    "GroupedExpert3DAdapter",
    "build_grouped_mm_view",
    "step_grouped_moe3d_polar_masked",
]
