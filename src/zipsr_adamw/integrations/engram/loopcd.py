# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Cleanroom `LoopCD-POSTECH` / `LoopCD-Apple` operators and adapters (`arXiv:2609.24196v1`, `2610.02185v1`)."""
from __future__ import annotations

import warnings
from typing import Any

import torch

VALID_READOUT_MODES: tuple[str, ...] = (
    "calibrated_native",
    "cached_draft_logits",
    "readonly_output_head",
    "uncalibrated_lens",
)


def loopcd_postech_logits(
    z_early: torch.Tensor,
    z_late: torch.Tensor,
    *,
    lam: float = 0.2,
    alpha: float = 0.1,
) -> torch.Tensor:
    """Cleanroom `LoopCD-POSTECH` (`arXiv:2609.24196v1`): FP32 masked contrastive log-probs."""
    if float(lam) < 0.0:
        raise ValueError(f"LoopCD-POSTECH requires lam >= 0.0, got {lam}.")
    if not (0.0 < float(alpha) <= 1.0):
        raise ValueError(f"LoopCD-POSTECH requires 0 < alpha <= 1.0, got {alpha}.")
    ze = z_early.to(dtype=torch.float32)
    zl = z_late.to(dtype=torch.float32)
    pe = torch.softmax(ze, dim=-1)
    head_mask = pe >= (float(alpha) * pe.amax(dim=-1, keepdim=True))
    score = torch.log_softmax(zl, dim=-1) - float(lam) * torch.log_softmax(ze, dim=-1)
    return torch.where(head_mask, score, torch.full_like(score, float("-inf")))


def detect_hard_tokens(
    logits_by_loop: list[torch.Tensor],
    *,
    margin_threshold: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute margin drop `d = max_i m_i - m_R` and bool hard-token mask (`d >= threshold`)."""
    if len(logits_by_loop) < 2:
        raise ValueError("detect_hard_tokens requires at least 2 loop logit tensors.")
    z_r = logits_by_loop[-1].to(dtype=torch.float32)
    y_star = z_r.argmax(dim=-1, keepdim=True)
    margins: list[torch.Tensor] = []
    for z_i in logits_by_loop:
        zf = z_i.to(dtype=torch.float32)
        z_y = torch.gather(zf, dim=-1, index=y_star).squeeze(-1)
        masked = zf.clone().scatter_(dim=-1, index=y_star, value=float("-inf"))
        margins.append(z_y - masked.amax(dim=-1))
    stack_m = torch.stack(margins, dim=0)
    d = stack_m.amax(dim=0) - margins[-1]
    return d, d >= float(margin_threshold)


def loopcd_apple_hidden(
    h_early: torch.Tensor,
    h_late: torch.Tensor,
    *,
    omega: float = 0.25,
) -> torch.Tensor:
    """Cleanroom `LoopCD-Apple` hidden extrapolation (`arXiv:2610.02185v1`) in FP32."""
    if float(omega) < 0.0 or float(omega) > 0.6:
        raise ValueError(f"LoopCD-Hidden rejects omega outside [0.0, 0.6], got {omega}.")
    hl = h_late.to(dtype=torch.float32)
    he = h_early.to(dtype=torch.float32)
    return hl + float(omega) * (hl - he)


def loopcd_apple_logits(
    z_early: torch.Tensor,
    z_late: torch.Tensor,
    *,
    omega: float = 0.25,
    adaptive: bool = False,
    omega_max: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cleanroom `LoopCD-Apple` logit extrapolation with optional Top-2 margin adaptive gate."""
    zl = z_late.to(dtype=torch.float32)
    ze = z_early.to(dtype=torch.float32)
    if adaptive:
        if not (0.5 <= float(omega_max) <= 1.0):
            raise ValueError(f"Adaptive omega_max must lie in [0.5, 1.0], got {omega_max}.")
        top2 = torch.topk(torch.softmax(zl, dim=-1), k=2, dim=-1).values
        margin = top2[..., 0] - top2[..., 1]
        w_eff = (float(omega_max) * (1.0 - margin)).unsqueeze(-1)
    else:
        if float(omega) < 0.0 or float(omega) > 0.6:
            raise ValueError(f"Fixed LoopCD-Logits rejects omega outside [0.0, 0.6], got {omega}.")
        w_eff = torch.full((*zl.shape[:-1], 1), float(omega), dtype=torch.float32, device=zl.device)
    return zl + w_eff * (zl - ze), w_eff.squeeze(-1)


def _check_readout_mode(mode: str, allowed: tuple[str, ...]) -> None:
    if mode not in VALID_READOUT_MODES:
        raise ValueError(f"Unknown readout_mode={mode!r}; expected {VALID_READOUT_MODES}.")
    if mode == "uncalibrated_lens":
        raise ValueError("readout_mode='uncalibrated_lens' is rejected fail-closed by default.")
    if mode not in allowed:
        raise ValueError(f"readout_mode={mode!r} unsupported by adapter; allowed={allowed}.")


def extract_last_token_2d(
    h_2d: torch.Tensor,
    *,
    batch_size: int = 1,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack 2D `[T_valid, H]` packed stream via explicit `cu_seqlens` (`WBF-ENG-03(2)`)."""
    if h_2d.ndim != 2:
        raise ValueError(f"Expected 2D packed tensor [T_valid, H], got shape {tuple(h_2d.shape)}.")
    if cu_seqlens is None:
        if int(batch_size) > 1:
            raise ValueError("WBF-ENG-03: 2D packed stream with batch_size > 1 requires explicit cu_seqlens.")
        return h_2d[-1:]
    cu = cu_seqlens.to(dtype=torch.int64, device=h_2d.device).reshape(-1)
    if cu.numel() < 2 or int(cu[0].item()) != 0 or int(cu[-1].item()) != int(h_2d.shape[0]):
        raise ValueError("Invalid cu_seqlens for 2D packed stream length.")
    last_idx = cu[1:] - 1
    return h_2d.index_select(0, last_idx)


class LoopArchitectureAdapter:
    """Base protocol for compliant looped-LLM architectures (`Dory2`, `Ouro`, `Huginn`)."""

    allowed_readouts: tuple[str, ...] = ("calibrated_native",)
    default_early_loop_idx: int = 1

    def resolve_hook_targets(self) -> tuple[str, ...]:
        raise NotImplementedError

    def reconstruct_loop_state(self, loop_idx: int, raw: torch.Tensor) -> torch.Tensor:
        return raw

    def readout_logits(
        self, model: Any, h_k: torch.Tensor, *, mode: str = "calibrated_native", **kwargs: Any
    ) -> torch.Tensor:
        _check_readout_mode(mode, self.allowed_readouts)
        raise NotImplementedError


class Dory2Adapter(LoopArchitectureAdapter):
    """`Dory 2.0-4B` (`OpenMDW-1.1`) adapter guarding `loop_seam.exit_gate` & `2D` streams."""

    allowed_readouts: tuple[str, ...] = ("cached_draft_logits", "readonly_output_head")
    default_early_loop_idx: int = 1

    def resolve_hook_targets(self) -> tuple[str, ...]:
        # Strictly hook `model.loop_seam.exit_gate` (never `model.loop_seam` whose `.exit()` skips `.forward()`).
        return ("model.state_update", "model.loop_seam.exit_gate")

    def readout_logits(
        self,
        model: Any,
        h_k: torch.Tensor,
        *,
        mode: str = "cached_draft_logits",
        z_draft_1: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        batch_size: int = 1,
        **kwargs: Any,
    ) -> torch.Tensor:
        _check_readout_mode(mode, self.allowed_readouts)
        if mode == "cached_draft_logits":
            if z_draft_1 is None:
                raise ValueError("cached_draft_logits requires precomputed z_draft_1 tensor.")
            return z_draft_1
        h_sel = extract_last_token_2d(h_k, batch_size=batch_size, cu_seqlens=cu_seqlens)
        return model(h_sel)


class OuroAdapter(LoopArchitectureAdapter):
    """`ByteDance/Ouro-1.4B` (`Apache-2.0`) adapter using zero-side-effect native readout."""

    allowed_readouts: tuple[str, ...] = ("calibrated_native",)
    default_early_loop_idx: int = 1

    def resolve_hook_targets(self) -> tuple[str, ...]:
        return ("model.norm", "early_exit_gate")

    def readout_logits(
        self, model: Any, h_k: torch.Tensor, *, mode: str = "calibrated_native", **kwargs: Any
    ) -> torch.Tensor:
        _check_readout_mode(mode, self.allowed_readouts)
        head = getattr(model, "lm_head", model)
        return head(h_k)


class HuginnAdapter(LoopArchitectureAdapter):
    """`huginn-0125` (`Apache-2.0`) adapter skipping burn-in (`h_6`/`h_7` instead of `h_1`)."""

    allowed_readouts: tuple[str, ...] = ("readonly_output_head",)
    default_early_loop_idx: int = 6

    def resolve_hook_targets(self) -> tuple[str, ...]:
        return ("transformer.core_block[-1]",)

    def resolve_early_loop(self, requested: int | None = None) -> int:
        idx = self.default_early_loop_idx if requested is None else int(requested)
        if idx < 6:
            warnings.warn(f"Huginn burn-in: overriding early loop idx={idx} to 6.", UserWarning, stacklevel=2)
            return 6
        return idx

    def readout_logits(
        self, model: Any, h_k: torch.Tensor, *, mode: str = "readonly_output_head", **kwargs: Any
    ) -> torch.Tensor:
        _check_readout_mode(mode, self.allowed_readouts)
        fn = getattr(model, "predict_from_latents", model)
        return fn(h_k)


__all__ = [
    "Dory2Adapter", "HuginnAdapter", "LoopArchitectureAdapter", "OuroAdapter",
    "VALID_READOUT_MODES", "detect_hard_tokens", "extract_last_token_2d",
    "loopcd_apple_hidden", "loopcd_apple_logits", "loopcd_postech_logits",
]
