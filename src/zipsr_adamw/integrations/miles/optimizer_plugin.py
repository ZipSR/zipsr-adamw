# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Miles optimizer plugin wiring Megatron, FSDP2, and TorchTitan with zero core edits."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from ...core.step_cpu import step_quant_cpu_or_eager
from ...kernels.epilogue_delta_ema import (
    DELTA_MODE_OVERWRITE_U16,
    DeltaBuffers,
    allocate_delta_buffers,
    launch_zipsr_delta_epilogue_step,
)
from ...quant import ADAMW4BIT_BLOCK_SIZE, WEIGHT_MODE_BF16_SR_NOECO
from ..auto_config import auto_zipsr
from ..megatron_bridge import ZipSRMegatronDistributedOptimizer
from ..torchtitan_adapter import ZipSRTorchTitanConfig, ZipSRTorchTitanContainer
from .config_and_guards import MilesZipSRConfig, assert_colocate_state_device_homogeneous

_R3_ROUTER_TOKENS = (".gate.weight", "gate.weight", "router")


def is_r3_router_param(name: str) -> bool:
    """Return True for MoE router weights protected as FP32 islands (`R3` routing safety)."""
    low = str(name).strip().lower()
    return any(tok in low for tok in _R3_ROUTER_TOKENS)


def _alloc_packed_4bit_state(p: torch.Tensor) -> dict[str, Any]:
    n_el = int(p.numel())
    dev = p.device
    return {
        "step": 0,
        "kahan_i8": None,
        "m_q": torch.zeros((n_el // 2,), dtype=torch.uint8, device=dev),
        "m_scale": torch.zeros((n_el // ADAMW4BIT_BLOCK_SIZE,), dtype=torch.float32, device=dev),
        "v_q": torch.zeros((n_el // 2,), dtype=torch.uint8, device=dev),
        "v_scale": torch.zeros((n_el // ADAMW4BIT_BLOCK_SIZE,), dtype=torch.float32, device=dev),
    }


def _alloc_fp32_island_state(p: torch.Tensor) -> dict[str, Any]:
    return {
        "step": 0,
        "fp32_state": True,
        "cautious_exempt": True,
        "exp_avg": torch.zeros_like(p, dtype=torch.float32),
        "exp_avg_sq": torch.zeros_like(p, dtype=torch.float32),
    }


def _step_fp32_island(p: torch.Tensor, g: torch.Tensor, st: dict[str, Any], cfg: MilesZipSRConfig) -> None:
    step_n = int(st["step"]) + 1
    st["step"] = step_n
    g32 = g.detach().to(dtype=torch.float32)
    m, v = st["exp_avg"], st["exp_avg_sq"]
    m.mul_(0.9).add_(g32, alpha=0.1)
    v.mul_(0.999).addcmul_(g32, g32, value=0.001)
    denom = v.div(1.0 - (0.999 ** step_n)).sqrt_().add_(1e-8)
    upd = m.div(1.0 - (0.9 ** step_n)).div_(denom)
    if cfg.weight_decay != 0.0:
        p.data.mul_(1.0 - cfg.lr * cfg.weight_decay)
    p.data.add_(upd.to(dtype=p.dtype), alpha=-cfg.lr)


def _init_megatron_param_maps(
    pairs: list[tuple[str, torch.Tensor]],
    cfg: MilesZipSRConfig,
    delta_mode: int,
    max_delta_entries_factor: int,
) -> tuple[dict[int, str], dict[torch.Tensor, dict[str, Any]], dict[str, DeltaBuffers], tuple[str, ...]]:
    state_map: dict[torch.Tensor, dict[str, Any]] = {}
    delta_bufs: dict[str, DeltaBuffers] = {}
    protected: list[str] = []
    for nm, p in pairs:
        if is_r3_router_param(nm):
            protected.append(nm)
            state_map[p] = _alloc_fp32_island_state(p)
            continue
        state_map[p] = _alloc_packed_4bit_state(p)
        if cfg.enable_delta_epilogue and p.dtype == torch.bfloat16:
            cap = max(1, int(p.numel()) * max(1, int(max_delta_entries_factor)))
            delta_bufs[nm] = allocate_delta_buffers(cap, p.device, delta_mode=delta_mode)
    return {id(p): nm for nm, p in pairs}, state_map, delta_bufs, tuple(protected)


class MilesZipSRPlugin:
    """Unified Miles plugin binding real ZipSR 4-bit / `EPILOGUE=4` state updates."""

    def __init__(self, config: MilesZipSRConfig | None = None) -> None:
        self.config = config or MilesZipSRConfig()
        self.manages_bf16_stochastic_rounding: bool = True

    def build_optimizer(
        self,
        backend: str,
        model_or_parts: nn.Module | Sequence[nn.Module],
        cfg: MilesZipSRConfig | None = None,
        *,
        named_params: Sequence[tuple[str, torch.Tensor]] | None = None,
        delta_mode: int = DELTA_MODE_OVERWRITE_U16,
        max_delta_entries_factor: int = 1,
        wrap_fsdp2_controller: bool = False,
        **kwargs: Any,
    ) -> Any:
        eff = cfg or self.config
        if backend == "megatron":
            return self._build_megatron(model_or_parts, eff, named_params, delta_mode, max_delta_entries_factor)
        if backend == "fsdp2":
            return self._build_fsdp2(model_or_parts, eff, wrap_fsdp2_controller, **kwargs)
        if backend == "torchtitan":
            return self._build_torchtitan(model_or_parts, eff)
        raise ValueError(f"Unsupported Miles backend={backend!r}; expected megatron/fsdp2/torchtitan.")

    def _build_megatron(
        self,
        model_or_parts: nn.Module | Sequence[nn.Module],
        cfg: MilesZipSRConfig,
        named_params: Sequence[tuple[str, torch.Tensor]] | None,
        delta_mode: int,
        max_delta_entries_factor: int,
    ) -> ZipSRMegatronDistributedOptimizer:
        if named_params is None and not isinstance(model_or_parts, nn.Module):
            raise ValueError("megatron backend expects an nn.Module or explicit named_params.")
        pairs = list(named_params) if named_params is not None else list(model_or_parts.named_parameters())  # type: ignore[union-attr]
        name_by_id, state_map, delta_bufs, protected = _init_megatron_param_maps(
            pairs, cfg, delta_mode, max_delta_entries_factor
        )

        def _step_one(p: torch.Tensor, mg: torch.Tensor) -> None:
            nm, st = name_by_id[id(p)], state_map[p]
            if st.get("fp32_state", False):
                _step_fp32_island(p, mg, st, cfg)
                return
            if nm in delta_bufs:
                launch_zipsr_delta_epilogue_step(
                    p, mg, st, delta_bufs[nm], lr=cfg.lr, weight_decay=cfg.weight_decay,
                    weight_mode=WEIGHT_MODE_BF16_SR_NOECO, delta_mode=delta_mode,
                    use_triton=cfg.use_triton, use_cautious=False, base_seed=7,
                )
                return
            step_quant_cpu_or_eager(
                p, mg, st, lr=cfg.lr, b1=0.9, b2=0.999, eps=1e-8, wd=cfg.weight_decay,
                base_seed=7, capturable=False, use_cautious=False,
                eff_mode=WEIGHT_MODE_BF16_SR_NOECO, state_format="packed",
                block_size=ADAMW4BIT_BLOCK_SIZE, philox_rounds=7, m_nf4_sr=False,
                eco_ef_gain=0.0, eco_ef_cap=0.0,
            )

        pgroups = [{"params": [p for _, p in pairs], "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
        opt = ZipSRMegatronDistributedOptimizer(
            pgroups, step_single_param_fn=_step_one, reuse_grad_buf_for_mxfp8_param_ag=False
        )
        opt.state = state_map  # type: ignore[attr-defined]
        opt.delta_buffers = delta_bufs  # type: ignore[attr-defined]
        opt.r3_protected_params = protected  # type: ignore[attr-defined]
        opt.manages_bf16_stochastic_rounding = True  # type: ignore[attr-defined]
        assert_colocate_state_device_homogeneous(opt)
        return opt

    def _build_fsdp2(
        self,
        model_or_parts: nn.Module | Sequence[nn.Module],
        cfg: MilesZipSRConfig,
        wrap_controller: bool,
        **kwargs: Any,
    ) -> Any:
        if not isinstance(model_or_parts, nn.Module):
            raise ValueError("fsdp2 backend expects an nn.Module.")
        opt = auto_zipsr(
            model_or_parts,
            exclude_modules=cfg.exclude_modules,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            use_triton=cfg.use_triton,
            **kwargs,
        )
        assert_colocate_state_device_homogeneous(opt)
        if not wrap_controller:
            return opt
        from ...distributed.fsdp2_controller import FSDP2StepInBackwardController

        return FSDP2StepInBackwardController(model_or_parts, opt)

    def _build_torchtitan(
        self,
        model_or_parts: nn.Module | Sequence[nn.Module],
        cfg: MilesZipSRConfig,
    ) -> ZipSRTorchTitanContainer:
        parts = [model_or_parts] if isinstance(model_or_parts, nn.Module) else list(model_or_parts)
        t_cfg = ZipSRTorchTitanConfig(lr=cfg.lr, weight_decay=cfg.weight_decay, use_triton=cfg.use_triton)
        container = ZipSRTorchTitanContainer(parts, t_cfg)
        for opt in container:
            assert_colocate_state_device_homogeneous(opt)
        return container
