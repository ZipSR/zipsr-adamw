# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Dual-era `TorchTitan` adapter (`<= v0.2.2` TOML vs `>= v0.3.0 / v0.5.0` Configurable)."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from ..core.primitives import is_dtensor
from ..distributed.fsdp2_controller import (
    FSDP2StepInBackwardController,
    check_not_graph_capturing,
)
from ..runtime.memory_planner import MemoryPlan, plan_memory
from .auto_config import ACFallbackController


@dataclass(kw_only=True)
class ZipSRTorchTitanConfig:
    """Duck-typed optimizer configuration compatible with `TorchTitan >= v0.3.0 / v0.5.0`."""

    lr: float = 1e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    mode: str = "bf16_sr_noeco"
    emb_state_mode: str = "4bit"
    state_format: str = "subclass"
    early_step_in_backward: bool = False
    max_norm: float = 0.0
    grad_accum: int = 1
    expect_dtensor: bool = False
    capturable: bool = False
    use_triton: bool = True
    fsdp2: bool = False
    auto_ac_off: bool = False
    dp_world_size: int = 1
    vram_budget_gb: float | None = None
    vram_reserve_fraction: float = 0.12
    batch_size: int = 1
    seq_len: int = 512
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


def resolve_titan_ac_plan(
    model_parts: Sequence[nn.Module], cfg: ZipSRTorchTitanConfig
) -> MemoryPlan:
    """Solve fixed-intercept `Auto-AC-Off` plan for `TorchTitan` model parts."""
    target = model_parts[0]
    return plan_memory(
        target,
        optimizer="zipsr_adamw",
        mode=cfg.mode,
        emb_state_mode=cfg.emb_state_mode,
        vram_budget_gb=cfg.vram_budget_gb,
        vram_reserve_fraction=cfg.vram_reserve_fraction,
        batch_size=cfg.batch_size,
        seq_len=cfg.seq_len,
        dp_world_size=cfg.dp_world_size,
        auto_ac_off=cfg.auto_ac_off,
    )


def _validate_titan_guards(
    model_parts: Sequence[nn.Module],
    cfg: ZipSRTorchTitanConfig,
) -> None:
    if cfg.early_step_in_backward and (float(cfg.max_norm) > 0.0 or int(cfg.grad_accum) > 1):
        raise ValueError(
            "early_step_in_backward=True cannot be combined with max_norm > 0 or grad_accum > 1; "
            "use FSDP2StepInBackwardController instead of per-parameter OptimizersInBackwardContainer."
        )
    if not cfg.expect_dtensor:
        return
    for part in model_parts:
        for name, param in part.named_parameters():
            if param.requires_grad and param.ndim >= 2 and not is_dtensor(param):
                raise ValueError(
                    f"Parameter {name!r} is not a DTensor; call fully_shard(model) before constructing "
                    "ZipSRTorchTitanContainer when expect_dtensor=True."
                )


def guard_no_cpu_dtensor_from_local(tensor: torch.Tensor, target_mesh: Any | None = None) -> None:
    """Reject silent CPU-to-GPU-mesh `DTensor.from_local` transfers on offloaded optimizer states."""
    if tensor.device.type != "cpu" or target_mesh is None:
        return
    mesh_dev = str(getattr(target_mesh, "device_type", "") or "").lower()
    if mesh_dev in ("cuda", "rocm", "hip", "xpu"):
        raise ValueError(
            f"Refusing DTensor.from_local from CPU tensor onto {mesh_dev!r} device mesh; "
            "keep offloaded state on host or move explicitly."
        )


def _build_part_optimizer(part: nn.Module, cfg: ZipSRTorchTitanConfig) -> Any:
    from ..runtime.builder import build_zipsr_adamw

    bundle = build_zipsr_adamw(
        part,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=cfg.betas,
        eps=cfg.eps,
        mode=cfg.mode,
        emb_state_mode=cfg.emb_state_mode,
        state_format=cfg.state_format,
        capturable=cfg.capturable,
        use_triton=cfg.use_triton,
        create_step_controller=False,
        cast_2d_to_bf16=False,
        **cfg.extra_kwargs,
    )
    opt = bundle.optimizer
    for grp in opt.param_groups:
        grp.setdefault("param_names", [])
        grp["capturable"] = bool(cfg.capturable)
    return opt


def _init_single_optimizer(opt: Any, default_capturable: bool) -> None:
    init_fn = getattr(opt, "_get_or_init_state", None)
    if not callable(init_fn):
        return
    for grp in opt.param_groups:
        use_fp32 = bool(grp.get("fp32_state", False))
        capt = bool(grp.get("capturable", default_capturable))
        for param in grp["params"]:
            if param.requires_grad:
                init_fn(param, grp, use_fp32_state=use_fp32, capturable=capt)


def _unwrap_step_int(val: Any) -> int:
    if isinstance(val, torch.Tensor):
        return int(val.item())
    return int(val)


class ZipSRTorchTitanContainer:
    """Duck-compatible `OptimizersContainer` preserving `zipsr_meta` and zero-dummy `init_state()`."""

    def __init__(
        self,
        model_parts: Sequence[nn.Module],
        config: ZipSRTorchTitanConfig,
        *,
        optimizers: Sequence[Any] | None = None,
    ) -> None:
        if not model_parts:
            raise ValueError("ZipSRTorchTitanContainer requires at least one model part.")
        self.model_parts: list[nn.Module] = list(model_parts)
        self.config = config
        if config.fsdp2:
            check_not_graph_capturing()
        _validate_titan_guards(self.model_parts, config)
        self.memory_plan: MemoryPlan | None = (
            resolve_titan_ac_plan(self.model_parts, config) if config.auto_ac_off else None
        )
        init_pol = self.memory_plan.ac_policy if self.memory_plan is not None else "full_ac_off"
        self.ac_fallback = ACFallbackController(initial_policy=init_pol)
        self.fsdp2_controllers: list[FSDP2StepInBackwardController] = []
        self.optimizers: list[Any] = (
            list(optimizers)
            if optimizers is not None
            else [_build_part_optimizer(part, config) for part in self.model_parts]
        )
        self._step_pre_hooks: list[Callable[..., Any]] = []
        self._step_post_hooks: list[Callable[..., Any]] = []
        self._state_dict_post_hooks: list[Callable[..., Any]] = []
        self._cache_state_dict: dict[str, Any] = {}

    def __iter__(self) -> Iterator[Any]:
        return iter(self.optimizers)

    def __len__(self) -> int:
        return len(self.optimizers)

    def register_step_pre_hook(self, hook: Callable[..., Any]) -> int:
        self._step_pre_hooks.append(hook)
        return len(self._step_pre_hooks) - 1

    def register_step_post_hook(self, hook: Callable[..., Any]) -> int:
        self._step_post_hooks.append(hook)
        return len(self._step_post_hooks) - 1

    def register_state_dict_post_hook(self, hook: Callable[..., Any]) -> int:
        self._state_dict_post_hooks.append(hook)
        return len(self._state_dict_post_hooks) - 1

    def init_state(self) -> None:
        """Materialize lazy ZipSR state directly at `step == 0` (no `lr=0.0` dummy step)."""
        for opt in self.optimizers:
            _init_single_optimizer(opt, self.config.capturable)

    def init_cache_state_dict(self) -> dict[str, Any]:
        """Cache a snapshot of current optimizer state dicts for async DCP handoff."""
        self._cache_state_dict = self.state_dict()
        return self._cache_state_dict

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        result: Any = None
        for hook in self._step_pre_hooks:
            hook(self, (), {})
        for idx, opt in enumerate(self.optimizers):
            result = opt.step(closure) if (closure is not None and idx == 0) else opt.step()
        for hook in self._step_post_hooks:
            hook(self, (), {})
        return result

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        """Collect per-part state dicts with `state_format='subclass'` and explicit `zipsr_meta`."""
        parts: dict[str, Any] = {}
        meta_list: list[dict[str, Any]] = []
        for idx, opt in enumerate(self.optimizers):
            sd = opt.state_dict()
            meta = dict(sd.get("zipsr_meta") or {})
            meta.setdefault("state_format", self.config.state_format)
            sd["zipsr_meta"] = meta
            meta_list.append(meta)
            parts[f"opt_{idx}"] = sd
        out: dict[str, Any] = {
            "state_format": self.config.state_format,
            "zipsr_meta": meta_list,
            "optimizers": parts,
        }
        for hook in self._state_dict_post_hooks:
            hook(self, out)
        return out

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore per-part optimizer state dicts while preserving `zipsr_meta` integrity."""
        parts = state_dict.get("optimizers")
        if not isinstance(parts, dict):
            raise ValueError("Missing 'optimizers' mapping in ZipSRTorchTitanContainer state_dict.")
        meta_list = state_dict.get("zipsr_meta", [])
        for idx, opt in enumerate(self.optimizers):
            key = f"opt_{idx}"
            if key not in parts:
                raise KeyError(f"Missing optimizer shard {key!r} in state_dict.")
            sd = dict(parts[key])
            if "zipsr_meta" not in sd and isinstance(meta_list, list) and idx < len(meta_list):
                sd["zipsr_meta"] = dict(meta_list[idx])
            opt.load_state_dict(sd)

    def max_recorded_step(self) -> int:
        top = 0
        for opt in self.optimizers:
            for st in opt.state.values():
                if "step" in st:
                    top = max(top, _unwrap_step_int(st["step"]))
        return top

    def attach_fsdp2_controllers(self, **ctrl_kwargs: Any) -> list[FSDP2StepInBackwardController]:
        """Attach `FSDP2StepInBackwardController` to each sharded model part."""
        check_not_graph_capturing()
        ctrls: list[FSDP2StepInBackwardController] = []
        for part, opt in zip(self.model_parts, self.optimizers, strict=True):
            ctrls.append(FSDP2StepInBackwardController(part, opt, **ctrl_kwargs))
        self.fsdp2_controllers = ctrls
        return ctrls

    def run_step_with_oom_fallback(
        self,
        step_fn: Callable[[str], Any],
        *,
        on_policy_change: Callable[[str], None] | None = None,
    ) -> Any:
        """Run one step with deterministic OOM AC-policy ladder downgrade without breaking step counts."""
        def _clear_and_run(policy: str) -> Any:
            return step_fn(policy)

        while True:
            try:
                return _clear_and_run(self.ac_fallback.current_policy)
            except torch.OutOfMemoryError:
                self.ac_fallback.oom_events += 1
                for part in self.model_parts:
                    self.ac_fallback.clear_pending_state(model=part)
                for opt in self.optimizers:
                    self.ac_fallback.clear_pending_state(optimizer=opt)
                for ctrl in self.fsdp2_controllers:
                    self.ac_fallback.clear_pending_state(controller=ctrl)
                nxt = self.ac_fallback.next_policy()
                if nxt is None:
                    raise
                self.ac_fallback.current_policy = nxt
                self.ac_fallback.fallback_history.append(nxt)
                if callable(on_policy_change):
                    on_policy_change(nxt)


def build_zipsr_torchtitan_optimizers(
    model_parts: Sequence[nn.Module],
    optimizer_config: Any,
    **overrides: Any,
) -> ZipSRTorchTitanContainer:
    """Era-A (`TorchTitan <= v0.2.2`) factory for `TrainSpec.build_optimizers_fn`."""
    cfg = ZipSRTorchTitanConfig(
        lr=float(overrides.pop("lr", getattr(optimizer_config, "lr", 1e-4))),
        weight_decay=float(overrides.pop("weight_decay", getattr(optimizer_config, "weight_decay", 0.01))),
        eps=float(overrides.pop("eps", getattr(optimizer_config, "eps", 1e-8))),
        early_step_in_backward=bool(
            overrides.pop(
                "early_step_in_backward",
                getattr(optimizer_config, "early_step_in_backward", False),
            )
        ),
        max_norm=float(overrides.pop("max_norm", getattr(optimizer_config, "max_norm", 0.0))),
        grad_accum=int(overrides.pop("grad_accum", getattr(optimizer_config, "grad_accum", 1))),
        mode=str(overrides.pop("mode", "bf16_sr_noeco")),
        emb_state_mode=str(overrides.pop("emb_state_mode", "4bit")),
        state_format=str(overrides.pop("state_format", "subclass")),
        expect_dtensor=bool(overrides.pop("expect_dtensor", False)),
        capturable=bool(overrides.pop("capturable", False)),
        use_triton=bool(overrides.pop("use_triton", True)),
        fsdp2=bool(overrides.pop("fsdp2", False)),
        auto_ac_off=bool(overrides.pop("auto_ac_off", False)),
        dp_world_size=int(overrides.pop("dp_world_size", 1)),
        vram_budget_gb=overrides.pop("vram_budget_gb", None),
        vram_reserve_fraction=float(overrides.pop("vram_reserve_fraction", 0.12)),
        batch_size=int(overrides.pop("batch_size", 1)),
        seq_len=int(overrides.pop("seq_len", 512)),
        extra_kwargs=dict(overrides),
    )
    return ZipSRTorchTitanContainer(model_parts, cfg)


__all__ = [
    "ZipSRTorchTitanConfig",
    "ZipSRTorchTitanContainer",
    "build_zipsr_torchtitan_optimizers",
    "guard_no_cpu_dtensor_from_local",
    "resolve_titan_ac_plan",
]
