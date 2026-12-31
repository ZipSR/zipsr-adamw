# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-fork `ZipSRDeepSpeedOptimizer(torch.optim.Optimizer)` wrapper and 5-trainer factories."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

import torch

from ...core.primitives import is_xpu_available
from ...kernels.triton_v3 import TRITON_ZIPSR_AVAILABLE
from .mt_bucket import check_allow_bf16_bool
from .partition_bridge import ZipSRDeepSpeedZero3Bridge, step_zero3_partition
from .version_guards import validate_zero3_ds_config

_UNSET: Any = object()


def _resolve_use_triton(use_triton: bool | Literal["auto"] | None) -> bool:
    if use_triton is None or (isinstance(use_triton, str) and use_triton.strip().lower() == "auto"):
        return bool((torch.cuda.is_available() or is_xpu_available()) and TRITON_ZIPSR_AVAILABLE)
    if isinstance(use_triton, bool):
        return use_triton
    raise ValueError(f"Unsupported use_triton={use_triton!r}; expected bool, None, or 'auto'.")


def build_zipsr_ds_config(
    *,
    stage: int = 3,
    grad_accum_dtype: str = "fp32",
    zero_allow_untested_optimizer: bool = True,
    train_micro_batch_size_per_gpu: int = 1,
    gradient_accumulation_steps: int = 1,
    communication_data_type: str | None = None,
    allow_bf16_grads: bool = False,
    ack_bf16_grad_swamping: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build zero-fork DeepSpeed ZeRO-3 config omitting `'optimizer'` for zero-copy aliasing."""
    ga_steps = int(gradient_accumulation_steps)
    ga_dt = str(grad_accum_dtype)
    cfg: dict[str, Any] = {
        "train_micro_batch_size_per_gpu": int(train_micro_batch_size_per_gpu),
        "gradient_accumulation_steps": ga_steps,
        "zero_allow_untested_optimizer": bool(zero_allow_untested_optimizer),
        "bf16": {
            "enabled": True,
            "bf16_master_weights_and_grads": True,
            "bf16_optimizer_states": True,
        },
        "data_types": {"grad_accum_dtype": ga_dt},
        "zero_optimization": {
            "stage": int(stage),
            "offload_optimizer": {"device": "none"},
            "offload_param": {"device": "none"},
            "zero_quantized_weights": False,
            "zero_quantized_nontrainable_weights": False,
            "zero_hpz_partition_size": 1,
        },
    }
    if communication_data_type is not None:
        cfg["communication_data_type"] = str(communication_data_type)
    elif ga_steps >= 16 or ga_dt.strip().lower() == "fp32":
        cfg["communication_data_type"] = "fp32"
    if extra:
        cfg.update(dict(extra))
    validate_zero3_ds_config(
        cfg,
        allow_bf16_grads=bool(allow_bf16_grads),
        ack_bf16_grad_swamping=bool(ack_bf16_grad_swamping),
    )
    return cfg


def _normalize_opt_groups(params: Any) -> list[dict[str, Any]]:
    if params is None:
        return [{"params": []}]
    items = list(params)
    if not items:
        return [{"params": []}]
    if isinstance(items[0], Mapping):
        return [dict(g) for g in items]
    return [{"params": items}]


class ZipSRDeepSpeedOptimizer(torch.optim.Optimizer):
    """`torch.optim.Optimizer` subclass driving `ZipSRDeepSpeedZero3Bridge` (`P0-Z3-LIVE-01`)."""

    preserve_grad_accum_dtype: bool = True

    def __init__(
        self, params: Any = None, *, bridge: ZipSRDeepSpeedZero3Bridge | None = None,
        lr: float = 1e-4, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
        weight_decay: float = 0.0, global_seed: int = 0, use_cautious: bool = False,
        use_triton: bool | Literal["auto"] | None = "auto", allow_bf16_grads: bool = _UNSET,
        gradient_accumulation_steps: int = 1, ack_bf16_grad_swamping: bool = False,
    ) -> None:
        if isinstance(params, ZipSRDeepSpeedZero3Bridge):
            bridge, params = params, None
        if allow_bf16_grads is _UNSET:
            eff_bf16 = bridge.allow_bf16_grads if bridge is not None else False
        else:
            eff_bf16 = check_allow_bf16_bool(allow_bf16_grads, ctx="ZipSRDeepSpeedOptimizer")
            if bridge is not None and bridge.allow_bf16_grads != eff_bf16:
                raise ValueError(f"allow_bf16_grads mismatch: bridge={bridge.allow_bf16_grads} vs optimizer={eff_bf16}.")
        defaults = {
            "lr": float(lr), "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps), "weight_decay": float(weight_decay),
        }
        super().__init__(_normalize_opt_groups(params), defaults)
        if bridge is None:
            self.bridge = ZipSRDeepSpeedZero3Bridge(
                global_seed=global_seed,
                allow_bf16_grads=eff_bf16,
                gradient_accumulation_steps=int(gradient_accumulation_steps),
                ack_bf16_grad_swamping=bool(ack_bf16_grad_swamping),
            )
        else:
            self.bridge = bridge
            if int(gradient_accumulation_steps) > 1:
                self.bridge.gradient_accumulation_steps = max(
                    self.bridge.gradient_accumulation_steps, int(gradient_accumulation_steps)
                )
            if ack_bf16_grad_swamping:
                self.bridge.ack_bf16_grad_swamping = True
        self.allow_bf16_grads: bool = eff_bf16
        self.lr = float(lr)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.use_cautious = bool(use_cautious)
        self.use_triton = _resolve_use_triton(use_triton)
        self.step_num: int = 0
        self._smx_registry: Any = None
        self._smx_reclaim: Any = None
        self._smx_update_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None
        self._smx_steps_routed: int = 0
        self._param_to_group_idx: dict[int, int] = {}
        self._rebuild_param_group_map()

    def _rebuild_param_group_map(self) -> None:
        mapping: dict[int, int] = {}
        for idx, group in enumerate(self.param_groups):
            for p in group["params"]:
                mapping[id(p)] = idx
                ds_t = getattr(p, "ds_tensor", None)
                if isinstance(ds_t, torch.Tensor):
                    mapping[id(ds_t)] = idx
        self._param_to_group_idx = mapping

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        self._rebuild_param_group_map()

    @staticmethod
    def _group_hparams(group: Mapping[str, Any]) -> tuple[float, tuple[float, float], float, float]:
        betas = group["betas"]
        return (float(group["lr"]), (float(betas[0]), float(betas[1])), float(group["eps"]), float(group["weight_decay"]))

    def _unique_all_group_hparams(self) -> tuple[float, tuple[float, float], float, float]:
        unique = {self._group_hparams(g) for g in self.param_groups}
        if len(unique) == 1:
            return next(iter(unique))
        raise ValueError("Heterogeneous param_groups require explicit parameter-to-group mapping for ZeRO-3 step.")

    def _lookup_param_group_idx(self, p: Any) -> int | None:
        g_idx = self._param_to_group_idx.get(id(p))
        if g_idx is not None:
            return g_idx
        ds_t = getattr(p, "ds_tensor", None)
        return self._param_to_group_idx.get(id(ds_t)) if isinstance(ds_t, torch.Tensor) else None

    def _resolve_subgroup_hparams(self, active_sg: int | None) -> tuple[float, tuple[float, float], float, float]:
        z3_opt = getattr(self.bridge, "_z3_optimizer", None)
        fp16_groups = getattr(z3_opt, "fp16_groups", None)
        if active_sg is not None and isinstance(fp16_groups, list) and 0 <= int(active_sg) < len(fp16_groups):
            matched = {
                self._group_hparams(self.param_groups[g_idx])
                for p in fp16_groups[int(active_sg)]
                if (g_idx := self._lookup_param_group_idx(p)) is not None
            }
            if len(matched) > 1:
                raise ValueError(f"Heterogeneous param_groups inside ZeRO-3 subgroup {active_sg}; split groups before step.")
            if matched:
                return next(iter(matched))
        if active_sg is not None and 0 <= int(active_sg) < len(self.param_groups):
            return self._group_hparams(self.param_groups[int(active_sg)])
        return self._unique_all_group_hparams()

    def _resolve_param_hparams(self, p_ds: torch.Tensor) -> tuple[float, tuple[float, float], float, float]:
        g_idx = self._param_to_group_idx.get(id(p_ds))
        if g_idx is not None:
            return self._group_hparams(self.param_groups[g_idx])
        return self._unique_all_group_hparams()

    def attach_split_mxfp8_reclaim(
        self,
        registry: Any,
        reclaim: Any,
        *,
        update_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Bind Phase-B reclaimed `smx_2d` subgroup routing (`NOTE-MODA-WAVE2-01`)."""
        self._smx_registry = registry
        self._smx_reclaim = reclaim
        self._smx_update_fn = update_fn

    def _resolve_smx_update_fn(
        self,
        *,
        lr: float | None = None,
        weight_decay: float | None = None,
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        if self._smx_update_fn is not None:
            return self._smx_update_fn
        if lr is None or weight_decay is None:
            g_lr, _betas, _eps, g_wd = self._resolve_subgroup_hparams(getattr(self.bridge, "_active_sg", None))
            eff_lr = g_lr if lr is None else float(lr)
            eff_wd = g_wd if weight_decay is None else float(weight_decay)
        else:
            eff_lr, eff_wd = float(lr), float(weight_decay)
        if eff_lr == 0.0:
            return lambda w, _g: w
        return lambda w, g: w * (1.0 - eff_lr * eff_wd) - eff_lr * g

    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        """Execute active ZeRO-3 subgroup step; fail closed if `bridge.attach()` was not called."""
        if not self.bridge.attached:
            raise RuntimeError(
                "ZipSRDeepSpeedOptimizer.step() called before bridge.attach(engine.optimizer, ...); "
                "refusing silent flat 1D fallback."
            )
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        active_sg = self.bridge._active_sg
        lr, betas, eps, wd = self._resolve_subgroup_hparams(active_sg)
        if active_sg is not None and self._smx_reclaim is not None and self._smx_registry is not None and active_sg in self._smx_reclaim.smx_subgroups:
            sg_id = int(active_sg)
            if lr == 0.0 and self._smx_update_fn is None:
                self._smx_reclaim.captured_grads.pop(sg_id, None)
                return loss
            n_upd = self._smx_reclaim.step_reclaimed_subgroup(
                sg_id,
                self._smx_registry,
                update_fn=self._resolve_smx_update_fn(lr=lr, weight_decay=wd),
                base_seed=self.bridge.global_seed,
            )
            self._smx_steps_routed += int(n_upd)
            self.step_num = max(self.step_num, max(self._smx_reclaim._step_counts.values(), default=0))
            return loss
        if lr == 0.0:
            if active_sg is not None:
                for attr in ("_captured_param_grads", "captured_fp32_grads"):
                    buf = getattr(self.bridge, attr, None)
                    if isinstance(buf, dict):
                        buf.pop(int(active_sg), None)
            return loss
        self.step_num = max(
            self.step_num,
            self.bridge.step_active_subgroup(
                lr=lr, b1=betas[0], b2=betas[1], eps=eps,
                wd=wd, use_cautious=self.use_cautious, use_triton=self.use_triton,
            ),
        )
        return loss

    @torch.no_grad()
    def step_shard(
        self,
        p_ds: torch.Tensor,
        g_fp32: torch.Tensor,
        *,
        param_name: str,
        rank: int,
        partition_numel: int,
        valid_numel: int,
        process_group: Any = None,
    ) -> int:
        lr, betas, eps, wd = self._resolve_param_hparams(p_ds)
        if lr == 0.0:
            return int(rank) * int(partition_numel)
        st = self.bridge.get_or_init_4bit_state(param_name, valid_numel, p_ds)
        next_step = int(st["step"]) + 1
        g_off, _active = step_zero3_partition(
            p_ds, g_fp32, st, param_name=param_name, rank=rank,
            partition_numel=partition_numel, valid_numel=valid_numel,
            global_seed=self.bridge.global_seed, step_int=next_step,
            lr=lr, b1=betas[0], b2=betas[1], eps=eps,
            wd=wd, use_cautious=self.use_cautious,
            use_triton=self.use_triton, process_group=process_group,
        )
        self.step_num = max(self.step_num, next_step)
        return g_off

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.bridge.captured_fp32_grads.clear()
        self.bridge._captured_param_grads.clear()

    def state_dict(self) -> dict[str, Any]:
        return {
            "zipsr_meta": {
                "schema": "zipsr_zero3_v1",
                "global_seed": self.bridge.global_seed,
                "step_num": self.step_num,
            },
            "states": dict(self.bridge.states),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        meta = state_dict.get("zipsr_meta")
        if not isinstance(meta, Mapping) or meta.get("schema") != "zipsr_zero3_v1":
            raise ValueError("Missing or invalid zipsr_meta in ZipSRDeepSpeedOptimizer state_dict.")
        self.bridge.global_seed = int(meta["global_seed"])
        self.step_num = int(meta["step_num"])
        self.bridge.states = dict(state_dict.get("states", {}))


def make_zipsr_ds_optimizer(
    model: Any,
    training_args: Any = None,
    *,
    lr: float | None = None,
    weight_decay: float | None = None,
    global_seed: int = 0,
    use_triton: bool | Literal["auto"] | None = "auto",
    allow_bf16_grads: bool = False,
) -> ZipSRDeepSpeedOptimizer:
    """HF Trainer + Accelerate factory (omits `'optimizer'` in `ds_config.json`)."""
    eff_bf16 = check_allow_bf16_bool(allow_bf16_grads, ctx="make_zipsr_ds_optimizer")
    eff_lr = float(lr if lr is not None else getattr(training_args, "learning_rate", 1e-4))
    eff_wd = float(weight_decay if weight_decay is not None else getattr(training_args, "weight_decay", 0.0))
    params = model.parameters() if hasattr(model, "parameters") else None
    return ZipSRDeepSpeedOptimizer(params, lr=eff_lr, weight_decay=eff_wd, global_seed=global_seed, use_triton=use_triton, allow_bf16_grads=eff_bf16)


def route_llamafactory_zipsr_ds(
    ds_config: Mapping[str, Any],
    *,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
) -> tuple[dict[str, Any], ZipSRDeepSpeedOptimizer]:
    """LLaMA-Factory route stripping `'optimizer'` and returning `ZipSRDeepSpeedOptimizer`."""
    cleaned = {k: v for k, v in ds_config.items() if k != "optimizer"}
    cleaned["zero_allow_untested_optimizer"] = True
    validate_zero3_ds_config(cleaned)
    return cleaned, ZipSRDeepSpeedOptimizer(lr=lr, weight_decay=weight_decay)


def route_axolotl_zipsr_ds(
    ds_config: Mapping[str, Any],
    *,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
) -> tuple[dict[str, Any], ZipSRDeepSpeedOptimizer]:
    """Axolotl plugin route enforcing zero-fork ZeRO-3 config."""
    return route_llamafactory_zipsr_ds(ds_config, lr=lr, weight_decay=weight_decay)


def apply_openrlhf_zipsr_ds_policy(
    ds_config: Mapping[str, Any],
    *,
    lr: float = 1e-5,
    weight_decay: float = 0.0,
) -> tuple[dict[str, Any], ZipSRDeepSpeedOptimizer]:
    """OpenRLHF Actor 3-line policy: strip `'optimizer'`, allow untested, return ZeRO-3 opt."""
    return route_llamafactory_zipsr_ds(ds_config, lr=lr, weight_decay=weight_decay)


__all__ = [
    "ZipSRDeepSpeedOptimizer",
    "apply_openrlhf_zipsr_ds_policy",
    "build_zipsr_ds_config",
    "make_zipsr_ds_optimizer",
    "route_axolotl_zipsr_ds",
    "route_llamafactory_zipsr_ds",
]
