# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Clean-room ZipSR-AdamW optimizer (`Schema v2`, `capturable`, HSDP SR seeds, Triton v3)."""
from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

from .core.config import (
    KernelConfig,
    MoEConfig,
    PrecisionConfig,
    emit_startup_summary,
    resolve_optimizer_configs,
    warn_mps_fallback_once,
)
from .core.grad_source import (
    clear_main_grads,
    validate_main_grad_controller_compat,
    validate_use_main_grad,
)
from .core.grouping_policy import resolve_preset
from .core.moe_lazy_decay import (
    LazyDecaySchedule,
    LazySlotTracker,
    flush_lazy_slot_table,
    step_sparse_slot_table_adamw,
    validate_adamw_lazy_policy,
)
from .core.primitives import (
    compute_ddp_sr_step_seed,
    derive_hsdp_sr_seed,
    extract_dtensor_shard_coord,
    has_non_dim0_shard,
)
from .core.primitives import is_dtensor as _is_dtensor
from .core.primitives import unwrap_local as _unwrap_local
from .core.runtime_hooks import (
    StepControllerProtocol,
    ZipSRPlugin,
    begin_opt_monitor,
    get_param_name,
)
from .core.schema import (
    MODE_TO_INT as _MODE_TO_INT,
)
from .core.schema import (
    REQUIRED_META_KEYS as _REQUIRED_META_KEYS,
)
from .core.schema import (
    STATE_KEY_EXPECTED_DTYPES as _STATE_KEY_EXPECTED_DTYPES,
)
from .core.schema import (
    SUPPORTED_MODES,
    ZIPSR_STATE_SCHEMA_VERSION,
    build_state_meta,
    compute_state_probe_stats,
    deserialize_load_state_dict,
    migrate_v1_state_dict,
    run_load_state_dict_with_hooks,
    serialize_state_dict,
    validate_state_meta,
    validate_state_tensor_dtypes,
)
from .core.schema import (
    validate_group_hparams as _validate_group_hparams,
)
from .core.schema_meta import warn_weight_mode_risks as _warn_weight_mode_risks
from .core.step_cpu import (
    apply_cautious_block128 as _apply_cautious_block128,
)
from .core.step_cpu import (
    flush_fp32_foreach_bucket,
    flush_lazy_expert_decay_state,
    step_fp32_state_param,
    step_quant_cpu_or_eager,
    validate_cold_wd_policy,
    writeback_bf16_policy,
)
from .core.step_cpu import (
    is_zero_lr as _is_zero_lr,
)
from .kernels.backend import validate_m_codebook
from .kernels.dispatch import (
    _is_cuda_capturing,
    build_or_get_mt_bucket,
    check_dtensor_block_aligned,
    init_kernel_backend_state,
    init_param_state,
    record_odd_dim_fp32_fallback,
    resolve_init_param_groups,
    should_use_emb_rowv,
    validate_add_param_group_dtensor,
)
from .kernels.plugin_api import ZipSRKernelBackend
from .kernels.triton_v3 import (
    WEIGHT_MODE_FP32_MASTER,
)

__all__ = [
    "SUPPORTED_MODES", "ZIPSRSynthAdamW", "ZIPSR_STATE_SCHEMA_VERSION", "ZipSRAdamW",
    "_MODE_TO_INT", "_REQUIRED_META_KEYS", "_STATE_KEY_EXPECTED_DTYPES",
    "_apply_cautious_block128", "_is_zero_lr", "_unwrap_local", "_validate_group_hparams",
    "migrate_v1_state_dict",
]  # fmt: skip
_UNSET: Any = object()
class ZipSRAdamW(Optimizer):
    """Masterless BF16 + 4-bit stochastic-rounded AdamW optimizer (`Schema v2`)."""
    def __init__(
        self,
        params: nn.Module | Iterable[torch.Tensor] | Iterable[tuple[str, torch.Tensor]] | Iterable[dict[str, Any]],
        lr: float | torch.Tensor = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = _UNSET,
        *,
        profile: str | None = None,
        precision: PrecisionConfig | None = None,
        kernel: KernelConfig | None = None,
        moe: MoEConfig | None = None,
        quiet_startup_summary: bool = False,
        mode: str | None = None,
        block_size: int = _UNSET,
        min_numel: int = _UNSET,
        use_cautious: bool | None = None,
        cautious_2d_only: bool = _UNSET,
        exempt_cautious_param_ids: set[int] | None = None,
        m_nf4_sr: bool = _UNSET,
        m_codebook: str = _UNSET,
        emb_state_fp32: bool = False,
        emb_state_mode: str | None = None,
        preset: str | None = None,
        eco_ef_gain: float | None = None,
        eco_ef_cap: float = _UNSET,
        philox_rounds: int = _UNSET,
        use_triton: bool = _UNSET,
        use_l1_lut: bool = _UNSET,
        triton_kernel_version: str = "v3",
        triton_num_warps: int | None = None,
        triton_num_stages: int | None = None,
        triton_maxnreg: int | None = None,
        triton_waves_per_eu: int | None = None,
        blocks_per_program: int | None = None,
        mt_max_numel: int | None = None,
        mt_cache_max_entries: int = _UNSET,
        use_hw_bf16_sr: str | bool = _UNSET,
        capturable: bool = _UNSET,
        global_seed: int = 0,
        sharded_optimizer: bool = False,
        rank: int = 0,
        state_format: str = "packed",
        step_controller: StepControllerProtocol | None = None,
        monitor: Any | None = None,
        warn_untagged_params: bool = True,
        warn_non_multiple: str = "summary",
        expert_chunked_3d: bool = _UNSET,
        lazy_expert_step: bool = _UNSET,
        cold_wd_policy: str = _UNSET,
        kernel_backend: str | ZipSRKernelBackend | None = None,
        cautious_max_scale: float | None = _UNSET,
        fp32_island_cautious: bool | None = _UNSET,
        use_main_grad: bool = False,
    ) -> None:  # fmt: skip
        if warn_non_multiple not in ("summary", "once", "per_param", "silent"):
            raise ValueError(f"Invalid warn_non_multiple={warn_non_multiple!r}")
        if state_format not in ("packed", "subclass", "auto"):
            raise ValueError(f"state_format must be 'packed', 'subclass', or 'auto', got {state_format!r}")  # fmt: skip
        p_cfg, k_cfg, m_cfg, prof_name, eff_wd, emb_state_fp32 = resolve_optimizer_configs(
            profile=profile, preset=preset, precision=precision, kernel=kernel, moe=moe,
            flat={
                "weight_decay": weight_decay, "mode": mode, "block_size": block_size, "min_numel": min_numel,
                "use_cautious": use_cautious, "cautious_2d_only": cautious_2d_only,
                "m_nf4_sr": m_nf4_sr, "m_codebook": m_codebook, "emb_state_fp32": emb_state_fp32,
                "emb_state_mode": emb_state_mode, "eco_ef_gain": eco_ef_gain, "eco_ef_cap": eco_ef_cap,
                "philox_rounds": philox_rounds, "use_triton": use_triton, "use_l1_lut": use_l1_lut,
                "triton_num_warps": triton_num_warps, "triton_num_stages": triton_num_stages,
                "triton_maxnreg": triton_maxnreg, "triton_waves_per_eu": triton_waves_per_eu,
                "blocks_per_program": blocks_per_program, "mt_max_numel": mt_max_numel,
                "mt_cache_max_entries": mt_cache_max_entries, "use_hw_bf16_sr": use_hw_bf16_sr,
                "capturable": capturable, "expert_chunked_3d": expert_chunked_3d,
                "lazy_expert_step": lazy_expert_step, "cold_wd_policy": cold_wd_policy,
                "kernel_backend": kernel_backend if kernel_backend is not None else _UNSET,
                "cautious_max_scale": cautious_max_scale, "fp32_island_cautious": fp32_island_cautious,
            },
            unset_token=_UNSET, lr=lr, resolve_legacy_preset=resolve_preset,
        )  # fmt: skip
        self.precision_config, self.kernel_config, self.moe_config = p_cfg, k_cfg, m_cfg
        self.profile_name = prof_name
        self.mode, self.weight_mode = p_cfg.mode, _MODE_TO_INT[p_cfg.mode]
        self.block_size, self.min_numel = p_cfg.block_size, p_cfg.min_numel
        self.use_cautious, self.cautious_2d_only = p_cfg.use_cautious, p_cfg.cautious_2d_only
        self.cautious_max_scale: float | None = p_cfg.cautious_max_scale
        self.fp32_island_cautious: bool | None = p_cfg.fp32_island_cautious
        self.exempt_cautious_param_ids = set(exempt_cautious_param_ids) if exempt_cautious_param_ids is not None else set()  # fmt: skip
        self.m_nf4_sr = p_cfg.m_nf4_sr
        self.m_codebook = validate_m_codebook(p_cfg.m_codebook, m_nf4_sr=self.m_nf4_sr)
        self.emb_state_fp32, self.emb_state_mode = bool(emb_state_fp32), p_cfg.emb_state_mode
        self.eco_ef_gain, self.eco_ef_cap = float(p_cfg.eco_ef_gain or 0.0), p_cfg.eco_ef_cap
        self.philox_rounds = p_cfg.philox_rounds
        self.use_triton, self.use_l1_lut = k_cfg.use_triton, k_cfg.use_l1_lut
        self.triton_kernel_version = str(triton_kernel_version)
        self.triton_num_warps, self.triton_num_stages = k_cfg.num_warps, k_cfg.num_stages
        self.triton_maxnreg, self.triton_waves_per_eu = k_cfg.maxnreg, k_cfg.waves_per_eu
        self.blocks_per_program, self.mt_max_numel = k_cfg.blocks_per_program, k_cfg.mt_max_numel
        self._mt_cache_max_entries = k_cfg.mt_cache_max_entries
        self.use_hw_bf16_sr = k_cfg.use_hw_bf16_sr
        self.capturable, self.global_seed = k_cfg.capturable, int(global_seed)
        self.sharded_optimizer, self.rank = bool(sharded_optimizer), int(rank)
        self._step_controller: StepControllerProtocol | None = step_controller
        self.use_main_grad: bool = validate_use_main_grad(use_main_grad)
        validate_main_grad_controller_compat(self.use_main_grad, step_controller)
        self._plugins: dict[str, ZipSRPlugin] = OrderedDict()
        self.monitor = monitor
        self._monitor_step_idx: int = 0
        self._monitor_step_t: torch.Tensor | None = None
        self._monitor_step_begun: bool = False
        self._pending_step_fences: list[Any] = []
        self._global_step: int = 0
        self._param_step_host: dict[int, int] = {}
        self._fp8_epilogue_targets: dict[int, Any] = {}
        self._target_ema_targets: dict[int, Any] = {}
        self.expert_chunked_3d, self.lazy_expert_step = m_cfg.expert_chunked_3d, m_cfg.lazy_expert_step  # fmt: skip
        self.cold_wd_policy: str = validate_cold_wd_policy(m_cfg.cold_wd_policy)
        self._active_expert_masks: dict[int, torch.Tensor] = {}
        self._lazy_slot_tables: dict[int, dict[str, Any]] = {}
        self._warned_non_multiple_ids: set[int] = set()
        self.warn_non_multiple = str(warn_non_multiple)
        self._odd_dim_fp32_fallback_map: dict[int, tuple[str, int]] = {}
        self._odd_dim_summary_emitted: bool = False
        self._state_format_requested: str = state_format
        self._warned_dtype_fallback: bool = False
        self._warned_dtype_fallback_ids: set[int] = set()
        self._warned_non_contig_ids: set[int] = set()
        self._warned_tp_moe3d_ids: set[int] = set()
        self._warned_dcp_stripped_meta: bool = False
        self._fp32_state_decision_cache: dict[int, bool] = {}
        self._param_index_cache: dict[int, tuple[dict[str, Any], int, int]] = {}
        self._mt_cache: OrderedDict[Any, Any] = OrderedDict()
        self._mt_cache_builds: int = 0
        self._transient_grad_overrides: dict[int, torch.Tensor] = {}
        self._plugin_mt_handles: dict[Any, Any] = {}
        self._plugin_scalar_bufs: dict[Any, Any] = {}
        eff_kb = kernel_backend if kernel_backend is not None else (k_cfg.backend if kernel is not None else None)  # fmt: skip
        init_kernel_backend_state(self, eff_kb)
        resolved_params, warned = resolve_init_param_groups(
            params, lr=lr, weight_decay=eff_wd, betas=betas, eps=eps,
            emb_state_fp32=self.emb_state_fp32, emb_state_mode=self.emb_state_mode,
            warn_untagged_params=warn_untagged_params,
        )  # fmt: skip
        self._warned_untagged_params = warned
        defaults = {"lr": lr, "betas": tuple(float(b) for b in betas), "eps": float(eps), "weight_decay": eff_wd, "capturable": self.capturable}  # fmt: skip
        super().__init__(resolved_params, defaults)
        if state_format == "auto":
            self.state_format = "subclass" if any(_is_dtensor(p) for g in self.param_groups for p in g["params"]) else "packed"  # fmt: skip
        else:
            self.state_format = state_format
        self._rebuild_param_index_cache()
        for g in self.param_groups:
            _validate_group_hparams(g)
        self._warned_mode_risks: set[str] = set()
        _warn_weight_mode_risks(self.param_groups, self.mode, self._warned_mode_risks)
        warn_mps_fallback_once(self)
        emit_startup_summary(
            self, profile_name=self.profile_name, quiet=bool(quiet_startup_summary)
        )
    def _policy_kw(self, p_local: torch.Tensor, group: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "eff_mode": self._effective_weight_mode(p_local, group),
            "philox_rounds": self.philox_rounds,
            "eco_ef_gain": self.eco_ef_gain,
            "eco_ef_cap": self.eco_ef_cap,
        }
    def _rebuild_param_index_cache(self) -> None:
        cache: dict[int, tuple[dict[str, Any], int, int]] = {}
        global_idx = 0
        for group in self.param_groups:
            for local_idx, p in enumerate(group["params"]):
                cache[id(p)] = (group, local_idx, global_idx)
                global_idx += 1
        self._param_index_cache = cache
    def add_param_group(self, param_group: dict[str, Any]) -> None:
        has_named_groups = any("param_names" in g for g in self.param_groups)
        pg_in = dict(param_group)
        orig_names = pg_in.get("param_names")
        if orig_names is None and has_named_groups:
            raw_ps = pg_in.get("params", ())
            ps_list = [raw_ps] if isinstance(raw_ps, torch.Tensor) else list(raw_ps)
            pg_in["params"] = ps_list
            pg_in["param_names"] = [get_param_name(p, pg_in) for p in ps_list]
        _validate_group_hparams({**self.defaults, **pg_in})
        validate_add_param_group_dtensor(self, pg_in)
        super().add_param_group(pg_in)
        if orig_names is not None:
            self.param_groups[-1]["param_names"] = list(orig_names)
        elif has_named_groups and "param_names" in pg_in:
            self.param_groups[-1]["param_names"] = list(pg_in["param_names"])
        self._rebuild_param_index_cache()
        _warn_weight_mode_risks(self.param_groups, self.mode, self._warned_mode_risks)
        warn_mps_fallback_once(self)
        self._fp32_state_decision_cache.clear()
        self._mt_cache.clear()
        self._plugin_mt_handles.clear()
        self._plugin_scalar_bufs.clear()
    def _build_meta(self) -> dict[str, Any]:
        return build_state_meta(
            mode=self.mode, block_size=self.block_size, philox_rounds=self.philox_rounds,
            use_l1_lut=self.use_l1_lut, use_cautious=self.use_cautious,
            cautious_2d_only=self.cautious_2d_only, m_nf4_sr=self.m_nf4_sr,
            m_codebook=self.m_codebook, emb_state_fp32=self.emb_state_fp32,
            emb_state_mode=self.emb_state_mode, triton_kernel_version=self.triton_kernel_version,
            expert_chunked_3d=self.expert_chunked_3d,
            cautious_max_scale=self.cautious_max_scale, fp32_island_cautious=self.fp32_island_cautious,
        )  # fmt: skip
    def _validate_meta(self, meta: dict[str, Any]) -> None:
        validate_state_meta(meta, self._build_meta(), expert_chunked_3d=self.expert_chunked_3d)
    def _validate_state_tensor_dtypes(self, state_map: dict[Any, dict[str, Any]]) -> None:
        validate_state_tensor_dtypes(state_map)
    def flush_lazy_wd(self) -> int:
        """Alias for `flush_lazy_experts()`."""
        return self.flush_lazy_experts()
    def state_dict(self) -> dict[str, Any]:
        """Return Schema v2 `state_dict` preserving exact dtypes and flushing pending lazy WD."""
        has_legacy = any(
            isinstance(st, dict) and "expert_log_decay_acc" in st and "log_decay_acc" in st
            for st in self.state.values()
        )
        if (self.lazy_expert_step and self.cold_wd_policy == "lazy_exact" and has_legacy) or self._lazy_slot_tables:  # fmt: skip
            self.flush_lazy_experts()
        return serialize_state_dict(self, super().state_dict())
    def load_state_dict(
        self, state_dict: dict[str, Any], *, load_hparams: bool = True, strict_meta: bool = True,
        allow_dcp_stripped: bool = True, _map_device: torch.device | None = None,
    ) -> None:  # fmt: skip
        """Load a Schema v2 checkpoint with fail-closed validation and dtype/shape preservation."""
        run_load_state_dict_with_hooks(self, state_dict, lambda sd: deserialize_load_state_dict(self, sd, load_hparams=load_hparams, strict_meta=strict_meta, allow_dcp_stripped=allow_dcp_stripped, _map_device=_map_device))  # fmt: skip
        self._plugin_mt_handles.clear()
        self._plugin_scalar_bufs.clear()
    def switch_mode(self, mode: str) -> dict[str, Any]:
        """Hot-switch quantized BF16 mode between `'bf16_sr_noeco'` and `'bf16_int8_kahan'`."""
        from .kernels.optim_step import run_switch_mode
        out = run_switch_mode(self, mode, is_capturing_fn=_is_cuda_capturing)
        _warn_weight_mode_risks(self.param_groups, self.mode, self._warned_mode_risks)
        return out
    def register_plugin(self, plugin: ZipSRPlugin) -> None:
        if not isinstance(plugin, ZipSRPlugin):
            raise TypeError(f"Expected a ZipSRPlugin instance, got {type(plugin).__name__}")
        pname = str(plugin.name)
        if not pname:
            raise ValueError("ZipSRPlugin.name must be a non-empty string.")
        prev = self._plugins.get(pname)
        if prev is not None and prev is not plugin:
            prev.on_detach(self)
        self._plugins[pname] = plugin
        plugin.on_attach(self)
    def unregister_plugin(self, name: str) -> ZipSRPlugin | None:
        plugin = self._plugins.pop(str(name), None)
        if plugin is not None:
            plugin.on_detach(self)
        return plugin
    def get_plugin(self, name: str) -> ZipSRPlugin | None:
        return self._plugins.get(str(name))
    def set_active_expert_mask(self, param: torch.Tensor, mask: torch.Tensor | None) -> None:
        """Supply per-expert bool/uint8 mask or `tokens_per_expert` counts to skip grad scans."""
        if mask is None:
            self._active_expert_masks.pop(id(param), None)
            return
        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"active_expert_mask must be a torch.Tensor or None, got {type(mask).__name__}")  # fmt: skip
        self._active_expert_masks[id(param)] = mask
    def register_lazy_slot_table(
        self, param: torch.Tensor, num_slots: int, *, policy: str = "momentum_decay_only",
        cold_wd_policy: str = "lazy_exact", betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
    ) -> dict[str, Any]:  # fmt: skip
        """Register a 2D external memory table (e.g. Engram) for unified O(1) lazy slot decay."""
        p_loc = _unwrap_local(param)
        entry = {
            "param": param, "schedule": LazyDecaySchedule(keep_lrs=(validate_adamw_lazy_policy(policy) == "inertial_coast")),
            "tracker": LazySlotTracker(num_slots, device=p_loc.device),
            "m_state": torch.zeros((num_slots, p_loc.numel() // max(1, num_slots)), dtype=torch.float32, device=p_loc.device),  # fmt: skip
            "v_state": torch.zeros((num_slots, p_loc.numel() // max(1, num_slots)), dtype=torch.float32, device=p_loc.device),  # fmt: skip
            "beta1": float(betas[0]), "beta2": float(betas[1]), "eps": float(eps),
            "policy": validate_adamw_lazy_policy(policy),
            "cold_wd_policy": validate_cold_wd_policy(cold_wd_policy),
        }
        self._lazy_slot_tables[id(param)] = entry
        return entry
    def step_sparse_slots(
        self, param: torch.Tensor, active_slot_ids: torch.Tensor, grad_slices: torch.Tensor,
        *, lr: float, wd: float = 0.0,
    ) -> int:  # fmt: skip
        """Update only active rows of a registered lazy slot table using float64 `cum_log_wd`."""
        entry = self._lazy_slot_tables.get(id(param))
        if entry is None:
            raise KeyError("Parameter is not registered via register_lazy_slot_table().")
        return step_sparse_slot_table_adamw(param, active_slot_ids, grad_slices, entry, lr=lr, wd=wd)
    def flush_lazy_experts(self) -> int:
        """Flush closed-form cold-expert and sparse slot-table catch-up (0-bit idempotent)."""
        if any(_is_cuda_capturing(_unwrap_local(p).device) for g in self.param_groups for p in g["params"]):  # fmt: skip
            raise RuntimeError("Cannot flush lazy experts during active CUDA Graph capture.")
        with torch.no_grad():
            total = sum(flush_lazy_expert_decay_state(p, st) for g in self.param_groups for p in g["params"] if (st := self.state.get(p)) is not None)  # fmt: skip
            total += sum(flush_lazy_slot_table(e["param"], e) for e in self._lazy_slot_tables.values())  # fmt: skip
        return total
    def flush_lazy_expert_decay(self) -> int:
        """Alias for `flush_lazy_experts()`."""
        return self.flush_lazy_experts()
    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear native gradients and release controller transient FP32 buffers."""
        super().zero_grad(set_to_none=set_to_none)
        if self.use_main_grad:
            clear_main_grads(self.param_groups, set_to_none=set_to_none)
        if self._step_controller is not None:
            self._step_controller.release_transient_grads(clear_native_grads=set_to_none)
    def _effective_weight_mode(self, p_local: torch.Tensor, group: dict[str, Any] | None = None) -> int:  # fmt: skip
        if p_local.dtype != torch.bfloat16:
            return WEIGHT_MODE_FP32_MASTER
        g_mode = group.get("mode") if group is not None else None
        return _MODE_TO_INT[str(g_mode)] if g_mode is not None else self.weight_mode
    def _should_use_moe3d(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        if not self.expert_chunked_3d:
            return False
        p_local = _unwrap_local(p)
        if p_local.ndim not in (3, 4) or math.prod(p_local.shape[1:]) < self.block_size:
            return False
        if hasattr(p, "placements") and has_non_dim0_shard(p.placements):
            pid = id(p)
            if pid not in self._warned_tp_moe3d_ids:
                self._warned_tp_moe3d_ids.add(pid)
                warnings.warn(f"MoE3D expert-chunked state requires Shard(0) along expert dim 0, got {p.placements!r}; falling back to dense/FP32 per-shard state.", UserWarning, stacklevel=3)  # fmt: skip
            return False
        return bool(group["is_moe_grouped"]) if "is_moe_grouped" in group else True
    def _should_use_fp32_state(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        pid = id(p)
        is_registered = pid in self._param_index_cache
        if is_registered and (cached := self._fp32_state_decision_cache.get(pid)) is not None:
            return cached
        p_local = _unwrap_local(p)
        decision = False
        if bool(group.get("fp32_state", False)) or (
            (self.emb_state_fp32 or self.emb_state_mode == "row_v_int8_m")
            and bool(group.get("zipsr_emb", False)) and not should_use_emb_rowv(self, p, group)
        ) or p_local.ndim < 2 or int(p.numel()) == 0:  # fmt: skip
            decision = True
        elif self._should_use_moe3d(p, group) and int(p.numel()) >= self.min_numel:
            decision = False
        elif int(p.numel()) < self.min_numel:
            decision = True
        elif _is_dtensor(p):
            if not check_dtensor_block_aligned(p, p_local, self.block_size):
                if pid not in self._warned_non_multiple_ids:
                    self._warned_non_multiple_ids.add(pid)
                    warnings.warn(f"DTensor shape={tuple(int(s) for s in p.shape)} with placements={p.placements!r} is not topology-invariantly divisible by block_size={self.block_size}; falling back to FP32 optimizer state.", UserWarning, stacklevel=3)  # type: ignore[attr-defined]  # fmt: skip
                decision = True
        elif (n_local := int(p_local.numel())) % self.block_size != 0:
            record_odd_dim_fp32_fallback(self, p, n_local)
            decision = True
        if is_registered:
            self._fp32_state_decision_cache[pid] = decision
        return decision
    def _should_apply_cautious(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        if not self.use_cautious or bool(group.get("cautious_exempt", False)) or id(p) in self.exempt_cautious_param_ids:  # fmt: skip
            return False
        return not (self.cautious_2d_only and _unwrap_local(p).ndim < 2)
    def _derive_seed(self, p: torch.Tensor, group: dict[str, Any], p_idx: int, global_p_idx: int, step_int: int) -> int:  # fmt: skip
        names = group.get("param_names")
        fqn = names[p_idx] if (names is not None and p_idx < len(names)) else f"p{global_p_idx}"
        shard_coord = extract_dtensor_shard_coord(p)
        use_gbo = bool(group.get("global_block_offset_mode", False))
        if shard_coord or use_gbo or self.global_seed != 0:
            return derive_hsdp_sr_seed(
                self.global_seed, step_int, fqn, shard_coord, use_global_block_offset=use_gbo
            )
        return compute_ddp_sr_step_seed(step_int, global_p_idx, rank=self.rank, sharded_optimizer=self.sharded_optimizer)  # fmt: skip
    def _init_param_state(self, p: torch.Tensor, group: dict[str, Any], *, use_fp32_state: bool, capturable: bool) -> dict[str, Any]:  # fmt: skip
        return init_param_state(
            p, group, use_fp32_state=use_fp32_state, capturable=capturable,
            eff_mode=self._effective_weight_mode(_unwrap_local(p), group),
            block_size=self.block_size, state_format=self.state_format,
            use_moe3d=self._should_use_moe3d(p, group), use_emb_rowv=should_use_emb_rowv(self, p, group),
        )  # fmt: skip
    def _writeback_bf16_policy(
        self, p_local: torch.Tensor, w_flat: torch.Tensor, upd: torch.Tensor, m_new: torch.Tensor,
        g_flat: torch.Tensor, den: torch.Tensor, st: dict[str, Any], *,
        lr_f: float | torch.Tensor, bc1: float | torch.Tensor, decay: float | torch.Tensor,
        eff_mode: int, base_seed: int, step_counter: int | torch.Tensor,
        lr_sc_dev: torch.Tensor | None = None,
    ) -> torch.Tensor:  # fmt: skip
        return writeback_bf16_policy(
            p_local, w_flat, upd, m_new, g_flat, den, st, lr_f=lr_f, bc1=bc1, decay=decay,
            base_seed=base_seed, step_counter=step_counter, lr_sc_dev=lr_sc_dev,
            **{**self._policy_kw(p_local, None), "eff_mode": eff_mode},
        )  # fmt: skip
    def _step_fp32_state_param(
        self, p_local: torch.Tensor, g_local: torch.Tensor, st: dict[str, Any], *,
        lr: float | torch.Tensor, b1: float, b2: float, eps: float, wd: float, capturable: bool,
        use_cautious: bool, base_seed: int = 0, lr_scale: torch.Tensor | None = None,
        group: dict[str, Any] | None = None,
    ) -> None:  # fmt: skip
        step_fp32_state_param(
            p_local, g_local, st, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd, capturable=capturable,
            use_cautious=use_cautious, block_size=self.block_size, base_seed=base_seed,
            lr_scale=lr_scale, cautious_max_scale=self.cautious_max_scale,
            **self._policy_kw(p_local, group),
        )  # fmt: skip
    def _step_quant_cpu_or_eager(
        self, p_local: torch.Tensor, g_local: torch.Tensor, st: dict[str, Any], *,
        lr: float | torch.Tensor, b1: float, b2: float, eps: float, wd: float, base_seed: int,
        capturable: bool, use_cautious: bool, lr_scale: torch.Tensor | None = None,
        group: dict[str, Any] | None = None, global_elem_offset: int = 0,
    ) -> None:  # fmt: skip
        step_quant_cpu_or_eager(
            p_local, g_local, st, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd, base_seed=base_seed,
            capturable=capturable, use_cautious=use_cautious, state_format=self.state_format,
            block_size=self.block_size, m_nf4_sr=self.m_nf4_sr, m_codebook=self.m_codebook,
            lr_scale=lr_scale, cautious_max_scale=self.cautious_max_scale,
            global_elem_offset=global_elem_offset, **self._policy_kw(p_local, group),
        )  # fmt: skip
    def _flush_fp32_foreach_bucket(self, items: list[dict[str, Any]]) -> None:
        flush_fp32_foreach_bucket(items, philox_rounds=self.philox_rounds)
    def _build_or_get_mt_bucket(self, topo_key: tuple[Any, ...], items: list[dict[str, Any]], *, blocks_per_program: int | None = None) -> dict[str, Any]:  # fmt: skip
        bpp = self.blocks_per_program if blocks_per_program is None else blocks_per_program
        bucket, built_new = build_or_get_mt_bucket(self._mt_cache, self._mt_cache_max_entries, topo_key, items, blocks_per_program=bpp)  # fmt: skip
        if built_new:
            self._mt_cache_builds += 1
        return bucket
    def _get_or_init_state(self, p: torch.Tensor, group: dict[str, Any], *, use_fp32_state: bool, capturable: bool) -> tuple[dict[str, Any], bool]:  # fmt: skip
        st = self.state.get(p)
        if st is None or "step" not in st:
            init_st = self._init_param_state(p, group, use_fp32_state=use_fp32_state, capturable=capturable)  # fmt: skip
            if st is None:
                st = init_st
            else:
                for k, v in init_st.items():
                    st.setdefault(k, v)
            self.state[p] = st
            return st, True
        return st, False
    def _step_one_param(
        self, p: torch.Tensor, group: dict[str, Any], p_idx: int, global_p_idx: int, *,
        grad_override: torch.Tensor | None = None, lr_scale: torch.Tensor | None = None,
    ) -> None:  # fmt: skip
        from .kernels.optim_step import run_step_one_param
        run_step_one_param(self, p, group, p_idx, global_p_idx, grad_override=grad_override, lr_scale=lr_scale)
    def step_single_param(self, param: torch.Tensor, *, grad_override: torch.Tensor | None = None, lr_scale: torch.Tensor | None = None) -> None:  # fmt: skip
        """Update a single parameter in O(1) via cached index map (`step_in_backward=True`)."""
        while self._pending_step_fences:
            self._pending_step_fences.pop(0)()
        info = self._param_index_cache.get(id(param))
        if info is None:
            self._rebuild_param_index_cache()
            info = self._param_index_cache.get(id(param))
        if info is None:
            return
        group, local_idx, global_idx = info
        with torch.no_grad():
            if not self._monitor_step_begun:
                begin_opt_monitor(self)
            self._step_one_param(param, group, local_idx, global_idx, grad_override=grad_override, lr_scale=lr_scale)  # fmt: skip
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        """Perform a single optimization step following the standard PyTorch `Optimizer` contract."""
        from .kernels.optim_step import run_optimizer_step
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        return run_optimizer_step(self, loss)
    def step_with_probe(self, closure: Callable[[], Any] | None = None) -> dict[str, Any]:
        """Run `step(closure)` and return lightweight state telemetry (unwrapping DTensor)."""
        loss = self.step(closure=closure)
        ps = compute_state_probe_stats(self.state, odd_dim_fallback_map=self._odd_dim_fp32_fallback_map)  # fmt: skip
        return {
            "loss": loss, "num_quantized_params": ps[0], "num_fp32_params": ps[1],
            "state_bytes": ps[2], "num_odd_dim_fp32_fallback": ps.num_odd_dim_fp32_fallback,
            "odd_dim_fp32_fallback_bytes": ps.odd_dim_fp32_fallback_bytes,
        }  # fmt: skip
ZIPSRSynthAdamW = ZipSRAdamW
