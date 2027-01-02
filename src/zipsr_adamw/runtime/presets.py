# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Turnkey cross-domain presets for VLA, Diffusion/Flow, World Models, VLM, and RLVR."""
from __future__ import annotations

import contextlib
import copy
import functools
import importlib
import importlib.util
import inspect
import sys
import warnings
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn as nn

from ..core.grouping_policy import normalize_emb_state_mode
from ..core.primitives import get_device_module
from ..distributed.layer_pager import LayerPagedZipSR
from ..runtime.ema import HostPolyakEMA
from .activation_offload import (
    _PendingHostPool,
    _allow_async_h2d,
    _collect_param_storage_ptrs,
    _consume_paged_controller_kwargs,
    _get_offload_stream,
    _pack_activation,
)
from .builder import ZipSRBundle, build_zipsr_adamw
from .epilogue_plugins import attach_target_encoder_ema_epilogue
from .host_dma import create_device_event

PackingBackend = Literal["flash_varlen", "flex_attention", "sdpa", "none"]
LMHeadBackend = Literal["zipsr", "liger", "standard"]
_VALID_LM_HEAD_BACKENDS: frozenset[str] = frozenset({"zipsr", "liger", "standard"})
_VALID_PACKING_OPTIONS: frozenset[str] = frozenset({"auto", "flash_varlen", "flex_attention", "sdpa", "none"})
_DEFAULT_EMA_KWARGS: dict[str, Any] = {"mode": "ema", "decay": 0.999, "update_every": 10}
VLA_CONTINUOUS_TOKENS: tuple[str, ...] = (
    "action_head", "action_in_proj", "action_out_proj", "state_proj", "time_mlp_in", "time_mlp_out",
    "action_time_mlp_in", "action_time_mlp_out", "unet", "diffusion", "conv1d",
)
PRESET_ALIASES: dict[str, str] = {"rlvr": "llm_rlvr", "low_forget": "sft_low_forget", "agent_posttrain": "moe_agent_posttrain"}
PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    "vla_finetune": {
        "mode": "bf16_int8_kahan",
        "use_cautious": True,
        "cautious_2d_only": True,
        "emb_state_mode": "4bit",
        "conv_fp32_max_numel": 65536,
        "continuous_tokens": VLA_CONTINUOUS_TOKENS,
        "enable_ema_default": True,
        "ema_config": {
            "mode": "ema",
            "decay": 0.995,
            "decay_schedule": "diffusers_power",
            "power": 0.75,
            "update_every": 1,
        },
        "target_ema_config": None,
        "lr_rules": {
            "vision_tower": {"lr_scale": 0.1},
            "vlm": {"lr_scale": 0.1},
            "language_model": {"lr_scale": 0.1},
        },
    },
    "diffusion_flow": {
        "mode": "bf16_int8_kahan",
        "use_cautious": True,
        "cautious_2d_only": True,
        "emb_state_mode": "4bit",
        "conv_fp32_max_numel": 65536,
        "continuous_tokens": VLA_CONTINUOUS_TOKENS,
        "enable_ema_default": True,
        "ema_config": {
            "mode": "edm2_power",
            "sigma_rel": 0.10,
            "update_every": 10,
        },
        "target_ema_config": None,
        "lr_rules": None,
    },
    "looped_tied": {
        "mode": "bf16_int8_kahan",
        "use_cautious": False,
        "cautious_2d_only": True,
        "emb_state_mode": "row_v_int8_m",
        "conv_fp32_max_numel": 65536,
        "continuous_tokens": VLA_CONTINUOUS_TOKENS,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": None,
        "lr_rules": None,
    },
    "world_model_jepa": {
        "mode": "bf16_sr_noeco",
        "use_cautious": True,
        "cautious_2d_only": True,
        "emb_state_mode": "4bit",
        "conv_fp32_max_numel": 65536,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": {
            "tau": 0.996,
            "target_mode": "bf16_sr",
        },
        "lr_rules": {
            "predictor": {"lr_scale": 1.0},
        },
    },
    "vlm_multistage": {
        "mode": "bf16_sr_noeco",
        "use_cautious": True,
        "cautious_2d_only": True,
        "emb_state_mode": "4bit",
        "conv_fp32_max_numel": 65536,
        "enable_ema_default": False,
        "ema_config": {
            "mode": "ema",
            "decay": 0.999,
            "update_every": 10,
        },
        "target_ema_config": None,
        "lr_rules": {
            "vision_tower": {"lr_scale": 0.1},
            "visual": {"lr_scale": 0.1},
            "mm_projector": {"lr_scale": 1.0},
            "multi_modal_projector": {"lr_scale": 1.0},
            "aligner": {"lr_scale": 1.0},
        },
    },
    # Verified v0.2.2 Gemma-4-E2B 7-arm RLVR champion defaults.
    "llm_rlvr": {
        "mode": "bf16_int8_kahan",
        "use_cautious": False,
        "cautious_2d_only": True,
        "emb_state_mode": "row_v_int8_m",
        "conv_fp32_max_numel": 65536,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": None,
        "lr_rules": None,
    },
    # Low-forgetting SFT preset: decoupled W_0 anchor pull instead of decay-to-zero.
    "sft_low_forget": {
        "mode": "bf16_int8_kahan",
        "use_cautious": False,
        "cautious_2d_only": True,
        "emb_state_mode": "4bit",
        "weight_decay": 0.0,
        "lr": 1e-5,
        "conv_fp32_max_numel": 65536,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": None,
        "enable_anchor_default": False,
        "anchor_config": {
            "anchor_decay": 0.01,
            "pull_every": 16,
            "storage_dtype": "bf16",
            "anchor_2d_only": True,
        },
        "lr_rules": None,
    },
    "small_cluster_fsdp2": {
        "mode": "bf16_sr_noeco",
        "use_cautious": False,
        "cautious_2d_only": True,
        "emb_state_mode": "row_v_int8_m",
        "state_format": "subclass",
        "weight_decay": 0.0,
        "lr": 1e-4,
        "conv_fp32_max_numel": 65536,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": None,
        "enable_anchor_default": False,
        "lr_rules": None,
    },
    # Vals RSI Index Task-04 / Qwen3.6-35B-A3B anti-forgetting MoE post-training recipe:
    # bf16_int8_kahan + row_v_int8_m (248K vocab) + 3D/4D MoE lazy cold-expert skip +
    # NF4-block128 HostAnchorW0 (0.53 B/p host RAM, skip_cold_experts=True).
    "moe_agent_posttrain": {
        "mode": "bf16_int8_kahan",
        "use_cautious": False,
        "cautious_2d_only": True,
        "emb_state_mode": "row_v_int8_m",
        "weight_decay": 0.0,
        "lr": 1e-5,
        "conv_fp32_max_numel": 65536,
        "expert_chunked_3d": True,
        "lazy_expert_step": True,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": None,
        "enable_anchor_default": True,
        "anchor_config": {
            "anchor_decay": 0.01,
            "pull_every": 16,
            "storage_dtype": "nf4_block128",
            "anchor_2d_only": True,
            "skip_cold_experts": True,
        },
        "lr_rules": None,
    },
}
def resolve_domain_preset(preset: str) -> str:
    key = str(preset).strip().lower()
    canon = PRESET_ALIASES.get(key, key)
    if canon not in PRESET_CONFIGS:
        raise ValueError(
            f"Unsupported preset={preset!r}; expected one of {tuple(PRESET_CONFIGS)} "
            f"(or alias {tuple(PRESET_ALIASES)})."
        )
    return canon
def _build_preset_kwargs(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    keys = ("mode", "use_cautious", "cautious_2d_only", "emb_state_mode", "state_format", "conv_fp32_max_numel", "lr_rules", "weight_decay", "lr", "expert_chunked_3d", "lazy_expert_step")
    kw = {k: cfg[k] for k in keys if k in cfg}
    kw.update(overrides)
    kw["emb_state_mode"], _ = normalize_emb_state_mode(kw.get("emb_state_mode"), emb_state_fp32=bool(kw.get("emb_state_fp32", False)))
    return kw
def _attach_preset_extras(model: nn.Module, bundle: ZipSRBundle, cfg: dict[str, Any], target_encoder: nn.Module | None, enable_ema: bool | None, ema_kwargs: dict[str, Any] | None, target_ema_kwargs: dict[str, Any] | None, enable_anchor: bool | None, anchor_kwargs: dict[str, Any] | None) -> None:
    ema_base = cfg.get("ema_config")
    want_ema = enable_ema if enable_ema is not None else (bool(cfg.get("enable_ema_default")) or (ema_kwargs is not None))
    if want_ema and (ema_base is not None or ema_kwargs is not None):
        bundle.ema = HostPolyakEMA(model, **{**(ema_base or {}), **(ema_kwargs or {})})
        bundle.optimizer.register_plugin(bundle.ema)
    else:
        bundle.ema = None
    bundle.target_ema_handle = attach_target_encoder_ema_epilogue(model, target_encoder, bundle.optimizer, **{**(cfg.get("target_ema_config") or {"tau": 0.996, "target_mode": "bf16_sr"}), **(target_ema_kwargs or {})}) if target_encoder is not None else None
    want_anchor = enable_anchor if enable_anchor is not None else (bool(cfg.get("enable_anchor_default", False)) or (anchor_kwargs is not None))
    if want_anchor:
        from ..anchor import HostAnchorW0
        base_anc = cfg.get("anchor_config") or {"anchor_decay": 0.01, "pull_every": 16, "storage_dtype": "bf16", "anchor_2d_only": True}
        bundle.anchor = HostAnchorW0(model, **{**base_anc, **(anchor_kwargs or {})})
        bundle.optimizer.register_plugin(bundle.anchor)
    else:
        bundle.anchor = None
def build_zipsr_preset(model: nn.Module, preset: str, *, target_encoder: nn.Module | None = None, enable_ema: bool | None = None, ema_kwargs: dict[str, Any] | None = None, target_ema_kwargs: dict[str, Any] | None = None, enable_anchor: bool | None = None, anchor_kwargs: dict[str, Any] | None = None, **overrides: Any) -> ZipSRBundle:
    """Build a domain-configured `ZipSRBundle` with optional `HostPolyakEMA`, Target-EMA,..."""
    cfg = copy.deepcopy(PRESET_CONFIGS[resolve_domain_preset(preset)])
    from ..kernels import emb_rowv as _emb_rowv_ops  # noqa: F401
    bundle = build_zipsr_adamw(model, **_build_preset_kwargs(cfg, overrides))
    _attach_preset_extras(model, bundle, cfg, target_encoder, enable_ema, ema_kwargs, target_ema_kwargs, enable_anchor, anchor_kwargs)
    return bundle
@dataclass
class FastFullFTBundle:
    """Unified handle returned by `enable_fast_full_ft`."""
    model: nn.Module
    optimizer: Any
    controller: Any | None
    anchor: Any | None
    ema: Any | None
    activation_offload_ctx: Callable[[], AbstractContextManager[None]]
    liger_applied: bool
    packing_backend: PackingBackend
    estimated_vram_gb: float
    chunked_ce_loss_fn: Callable[..., torch.Tensor] | None = None
    memory_plan: Any | None = None
    _detached: bool = field(default=False, init=False, repr=False)
    def detach(self) -> None:
        """Idempotently detach hooks and close owned host-memory handles (`RT2-06`/`RT2-07`)."""
        if self._detached:
            return
        try:
            if self.anchor is not None:
                if hasattr(self.anchor, "detach"):
                    self.anchor.detach()
                if hasattr(self.anchor, "close"):
                    self.anchor.close()
            if self.ema is not None and hasattr(self.ema, "close"):
                self.ema.close()
            if hasattr(self.optimizer, "close"):
                self.optimizer.close()
            elif hasattr(self.optimizer, "detach_layer_hooks"):
                self.optimizer.detach_layer_hooks()
            if self.controller is not None:
                if hasattr(self.controller, "remove_hooks"):
                    self.controller.remove_hooks()
                if hasattr(self.controller, "release_transient_grads"):
                    self.controller.release_transient_grads(clear_native_grads=True)
                elif hasattr(self.controller, "detach"):
                    self.controller.detach()
        finally:
            self._detached = True
def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False
def _probe_packing_backend(packing: str) -> PackingBackend:
    req = str(packing).strip().lower()
    if req not in _VALID_PACKING_OPTIONS:
        raise ValueError(
            f"Unsupported packing={packing!r}; expected one of {sorted(_VALID_PACKING_OPTIONS)}."
        )
    if req != "auto":
        return req  # type: ignore[return-value]
    if _module_available("flash_attn"):
        return "flash_varlen"
    if _module_available("torch.nn.attention.flex_attention"):
        return "flex_attention"
    if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        return "sdpa"
    return "none"
def _unpack_activation(packed: Any, streams: dict[tuple[str, int], Any], host_pool: _PendingHostPool | None = None) -> torch.Tensor:
    if not (isinstance(packed, tuple) and len(packed) == 5 and packed[0] == "__zipsr_offload__"):
        return packed
    if packed[2].type not in ("cuda", "xpu"):
        return packed[1].to(device=packed[2], dtype=packed[3])
    if host_pool is not None:
        host_pool.reap()
    mod, copy_s = get_device_module(packed[2]), _get_offload_stream(streams, packed[2])
    cur_s = mod.current_stream(device=packed[2])
    ev_alloc, ev_h2d = create_device_event(packed[2]), create_device_event(packed[2])
    dev_buf = torch.empty(packed[1].shape, dtype=packed[3], device=packed[2])
    ev_alloc.record(cur_s)
    dev_buf.record_stream(copy_s)
    use_async = bool(packed[1].is_pinned()) and _allow_async_h2d(packed[2])
    with mod.stream(copy_s):
        copy_s.wait_event(ev_alloc)
        if packed[4] is not None:
            copy_s.wait_event(packed[4])
        dev_buf.copy_(packed[1], non_blocking=use_async)
        ev_h2d.record(copy_s)
    cur_s.wait_event(ev_h2d)
    if use_async and host_pool is not None:
        host_pool.keep(ev_h2d, packed[1], stream=copy_s)
    return dev_buf
@contextlib.contextmanager
def _offload_hooks_ctx(threshold: int, want_pin: bool, param_ptrs: set[int]) -> Any:
    streams: dict[tuple[str, int], Any] = {}
    host_pool = _PendingHostPool()
    try:
        with torch.autograd.graph.saved_tensors_hooks(lambda t: _pack_activation(t, threshold, want_pin, param_ptrs, streams), lambda p: _unpack_activation(p, streams, host_pool)):
            yield
    finally:
        host_pool.drain()
def activation_offload_context(enabled: bool = True, pin_memory: bool = True, min_bytes: int = 65536, *, model: nn.Module | None = None) -> AbstractContextManager[None]:
    """Context manager offloading saved autograd activation tensors to CPU RAM."""
    if int(min_bytes) < 0:
        raise ValueError(f"min_bytes must be >= 0, got {min_bytes}")
    if not enabled:
        return contextlib.nullcontext()
    return _offload_hooks_ctx(int(min_bytes), bool(pin_memory), _collect_param_storage_ptrs(model))
def _filter_callable_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}
def _try_apply_liger_kernel(
    model: nn.Module,
    *,
    use_liger: bool | str,
    lm_head_backend: LMHeadBackend,
) -> bool:
    if use_liger is False:
        return False
    if isinstance(use_liger, str) and use_liger.strip().lower() in ("false", "0", "none", "off"):
        return False
    try:
        mp_mod = importlib.import_module("liger_kernel.transformers.monkey_patch")
    except ImportError:
        return False
    apply_fn: Callable[..., Any] | None = getattr(mp_mod, "_apply_liger_kernel_to_instance", None)
    if not callable(apply_fn):
        mapping = getattr(mp_mod, "MODEL_TYPE_TO_APPLY_LIGER_FN", None)
        model_type = getattr(getattr(model, "config", None), "model_type", None)
        if isinstance(mapping, dict) and model_type in mapping:
            cand = mapping[model_type]
            if callable(cand):
                apply_fn = cand
    if apply_fn is None:
        return False
    # Mandatory conflict guard: keep Liger CE/FLCE disabled unless lm_head_backend == "liger"
    # so ZipSR chunked_linear_cross_entropy / ZipSRFSDP2LMHead never double-patches model.forward.
    allow_liger_ce = lm_head_backend == "liger"
    desired_kwargs: dict[str, Any] = {
        "rope": True,
        "rms_norm": True,
        "swiglu": True,
        "cross_entropy": False,
        "fused_linear_cross_entropy": allow_liger_ce,
    }
    filtered = _filter_callable_kwargs(apply_fn, desired_kwargs)
    apply_fn(model, **filtered)
    return True
def _enable_grad_checkpointing(model: nn.Module) -> None:
    fn = getattr(model, "gradient_checkpointing_enable", None)
    if not callable(fn):
        return
    if not model.training:
        warnings.warn("Gradient checkpointing requires training mode; switching model from eval() to train().", UserWarning, stacklevel=3)
        model.train()
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "use_cache", False) is not False:
        try:
            cfg.use_cache = False
        except (AttributeError, TypeError):
            pass
    try:
        fn(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        fn()
def _estimate_bytes_per_param(mode: str | None) -> float:
    key = (mode or "bf16_sr_noeco").strip().lower()
    if key == "bf16_int8_kahan":
        return 4.0625
    if key == "fp32_master":
        return 5.0625
    return 3.0625
def _dedup_param_count(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        total += int(p.numel())
    return total
def _resolve_ft_anchor_ema(pcfg: dict[str, Any], anchor_decay: float | None, anchor_kwargs: dict[str, Any] | None, use_ema: bool, ema_kwargs: dict[str, Any] | None) -> tuple[bool, bool | None, dict[str, Any], dict[str, Any] | None]:
    if anchor_decay is not None and anchor_kwargs is not None and "anchor_decay" in anchor_kwargs:
        if float(anchor_kwargs["anchor_decay"]) != float(anchor_decay):
            raise ValueError(f"Conflicting anchor_decay={anchor_decay} vs anchor_kwargs['anchor_decay']={anchor_kwargs['anchor_decay']}.")
    m_anc = {**(pcfg.get("anchor_config") or {}), **(anchor_kwargs or {})}
    if anchor_decay is None and anchor_kwargs is None:
        want_anc, anc_arg = bool(pcfg.get("enable_anchor_default", False)), None
    elif anchor_decay is not None and float(anchor_decay) == 0.0 and anchor_kwargs is None:
        want_anc, anc_arg = False, False
    else:
        want_anc, anc_arg = True, True
        if anchor_decay is not None and float(anchor_decay) > 0.0:
            m_anc["anchor_decay"] = float(anchor_decay)
    m_ema = {**_DEFAULT_EMA_KWARGS, **(ema_kwargs or {})} if (use_ema or ema_kwargs is not None) else None
    return want_anc, anc_arg, m_anc, m_ema
def _model_param_split_counts(model: nn.Module, vocab_threshold: int = 32768) -> tuple[int, int, bool]:
    emb_ids = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) and int(m.num_embeddings) >= vocab_threshold for p in m.parameters(recurse=False)}
    seen, n_trunk, n_emb = set(), 0, 0
    for name, p in model.named_parameters(remove_duplicate=False):
        if id(p) in seen:
            continue
        seen.add(id(p))
        is_v = id(p) in emb_ids or (p.ndim == 2 and int(p.shape[0]) >= vocab_threshold and any(k in name.lower() for k in ("embed", "lm_head", "wte")))
        n_emb, n_trunk = (n_emb + int(p.numel()), n_trunk) if is_v else (n_emb, n_trunk + int(p.numel()))
    return n_trunk, n_emb, n_emb > 0
def _select_resident_layers(model: nn.Module, eff_budget_gb: float, mode: str, n_trunk: int, n_emb: int, use_emb_rowv: bool, grad_accum: int = 1) -> int | None:
    from ..distributed.layer_pager_hooks import _discover_transformer_layers
    bpp = _estimate_bytes_per_param(mode) + (2.0 if int(grad_accum) > 1 else 0.0)
    emb_bpp = (3.03 + (2.0 if int(grad_accum) > 1 else 0.0)) if use_emb_rowv else (14.0 + (4.0 if int(grad_accum) > 1 else 0.0))
    m_base = (n_trunk * bpp + n_emb * emb_bpp) / float(1024**3)
    m_avail = eff_budget_gb - max(2.5, 0.22 * eff_budget_gb)
    if m_base <= m_avail:
        return None
    layers = _discover_transformer_layers(model, dedup=False)
    if not layers:
        return 0
    per_layer = max(1e-6, (n_trunk * bpp / float(1024**3)) / float(len(layers)))
    fixed = (n_emb * emb_bpp) / float(1024**3)
    fit = int(max(0.0, (m_avail - fixed) // per_layer))
    return min(max(0, fit), max(0, len(layers) - 1))
def _setup_paged_fast_ft(model: nn.Module, pcfg: dict[str, Any], consumer_vram_gb: float, lr: float, pin_memory: bool, gradient_checkpointing: bool, want_anc: bool, m_anc: dict[str, Any], m_ema: dict[str, Any] | None, kwargs: dict[str, Any], *, step_in_backward: bool = False, resident_layer_count: int | None = None, nonfinite_guard: str = "per_tensor") -> tuple[Any, None, Any, Any, float]:
    if nonfinite_guard == "zdr2_rollback":
        raise ValueError("LayerPagedZipSR does not support nonfinite_guard='zdr2_rollback' (cross-slab atomic rollback is not wired); use 'per_tensor' or 'off'.")
    pkw = {
        "mode": pcfg.get("mode", "bf16_int8_kahan"),
        "emb_state_mode": pcfg.get("emb_state_mode", "row_v_int8_m"),
        "weight_decay": pcfg.get("weight_decay", 0.0),
        **({"enable_hf_checkpointing": False, "auto_checkpoint": True} if gradient_checkpointing else {}),
        **kwargs,
    }
    eff_sib = _consume_paged_controller_kwargs(pkw, step_in_backward)
    if normalize_emb_state_mode(pkw.get("emb_state_mode"))[0] == "row_v_int8_m":
        importlib.import_module("..kernels.emb_rowv", __package__)
    opt = LayerPagedZipSR.for_consumer_gpu(model, vram_gb=float(consumer_vram_gb), lr=lr, pin_memory=pin_memory, step_in_backward=eff_sib, resident_layer_count=pkw.pop("resident_layer_count", resident_layer_count), **pkw)
    anc_obj = ema_obj = None
    if want_anc:
        from ..anchor import HostAnchorW0
        anc_obj = HostAnchorW0(model, **m_anc)
        opt.base_optimizer.register_plugin(anc_obj)
    if m_ema is not None:
        ema_obj = HostPolyakEMA(model, **m_ema)
        opt.base_optimizer.register_plugin(ema_obj)
    rep = opt.report_host_vs_device_bytes()
    max_lb = max((sum(int(hw.numel() * hw.element_size()) for p in rec.unique_params if (hw := opt.host_weights.get(p)) is not None) for rec in getattr(opt, "_layer_records", ())), default=0)
    return opt, None, anc_obj, ema_obj, float(int(rep["device_resident_bytes"]) + max_lb * opt.prefetch_depth) / float(1024**3)
def _setup_resident_fast_ft(model: nn.Module, preset: str, lr: float, step_in_backward: bool, want_anc: bool, anc_arg: bool | None, m_anc: dict[str, Any], m_ema: dict[str, Any] | None, kwargs: dict[str, Any], *, nonfinite_guard: str = "off") -> tuple[Any, Any, Any, Any, float]:
    bundle = build_zipsr_preset(model, preset, lr=lr, step_in_backward=step_in_backward, enable_ema=m_ema is not None, ema_kwargs=m_ema, enable_anchor=False if (step_in_backward and want_anc) else anc_arg, anchor_kwargs=m_anc if (want_anc and not step_in_backward and m_anc) else None, **kwargs)
    anc_obj, ema_obj = bundle.anchor, bundle.ema
    if step_in_backward and want_anc:
        from ..anchor import HostAnchorW0
        anc_obj = HostAnchorW0(model, **m_anc)
        bundle.optimizer.register_plugin(anc_obj)
    if step_in_backward and nonfinite_guard != "off":
        from .grad_pipeline import NonFiniteGradGuard
        bundle.optimizer.register_plugin(NonFiniteGradGuard(step_in_backward_mode=nonfinite_guard))  # type: ignore[arg-type]
    if m_ema is not None and ema_obj is None:
        ema_obj = HostPolyakEMA(model, **m_ema)
        bundle.optimizer.register_plugin(ema_obj)
    est = float(_dedup_param_count(model)) * _estimate_bytes_per_param(str(getattr(bundle.optimizer, "mode", kwargs.get("mode", "bf16_sr_noeco")))) / float(1024**3)
    return bundle.optimizer, bundle.controller, anc_obj, ema_obj, est
def _apply_vram_budget_defaults(
    model: nn.Module, eff_budget_gb: float, eff_kw: dict[str, Any], anchor_decay: float | None,
    anchor_kwargs: dict[str, Any] | None, eff_gc: bool, eff_offload: bool, n_trunk: int, n_emb: int,
) -> tuple[float | None, dict[str, Any] | None, int | None, bool, bool, bool]:
    eff_kw.setdefault("mode", "bf16_sr_noeco")
    if anchor_decay is None and anchor_kwargs is None:
        anchor_decay = 0.01
        anchor_kwargs = {"anchor_decay": 0.01, "pull_every": 16, "storage_dtype": ("nf4_block128" if eff_budget_gb <= 24.0 else "bf16")}
    res_cnt = _select_resident_layers(model, eff_budget_gb, str(eff_kw["mode"]), n_trunk, n_emb, str(eff_kw.get("emb_state_mode", "row_v_int8_m")) == "row_v_int8_m", grad_accum=max(1, int(eff_kw.get("grad_accum", 1))))
    from .memory_bounds import compute_memory_bounds
    m_base_bytes = int(n_trunk * _estimate_bytes_per_param(str(eff_kw["mode"])) + n_emb * 3.03)
    m_base = compute_memory_bounds(m_base_bytes, 0).safe_reserved_upper_bound_gib
    return anchor_decay, anchor_kwargs, res_cnt, (eff_gc or eff_budget_gb <= 24.0 or m_base > 0.65 * eff_budget_gb), (eff_offload or eff_budget_gb <= 16.0 or (res_cnt is not None and eff_budget_gb <= 24.0)), True
def _consume_auto_plan(
    model: nn.Module, preset: str, eff_kw: dict[str, Any], eff_budget_gb: float | None,
    eff_gc: bool, eff_offload: bool, eff_sib: bool,
) -> tuple[Any | None, int | None, bool, bool, bool]:
    auto_plan = bool(eff_kw.pop("auto_plan", False))
    p_kw = {k: eff_kw.pop(k) for k in ("plan_optimizer", "plan_host_ram_budget_gb", "plan_batch_size", "plan_seq_len", "plan_vram_reserve_fraction") if k in eff_kw}
    if not auto_plan:
        return None, None, eff_gc, eff_offload, eff_sib
    from .memory_planner import plan_memory
    ga = max(1, int(eff_kw.get("grad_accum", 1)))
    mp = plan_memory(
        model, optimizer=str(p_kw.get("plan_optimizer", "zipsr_adamw")),
        mode=str(eff_kw.get("mode", PRESET_CONFIGS[resolve_domain_preset(preset)].get("mode", "bf16_sr_noeco"))),
        emb_state_mode=str(eff_kw.get("emb_state_mode", "4bit")), vram_budget_gb=eff_budget_gb,
        host_ram_budget_gb=p_kw.get("plan_host_ram_budget_gb"), vram_reserve_fraction=float(p_kw.get("plan_vram_reserve_fraction", 0.12)),
        batch_size=int(p_kw.get("plan_batch_size", 1)), seq_len=int(p_kw.get("plan_seq_len", 512)),
        gradient_checkpointing=eff_gc, step_in_backward=(eff_sib and ga == 1), grad_accum=ga,
        promote_embeddings=bool(eff_kw.get("promote_embeddings", True) and eff_kw.get("promote_dtypes", True)),
        cast_2d_to_bf16=bool(eff_kw.get("cast_2d_to_bf16", True)),
        promote_dtypes=bool(eff_kw.get("promote_dtypes", True)),
    )
    if mp.recommended_tier == "infeasible":
        raise MemoryError(
            f"auto_plan refused infeasible configuration ({mp.reason}): "
            f"safe_reserved_upper_bound_gib={mp.safe_reserved_upper_bound_gib:.3f}, "
            f"shortfall_bytes={mp.shortfall_bytes}"
        )
    if mp.recommended_tier == "resident_emb_rowv":
        eff_kw.setdefault("emb_state_mode", "row_v_int8_m")
        return mp, None, eff_gc, eff_offload, eff_sib
    if mp.recommended_tier == "layer_pager":
        return mp, mp.recommended_kwargs.get("resident_layer_count"), True, True, bool(mp.recommended_kwargs.get("step_in_backward", True))
    return mp, None, eff_gc, eff_offload, eff_sib


def _validate_fast_ft_args(lm_head_backend: str, nonfinite_guard: str, anchor_decay: float | None, vram_budget_gb: float | None, consumer_vram_gb: float | None) -> None:
    if lm_head_backend not in _VALID_LM_HEAD_BACKENDS or nonfinite_guard not in ("off", "per_tensor", "zdr2_rollback"):
        raise ValueError(f"Invalid lm_head_backend={lm_head_backend!r} or nonfinite_guard={nonfinite_guard!r}.")
    if anchor_decay is not None and float(anchor_decay) < 0.0:
        raise ValueError(f"anchor_decay must be >= 0.0, got {anchor_decay}")
    if vram_budget_gb is not None and consumer_vram_gb is not None and float(vram_budget_gb) != float(consumer_vram_gb):
        raise ValueError(f"Conflicting vram_budget_gb={vram_budget_gb} vs consumer_vram_gb={consumer_vram_gb}.")
def _setup_fast_ft_impl(model: nn.Module, kw: dict[str, Any]) -> FastFullFTBundle:
    from .memory_planner import _cap_budget_to_physical_vram
    _validate_fast_ft_args(kw["lm_head_backend"], kw["nonfinite_guard"], kw["anchor_decay"], kw["vram_budget_gb"], kw["consumer_vram_gb"])
    eff_budget = _cap_budget_to_physical_vram(model, float(kw["vram_budget_gb"]) if kw["vram_budget_gb"] is not None else (float(kw["consumer_vram_gb"]) if kw["consumer_vram_gb"] is not None else None))
    eff_kw, pcfg = dict(kw["kwargs"]), PRESET_CONFIGS[resolve_domain_preset(kw["preset"])]
    if eff_budget is not None and eff_budget <= 16.0:
        eff_kw.setdefault("use_transient_fp32_grad", False)
    if kw["auto_emb_rowv"] and _model_param_split_counts(model)[2] and "emb_state_mode" not in eff_kw and (eff_budget is not None or pcfg.get("emb_state_mode") == "row_v_int8_m"):
        eff_kw["emb_state_mode"] = "row_v_int8_m"
    plan = _consume_auto_plan(model, kw["preset"], eff_kw, eff_budget, bool(kw["gradient_checkpointing"]), bool(kw["activation_offload"]), bool(kw["step_in_backward"]))
    if kw["vram_budget_gb"] is not None and plan[0] is None:
        assert eff_budget is not None
        anc_d, anc_kw, res_cnt, *flags = _apply_vram_budget_defaults(model, eff_budget, eff_kw, kw["anchor_decay"], kw["anchor_kwargs"], plan[2], plan[3], _model_param_split_counts(model)[0], _model_param_split_counts(model)[1])
    else:
        anc_d, anc_kw, res_cnt, flags = kw["anchor_decay"], kw["anchor_kwargs"], plan[1], list(plan[2:])
        if eff_budget is not None and plan[0] is not None and anc_d is None and anc_kw is None:
            anc_d, anc_kw = 0.01, {"anchor_decay": 0.01, "pull_every": 16, "storage_dtype": ("nf4_block128" if eff_budget <= 24.0 else "bf16")}
    if flags[0]:
        _enable_grad_checkpointing(model)
    res: tuple[Any, ...] = (
        _setup_paged_fast_ft(model, pcfg, eff_budget, kw["lr"], kw["pin_memory"], flags[0], _resolve_ft_anchor_ema(pcfg, anc_d, anc_kw, kw["use_ema"], kw["ema_kwargs"])[0], _resolve_ft_anchor_ema(pcfg, anc_d, anc_kw, kw["use_ema"], kw["ema_kwargs"])[2], _resolve_ft_anchor_ema(pcfg, anc_d, anc_kw, kw["use_ema"], kw["ema_kwargs"])[3], eff_kw, step_in_backward=flags[2], resident_layer_count=res_cnt, nonfinite_guard=kw["nonfinite_guard"])
        if (eff_budget is not None and (kw["consumer_vram_gb"] is not None or (kw["vram_budget_gb"] is not None and res_cnt is not None)))
        else _setup_resident_fast_ft(model, kw["preset"], kw["lr"], flags[2], *_resolve_ft_anchor_ema(pcfg, anc_d, anc_kw, kw["use_ema"], kw["ema_kwargs"]), eff_kw, nonfinite_guard=kw["nonfinite_guard"])
    )
    return FastFullFTBundle(model, res[0], res[1], res[2], res[3], functools.partial(activation_offload_context, enabled=flags[1], pin_memory=bool(kw["pin_memory"]), min_bytes=int(kw["activation_offload_min_bytes"]), model=model), _try_apply_liger_kernel(model, use_liger=kw["use_liger"], lm_head_backend=kw["lm_head_backend"]), _probe_packing_backend(kw["packing"]), res[4], chunked_ce_loss_fn=(importlib.import_module("..losses.chunked_ce", __package__).chunked_linear_cross_entropy if (kw["auto_chunked_ce"] and kw["lm_head_backend"] == "zipsr") else None), memory_plan=plan[0])
def enable_fast_full_ft(
    model: nn.Module, *, lr: float = 1e-5, preset: str = "sft_low_forget", use_liger: bool | str = True,
    lm_head_backend: LMHeadBackend = "zipsr", packing: str = "auto", step_in_backward: bool = False,
    activation_offload: bool = False, activation_offload_min_bytes: int = 65536, pin_memory: bool = True,
    anchor_decay: float | None = None, use_ema: bool = False, consumer_vram_gb: float | None = None,
    gradient_checkpointing: bool = False, ema_kwargs: dict[str, Any] | None = None,
    anchor_kwargs: dict[str, Any] | None = None, vram_budget_gb: float | None = None,
    auto_emb_rowv: bool = True, auto_chunked_ce: bool = True,
    nonfinite_guard: Literal["off", "per_tensor", "zdr2_rollback"] = "per_tensor", **kwargs: Any,
) -> FastFullFTBundle:
    """Configure a model for masterless fast full-parameter fine-tuning.

    When ``use_liger=False`` and VRAM is abundant, pass ``auto_chunked_ce=False`` to
    avoid pure-PyTorch ``chunked_ce`` step-time overhead (Colab A100 Job #3b finding).
    """
    return _setup_fast_ft_impl(model, locals())
__all__ = [
    "FastFullFTBundle", "LMHeadBackend", "PRESET_ALIASES", "PRESET_CONFIGS",
    "PackingBackend", "VLA_CONTINUOUS_TOKENS", "activation_offload_context",
    "build_zipsr_preset", "enable_fast_full_ft", "resolve_domain_preset",
]
