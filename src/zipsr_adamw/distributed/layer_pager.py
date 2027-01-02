# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""MegaTrain-orthogonal layer-streaming trainer/optimizer wrapper (`LayerPagedZipSR`)."""
from __future__ import annotations

import math
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn

from ..core.grad_source import validate_main_grad_controller_compat
from ..core.primitives import get_device_module
from ..core.primitives import unwrap_local as _unwrap_local
from ..core.runtime_hooks import StepContext, clear_host_weight, clear_layer_pager, clear_logical_shape, get_expert_pager, get_layer_pager, set_host_weight, set_layer_pager
from ..grouping import split_zipsr_param_groups
from ..optim import ZipSRAdamW
from ..quant import ADAMW4BIT_BLOCK_SIZE, ADAMW4BIT_MIN_NUMEL
from ..runtime.host_dma_arena import PinnedSlabArena as _AlignedSlabPool
from ..runtime.host_dma import allocate_aligned_host_tensor as _allocate_aligned_host_tensor, create_device_event, create_device_stream, read_proc_mem_available_bytes as _read_proc_mem_available_bytes
from .layer_pager_hooks import _assert_no_ddp, _attach_layers_impl, _dedup_layers, _discover_transformer_layers, _state_dict_to_device, _state_dict_to_host, _step_paged_param_impl, _tensor_bytes_and_pinned

_MEGATRAIN_FP32_BPP: float = 12.0  # 4.0 FP32 master + 4.0 m + 4.0 v
_ZIPSR_TRUNK_BPP: float = 3.0625  # 2.0 BF16 SR weight + 1.0625 NF4/Dyn4 state
_HOST_RAM_GUARD_FRACTION: float = 0.85
def _stage_hw_to_slab_pair(
    h_slot: Any, d_slot: Any, hw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h_slot.view(hw.dtype, hw.shape).copy_(hw)
    d_v = d_slot.view(hw.dtype, hw.shape)
    h_used, d_used = h_slot.used_slice(), d_slot.used_slice()
    if d_used.numel() != h_used.numel() or d_used.numel() == 0:
        raise RuntimeError(
            f"LayerPagedZipSR slab cursor mismatch: d_used={d_used.numel()} vs h_used={h_used.numel()}"
        )
    return h_used, d_used, d_v
def estimate_megatrain_vs_zipsr_host_ram(num_params_b: float, *, host_ram_gb: float = 176.0, gpu_vram_gb: float = 96.0, emb_share: float = 0.02, pinned_overhead_gb: float = 6.0) -> dict[str, Any]:
    """Compare MegaTrain FP32 CPU master host RAM vs ZipSR masterless host pool."""
    np_b, hr_gb, gv_gb, ov_gb, es = float(num_params_b), float(host_ram_gb), float(gpu_vram_gb), float(pinned_overhead_gb), float(emb_share)
    if not (math.isfinite(np_b) and np_b > 0.0 and math.isfinite(hr_gb) and hr_gb > 0.0 and math.isfinite(gv_gb) and gv_gb >= 0.0 and math.isfinite(ov_gb) and ov_gb >= 0.0 and math.isfinite(es) and 0.0 <= es <= 1.0):
        raise ValueError(f"Invalid host RAM estimator args: n={num_params_b}, host={host_ram_gb}, gpu={gpu_vram_gb}, emb={emb_share}, ov={pinned_overhead_gb}")
    usable_gb = max(0.0, hr_gb - ov_gb)
    eff_bpp = (1.0 - es) * _ZIPSR_TRUNK_BPP + es * _MEGATRAIN_FP32_BPP
    mt_gb, z_gb = np_b * _MEGATRAIN_FP32_BPP, np_b * eff_bpp
    return {
        "num_params_b": np_b, "host_ram_gb": hr_gb, "gpu_vram_gb": gv_gb,
        "usable_host_ram_gb": usable_gb, "megatrain_fp32_gb": mt_gb, "zipsr_host_gb": z_gb,
        "fits_megatrain": bool(mt_gb <= usable_gb), "fits_zipsr": bool(z_gb <= usable_gb),
        "compression_ratio": mt_gb / max(z_gb, 1e-12),
        "max_params_b_megatrain": usable_gb / _MEGATRAIN_FP32_BPP, "max_params_b_zipsr": usable_gb / eff_bpp,
    }
def _check_consumer_host_ram(model: nn.Module, mode: str, emb_state_mode: str, meminfo_path: str, opt_kw: dict[str, Any]) -> None:
    avail_bytes = _read_proc_mem_available_bytes(meminfo_path)
    if avail_bytes is None:
        raise MemoryError(f"Unable to parse MemAvailable (kB) from {meminfo_path!r} while check_host_ram=True. Pass check_host_ram=False to bypass explicitly.")
    seen_ids: set[int] = set()
    emb_ids = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding) and getattr(m, "weight", None) is not None}
    emb_fp32 = bool(opt_kw.get("emb_state_fp32", str(emb_state_mode).strip().lower() == "fp32"))
    req_bytes = 0
    for p in model.parameters():
        if id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        w_bpp = 4.0 if mode == "fp32_master" else (float(p.element_size()) if not bool(opt_kw.get("demote_to_bf16", True)) else 2.0)
        s_bpp = 8.0 if (emb_fp32 and id(p) in emb_ids) else (2.0625 if mode == "bf16_int8_kahan" else 1.0625)
        req_bytes += int(math.ceil(int(p.numel()) * (w_bpp + (s_bpp if p.ndim >= 2 else 8.0))))
    if req_bytes > int(avail_bytes * _HOST_RAM_GUARD_FRACTION):
        raise MemoryError(f"Estimated host pool ({req_bytes / float(1024**3):.2f} GiB) exceeds 85% of available host RAM ({avail_bytes / float(1024**3):.2f} GiB from {meminfo_path}). Reduce model size, set mode='bf16_sr_noeco', pass pin_memory=False, or free host RAM.")
def _collect_eligible_paged_ids(model: nn.Module, raw_layers: list[nn.Module], groups: list[dict[str, Any]], min_numel: int) -> set[int]:
    total_refs: dict[int, int] = {}
    for _n, p in model.named_parameters(remove_duplicate=False):
        total_refs[id(p)] = total_refs.get(id(p), 0) + 1
    layer_refs: dict[int, int] = {}
    for mod in raw_layers:
        for _n, p in mod.named_parameters(remove_duplicate=False):
            layer_refs[id(p)] = layer_refs.get(id(p), 0) + 1
    eligible: set[int] = set()
    for g in groups:
        if g.get("zipsr_emb") or g.get("zipsr_norm") or g.get("fp32_state") or g.get("cautious_exempt"):
            continue
        for p in g["params"]:
            if p.requires_grad and p.is_floating_point() and p.ndim >= 2 and p.numel() >= min_numel and p.numel() % ADAMW4BIT_BLOCK_SIZE == 0 and total_refs.get(id(p), 0) == layer_refs.get(id(p), 0):
                eligible.add(id(p))
    return eligible
def _restore_paged_param_data(p: nn.Parameter, hw: torch.Tensor) -> None:
    tgt = p.device
    if (tgt.type == "cuda" and torch.cuda.is_available()) or (tgt.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available()):
        try:
            free_b, _tot_b = get_device_module(tgt).mem_get_info(tgt)
            if int(hw.numel() * hw.element_size()) + 256 * 1024 * 1024 > int(free_b):
                tgt = torch.device("cpu")
        except Exception:
            tgt = torch.device("cpu")
    try:
        p.data = hw.detach().to(device=tgt, dtype=hw.dtype).contiguous()
    except RuntimeError:
        p.data = hw.detach().cpu().contiguous()
    clear_logical_shape(p)
    clear_host_weight(p)
def _compute_host_state_bytes(host_state: dict[Any, Any], host_weights: dict[Any, Any]) -> tuple[int, int]:
    skip = ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size")
    tot = paged = 0
    for p, st in host_state.items():
        pb = sum(_tensor_bytes_and_pinned(v)[0] for k, v in st.items() if k not in skip)
        tot += pb
        if p in host_weights:
            paged += pb
    return tot, paged
class LayerPagedZipSR(torch.optim.Optimizer):
    """Stream transformer layers from 4KB-aligned host slabs with ZipSR masterless BF16 +..."""
    def _resolve_layers(self, model: nn.Module, layers: Sequence[nn.Module] | None, resident_layer_count: int | None) -> tuple[int, list[nn.Module], list[nn.Module]]:
        if resident_layer_count is not None and int(resident_layer_count) < 0:
            raise ValueError(f"resident_layer_count must be >= 0, got {resident_layer_count}")
        if layers is not None:
            raw_layers = list(layers)
            if not raw_layers or not all(isinstance(m, nn.Module) for m in raw_layers):
                raise ValueError("layers must be a non-empty sequence of nn.Module objects")
        else:
            raw_layers = _discover_transformer_layers(model, dedup=False)
        res_cnt = 0 if resident_layer_count is None else min(int(resident_layer_count), len(raw_layers))
        paged_raw = raw_layers[res_cnt:] if res_cnt > 0 else raw_layers
        return res_cnt, paged_raw, (_dedup_layers(paged_raw) if paged_raw else [])
    def __init__(
        self,
        model: nn.Module,
        *,
        layers: Sequence[nn.Module] | None = None,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        mode: str = "bf16_sr_noeco",
        pin_memory: bool = True,
        prefetch_depth: int = 2,
        min_numel: int = ADAMW4BIT_MIN_NUMEL,
        demote_to_bf16: bool = True,
        auto_checkpoint: bool = False,
        emb_state_fp32: bool = True,
        emb_state_mode: str | None = None,
        promote_dtypes: bool = True,
        step_in_backward: bool = False,
        resident_layer_count: int | None = None,
        **optimizer_kwargs: Any,
    ) -> None:
        _assert_no_ddp(model)
        if get_expert_pager(model) is not None or get_layer_pager(model) is not None:
            raise RuntimeError("Cannot mount LayerPagedZipSR: model already has an active pager attached.")
        for p in model.parameters():
            if get_expert_pager(p) is not None or get_layer_pager(p) is not None:
                raise RuntimeError("Cannot mount LayerPagedZipSR: parameter already owned by another pager.")
        if int(prefetch_depth) < 1:
            raise ValueError(f"prefetch_depth must be >= 1, got {prefetch_depth}")
        res_cnt, paged_raw, layer_list = self._resolve_layers(model, layers, resident_layer_count)
        self.model, self.use_pin_memory = model, bool(pin_memory)
        self.prefetch_depth, self.min_numel = max(1, int(prefetch_depth)), int(min_numel)
        self.demote_to_bf16, self.auto_checkpoint = bool(demote_to_bf16), bool(auto_checkpoint)
        self.step_in_backward, self.resident_layer_count = bool(step_in_backward), res_cnt
        self._slab_stride = 1
        self._slab_pool = _AlignedSlabPool(prefetch_depth=max(2, self.prefetch_depth))
        self._copy_streams: dict[tuple[str, int], list[Any]] = {}
        q_g, f_g, _, _ = split_zipsr_param_groups(model, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps, promote_embeddings=True, promote_norms=True, promote_dtypes=promote_dtypes, emb_state_fp32=emb_state_fp32, emb_state_mode=emb_state_mode)
        if emb_state_mode is not None:
            optimizer_kwargs["emb_state_mode"] = emb_state_mode
        optimizer_kwargs.setdefault("min_numel", self.min_numel)
        optimizer_kwargs.setdefault("use_triton", True)
        self.base_optimizer = ZipSRAdamW([*q_g, *f_g], mode=mode, **optimizer_kwargs)
        validate_main_grad_controller_compat(bool(getattr(self.base_optimizer, "use_main_grad", False)), self)
        self._init_pager_registries()
        self._attach_layers(layer_list, _collect_eligible_paged_ids(model, paged_raw, self.base_optimizer.param_groups, self.min_numel))
        self._slab_stride = max((len(r.unique_params) for r in self._layer_records), default=1)
        self._slab_pool.n_slots = min(64, max(self._slab_pool.n_slots, max(1, self.prefetch_depth) * self._slab_stride))
        self._rebuild_param_slot_cache()
        self.base_optimizer._rebuild_param_index_cache()
        if self.step_in_backward:
            self._install_resident_sib_hooks()
        set_layer_pager(model, self)
    def _init_pager_registries(self) -> None:
        self._optimizer_step_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_step_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._zero_grad_profile_name = f"Optimizer.zero_grad#{self.__class__.__name__}.zero_grad"
        self._step_supports_amp_scaling = False
        if hasattr(self, "_patch_step_function"):
            self._patch_step_function()
        self.host_state: defaultdict[torch.Tensor, Any] = defaultdict(dict)
        self.host_weights: dict[Any, Any] = {}
        self._host_weight_raws: dict[Any, Any] = {}
        self._host_weight_pinned: dict[Any, Any] = {}
        self._orig_meta: dict[Any, Any] = {}
        self._pending_grads: dict[Any, Any] = {}
        self._staged_grads: dict[Any, Any] = {}
        self._bwd_weight_pin: dict[Any, Any] = {}
        self._ckpt_layers: set[Any] = set()
        self._fwd_seen_layers: set[Any] = set()
        self._active_fwd_tokens: set[Any] = set()
        self._unckpt_fwd_layers: set[Any] = set()
        self._next_fwd_tok = self.max_pinned_layers_seen = self.bwd_pin_hits = 0
        self.bytes_transferred_h2d = self.bytes_transferred_d2h = 0
        self._layer_records: list[Any] = []
        self._resident_hook_handles: list[Any] = []
        self._param_slot_cache: dict[int, tuple[dict[str, Any], int, int]] = {}
        self._warned_unckpt, self._detached = False, False
    def _rebuild_param_slot_cache(self) -> None:
        cache: dict[int, tuple[dict[str, Any], int, int]] = {}
        g_idx = 0
        for grp in self.base_optimizer.param_groups:
            for l_idx, q in enumerate(grp["params"]):
                cache[id(q)] = (grp, l_idx, g_idx)
                g_idx += 1
        self._param_slot_cache = cache
    def _find_param_slot(self, p: nn.Parameter) -> tuple[dict[str, Any], int, int] | None:
        return self._param_slot_cache.get(id(p))
    def _try_sib_paged_step(self, p: nn.Parameter) -> None:
        g_host = self._pending_grads.pop(p, None)
        if g_host is None or p not in self.host_weights or self._detached:
            return
        found = self._find_param_slot(p)
        if found is None:
            return
        grp, l_idx, g_idx = found
        lr_f = float(grp["lr"].item() if isinstance(grp["lr"], torch.Tensor) else grp["lr"])
        if lr_f != 0.0 or float(grp["weight_decay"]) != 0.0:
            self._step_paged_param(p, g_host, grp, l_idx, g_idx, lr_scale=None, scale_val=1.0)
    def _install_resident_sib_hooks(self) -> None:
        g_idx = 0
        for grp in self.base_optimizer.param_groups:
            for l_idx, p in enumerate(grp["params"]):
                cur_g = g_idx
                g_idx += 1
                if p in self.host_weights or not p.requires_grad or not hasattr(p, "register_post_accumulate_grad_hook"):
                    continue
                def _res_hook(t: torch.Tensor, _p: nn.Parameter = p, _g: dict[str, Any] = grp, _li: int = l_idx, _gi: int = cur_g) -> None:
                    if t.grad is None or self._detached:
                        return
                    from .layer_pager_hooks import _is_inside_checkpoint_recompute
                    if _is_inside_checkpoint_recompute():
                        return
                    lr_r = _g["lr"]
                    lr_f = float(lr_r.item() if isinstance(lr_r, torch.Tensor) else lr_r)
                    if lr_f != 0.0 or float(_g["weight_decay"]) != 0.0:
                        self._step_resident_param(_p, _g, _li, _gi, lr_scale=None)
                    t.grad = None
                self._resident_hook_handles.append(p.register_post_accumulate_grad_hook(_res_hook))
    @classmethod
    def for_consumer_gpu(
        cls, model: nn.Module, *, vram_gb: float = 24.0, lr: float = 1e-5, weight_decay: float = 0.0,
        mode: str = "bf16_int8_kahan", emb_state_mode: str = "row_v_int8_m", pin_memory: bool = True,
        check_host_ram: bool = True, meminfo_path: str = "/proc/meminfo", **optimizer_kwargs: Any,
    ) -> LayerPagedZipSR:
        """Configure `LayerPagedZipSR` for a single consumer GPU VRAM budget (`16` / `24` GB)."""
        budget = float(vram_gb)
        if not math.isfinite(budget) or budget <= 0.0:
            raise ValueError(f"vram_gb must be finite and > 0, got {vram_gb}")
        if check_host_ram:
            _check_consumer_host_ram(model, mode, emb_state_mode, meminfo_path, optimizer_kwargs)
        prefetch_depth = int(optimizer_kwargs.pop("prefetch_depth", 1 if budget <= 12.0 else 2))
        auto_ckpt = bool(optimizer_kwargs.pop("auto_checkpoint", True))
        demote = bool(optimizer_kwargs.pop("demote_to_bf16", True))
        enable_hf_ckpt = bool(optimizer_kwargs.pop("enable_hf_checkpointing", auto_ckpt))
        emb_fp32 = bool(optimizer_kwargs.pop("emb_state_fp32", str(emb_state_mode).strip().lower() == "fp32"))
        layers = optimizer_kwargs.pop("layers", None)
        if auto_ckpt and enable_hf_ckpt and callable(ckpt_fn := getattr(model, "gradient_checkpointing_enable", None)):
            try:
                ckpt_fn(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                ckpt_fn()
        return cls(model, layers=layers, lr=lr, weight_decay=weight_decay, mode=mode, pin_memory=pin_memory, prefetch_depth=prefetch_depth, demote_to_bf16=demote, auto_checkpoint=auto_ckpt, emb_state_fp32=emb_fp32, emb_state_mode=emb_state_mode, **optimizer_kwargs)
    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.base_optimizer.param_groups
    @param_groups.setter
    def param_groups(self, value: list[dict[str, Any]]) -> None:
        self.base_optimizer.param_groups = value
    @property
    def defaults(self) -> dict[str, Any]:
        return self.base_optimizer.defaults
    @defaults.setter
    def defaults(self, value: dict[str, Any]) -> None:
        self.base_optimizer.defaults = value
    @property
    def state(self) -> defaultdict[torch.Tensor, Any]:
        return self.host_state
    @state.setter
    def state(self, value: defaultdict[torch.Tensor, Any]) -> None:
        self.host_state = value
    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Delegate `add_param_group` to `base_optimizer` while rejecting `capturable=True` (`RT021-05`)."""
        if bool(param_group.get("capturable", False)):
            raise ValueError("LayerPagedZipSR does not support capturable=True param groups.")
        self.base_optimizer.add_param_group(param_group)
        self._rebuild_param_slot_cache()
    def _get_copy_streams(self, device: torch.device) -> list[Any]:
        mod = get_device_module(device)
        idx = int(device.index if device.index is not None else mod.current_device())
        key = (device.type, idx)
        streams = self._copy_streams.get(key)
        if streams is None:
            streams = [create_device_stream(device) for _ in range(max(2, self.prefetch_depth))]
            self._copy_streams[key] = streams
        return streams
    def _sync_host_weight_pin(self, p: nn.Parameter, target_device: torch.device) -> torch.Tensor:
        hw = self.host_weights[p]
        is_accel = target_device.type in ("cuda", "xpu")
        need_dtype_sync = (
            (not self.demote_to_bf16) and p.is_floating_point() and hw.dtype != p.dtype
        )
        need_pin = (
            self.use_pin_memory
            and is_accel
            and not self._host_weight_pinned.get(p, False)
            and not hw.is_pinned()
        )
        if need_dtype_sync or need_pin:
            want_dt = p.dtype if need_dtype_sync else hw.dtype
            new_hw, new_raw = _allocate_aligned_host_tensor(
                hw,
                dtype=want_dt,
                pin_memory=(self.use_pin_memory and is_accel),
                target_device=(target_device if is_accel else None),
            )
            self.host_weights[p] = new_hw
            self._host_weight_raws[p] = new_raw
            self._host_weight_pinned[p] = bool(new_hw.is_pinned())
            set_host_weight(p, new_hw)
            if need_dtype_sync:
                self._bwd_weight_pin.clear()
            return new_hw
        return hw
    def _copy_hw_to_device_slot(self, hw: torch.Tensor, target_dev: torch.device, compute_dtype: torch.dtype, slot_hint: int) -> torch.Tensor:
        s_idx, h_slot, d_slot = self._slab_pool.acquire_slot(target_dev, self._slab_pool.estimate_packed_bytes([(hw.dtype, hw.shape)]), slot_idx=slot_hint, need_device=True, use_pin_memory=self.use_pin_memory)
        assert d_slot is not None
        h_used, d_used, d_v = _stage_hw_to_slab_pair(h_slot, d_slot, hw)
        mod, st_s = get_device_module(target_dev), self._get_copy_streams(target_dev)[s_idx % len(self._get_copy_streams(target_dev))]
        cur_s = mod.current_stream(target_dev)
        ev_alloc = create_device_event(target_dev, device_mod=mod)
        ev_alloc.record(cur_s)
        with mod.stream(st_s):
            st_s.wait_event(ev_alloc)
            d_used.copy_(h_used, non_blocking=h_slot.is_pinned)
            h_slot.event = create_device_event(target_dev, device_mod=mod)
            h_slot.event.record(st_s)
        cur_s.wait_event(h_slot.event)
        w_out = d_v.to(dtype=compute_dtype).clone() if compute_dtype != hw.dtype else d_v.clone()
        d_slot.event = create_device_event(target_dev, device_mod=mod)
        d_slot.event.record(cur_s)
        return w_out
    def _materialize_param_for_forward(self, layer_id: int, param: nn.Parameter, *, compute_dtype: torch.dtype, grad_enabled_outer: bool, slot_hint: int, is_recompute: bool = False) -> torch.Tensor:
        if is_recompute and (pm := self._bwd_weight_pin.get(layer_id)) is not None and param in pm and pm[param].dtype == compute_dtype:
            return pm[param]
        target_dev = param.device if param.device.type != "cpu" else self._orig_meta[param][0]
        hw = self._sync_host_weight_pin(param, target_dev)
        self.bytes_transferred_h2d += int(hw.numel() * hw.element_size())
        if target_dev.type not in ("cuda", "xpu"):
            w_out = hw.to(dtype=compute_dtype).clone() if compute_dtype != hw.dtype else hw.clone()
        else:
            w_out = self._copy_hw_to_device_slot(hw, target_dev, compute_dtype, slot_hint)
        if grad_enabled_outer and is_recompute:
            self._bwd_weight_pin.setdefault(layer_id, {})[param] = w_out
            self.max_pinned_layers_seen = max(self.max_pinned_layers_seen, len(self._bwd_weight_pin))
        return w_out
    def _stage_param_grad(self, param: nn.Parameter, grad: torch.Tensor) -> None:
        self._staged_grads.setdefault(param, []).append(
            grad.detach().to(device="cpu", dtype=torch.float32)
        )
    def _attach_layers(self, *args: Any, **kwargs: Any) -> Any:
        return _attach_layers_impl(self, *args, **kwargs)
    def _clear_transient_state(self, *, clear_pending: bool) -> None:
        self._ckpt_layers.clear()
        self._fwd_seen_layers.clear()
        self._active_fwd_tokens.clear()
        self._unckpt_fwd_layers.clear()
        self._bwd_weight_pin.clear()
        self._staged_grads.clear()
        if clear_pending:
            self._pending_grads.clear()
    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """Compute global L2 norm across live `p.grad` and staged host `_pending_grads`, clipping in-place."""
        mn = float(max_norm)
        grads: list[torch.Tensor] = []
        seen_ids: set[int] = set()
        for g in self.base_optimizer.param_groups:
            for p in g["params"]:
                pid = id(p)
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                if p in self._pending_grads:
                    grads.append(self._pending_grads[p])
                elif p.grad is not None:
                    grads.append(p.grad)
        if not grads:
            return torch.tensor(0.0, dtype=torch.float32)
        sq_sums = torch.stack([(t.detach().float().norm(2) ** 2).to(device="cpu") for t in grads])
        total_norm = torch.sqrt(sq_sums.sum())
        if bool(torch.isfinite(total_norm).item()) and float(total_norm.item()) > mn:
            coef = mn / (float(total_norm.item()) + 1e-6)
            for t in grads:
                t.mul_(coef)
        return total_norm
    def flush_async(self) -> None:
        self._slab_pool.flush_async()
    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)
        self._clear_transient_state(clear_pending=True)
    def _ensure_host_state(
        self,
        param_key: nn.Parameter,
        shape_ref: torch.Tensor,
        group: dict[str, Any],
    ) -> dict[str, Any]:
        host_st = self.host_state.get(param_key)
        if host_st is not None and (
            "step" in host_st
            or "exp_avg" in host_st
            or "m_q" in host_st
            or "expert_steps" in host_st
        ):
            return host_st
        p_local = _unwrap_local(shape_ref)
        use_fp32 = self.base_optimizer._should_use_fp32_state(p_local, group)
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        p_cpu_ref = (
            p_local if p_local.device.type == "cpu" else torch.empty_like(p_local, device="cpu")
        )
        raw_st = self.base_optimizer._init_param_state(
            p_cpu_ref, group, use_fp32_state=use_fp32, capturable=capturable
        )
        new_host = _state_dict_to_host(
            raw_st,
            use_pin_memory=self.use_pin_memory,
            target_device=param_key.device if param_key.device.type != "cpu" else None,
        )
        self.host_state[param_key] = new_host
        return new_host
    def _step_paged_param(self, *args: Any, **kwargs: Any) -> Any:
        return _step_paged_param_impl(self, *args, **kwargs)
    def _step_resident_param(
        self,
        p: nn.Parameter,
        group: dict[str, Any],
        local_idx: int,
        global_idx: int,
        *,
        lr_scale: torch.Tensor | None,
    ) -> None:
        """Step a non-paged resident param, staging CPU host state onto `p.device` when non-CPU."""
        host_st = self._ensure_host_state(p, p, group)
        if p.device.type == "cpu":
            self.base_optimizer.state[p] = host_st
            try:
                self.base_optimizer._step_one_param(
                    p,
                    group,
                    local_idx,
                    global_idx,
                    lr_scale=lr_scale,
                )
                self.host_state[p] = self.base_optimizer.state.pop(p)
            finally:
                self.base_optimizer.state.pop(p, None)
            return
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        dev_st = _state_dict_to_device(host_st, p.device, capturable=capturable)
        lr_sc_dev = lr_scale.to(device=p.device) if isinstance(lr_scale, torch.Tensor) else lr_scale
        self.base_optimizer.state[p] = dev_st
        try:
            self.base_optimizer._step_one_param(
                p,
                group,
                local_idx,
                global_idx,
                lr_scale=lr_sc_dev,
            )
            updated_st = self.base_optimizer.state.get(p, dev_st)
            self.host_state[p] = _state_dict_to_host(
                updated_st,
                use_pin_memory=self.use_pin_memory,
                existing=host_st,
                target_device=p.device,
            )
        finally:
            self.base_optimizer.state.pop(p, None)
            self.base_optimizer._mt_cache.clear()
    def _step_one_group_param(self, p: nn.Parameter, group: dict[str, Any], local_idx: int, global_idx: int, active: bool, lr_sc_t: torch.Tensor | None, scale_val: float) -> None:
        if p in self.host_weights:
            g_host = self._pending_grads.pop(p, None)
            self._staged_grads.pop(p, None)
            if g_host is not None and active:
                self._step_paged_param(p, g_host, group, local_idx, global_idx, lr_scale=lr_sc_t, scale_val=scale_val)
        elif p.grad is not None and active:
            self._step_resident_param(p, group, local_idx, global_idx, lr_scale=lr_sc_t)
    def _run_paged_step_groups(self, lr_sc_t: torch.Tensor | None, scale_val: float) -> None:
        with torch.no_grad():
            g_idx = 0
            for group in self.base_optimizer.param_groups:
                lr_raw = group["lr"]
                lr_f = float(lr_raw.item() if isinstance(lr_raw, torch.Tensor) else lr_raw) * scale_val
                active = scale_val != 0.0 and not (lr_f == 0.0 and float(group["weight_decay"]) == 0.0)
                for l_idx, p in enumerate(group["params"]):
                    self._step_one_group_param(p, group, l_idx, g_idx, active, lr_sc_t, scale_val)
                    g_idx += 1
    def step(self, closure: Callable[[], Any] | None = None, *, lr_scale: torch.Tensor | float | None = None) -> Any:
        """Apply deferred ZipSR updates on paged host slabs and resident parameters."""
        if self._detached:
            raise RuntimeError("LayerPagedZipSR has been closed/detached.")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        scale_val = 1.0 if lr_scale is None else float(lr_scale.item() if isinstance(lr_scale, torch.Tensor) else lr_scale)
        lr_sc_t = None if lr_scale is None else (lr_scale if isinstance(lr_scale, torch.Tensor) else torch.tensor(scale_val, dtype=torch.float32))
        self._run_paged_step_groups(lr_sc_t, scale_val)
        self._clear_transient_state(clear_pending=True)
        if (plugins := getattr(self.base_optimizer, "_plugins", None)):
            self.base_optimizer._global_step = int(getattr(self.base_optimizer, "_global_step", 0)) + 1
            step_ctx = StepContext(step=int(self.base_optimizer._global_step), loss=float(loss) if isinstance(loss, (int, float)) else None)
            for plugin in list(plugins.values()):
                plugin.on_step_post(self, step_ctx)
        return loss
    def state_dict(self) -> dict[str, Any]:
        """Return full optimizer state dict sourced from `self.host_state`."""
        self.flush_async()
        saved = self.base_optimizer.state
        self.base_optimizer.state = self.host_state
        try:
            sd = self.base_optimizer.state_dict()
        finally:
            self.base_optimizer.state = saved
        return sd
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state dict back into host memory (clearing transient caches)."""
        self.flush_async()
        self._clear_transient_state(clear_pending=True)
        self.base_optimizer.load_state_dict(state_dict, _map_device=torch.device("cpu"))
        self.host_state.clear()
        for p, st in list(self.base_optimizer.state.items()):
            dev = p.device
            self.host_state[p] = _state_dict_to_host(
                st,
                use_pin_memory=self.use_pin_memory,
                target_device=(dev if dev.type != "cpu" else None),
            )
        self.base_optimizer.state.clear()
        self.base_optimizer._mt_cache.clear()
    def detach_layer_hooks(self) -> None:
        """Restore live full-shape tensors safely (CPU fallback on VRAM pressure) and unwrap hooks."""
        if self._detached:
            return
        self._detached = True
        try:
            self.flush_async()
        finally:
            try:
                self._unwrap_and_restore_records()
            finally:
                for p in list(self.host_weights.keys()):
                    clear_layer_pager(p, expected=self)
                self._layer_records.clear()
                self.host_weights.clear()
                self._host_weight_raws.clear()
                self._host_weight_pinned.clear()
                self._orig_meta.clear()
                self._param_slot_cache.clear()
                self._clear_transient_state(clear_pending=True)
                self._slab_pool.close()
                self.base_optimizer._mt_cache.clear()
                clear_layer_pager(self.model, expected=self)
    def _unwrap_and_restore_records(self) -> None:
        for h in self._resident_hook_handles:
            h.remove()
        self._resident_hook_handles.clear()
        for rec in reversed(self._layer_records):
            rec.module.forward = rec.orig_forward
            if rec.orig_hf_gc_flag is not None:
                setattr(rec.module, "gradient_checkpointing", rec.orig_hf_gc_flag)  # noqa: B010
            if rec.has_orig_hf_gc_func:
                setattr(rec.module, "_gradient_checkpointing_func", rec.orig_hf_gc_func)  # noqa: B010
            for h in (rec.sd_hook_handle, rec.ld_hook_handle, rec.ld_post_hook_handle, *rec.grad_hook_handles):
                if h is not None:
                    h.remove()
        for p, hw in list(self.host_weights.items()):
            _restore_paged_param_data(p, hw)
    def close(self) -> None:
        """Idempotently detach hooks, restore weights, and release pinned/device slab pools."""
        self.detach_layer_hooks()
    def __enter__(self) -> LayerPagedZipSR:
        return self
    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()
    def _resident_param_bytes(self) -> tuple[int, int]:
        uniq_ps = list({id(p): p for _n, p in self.model.named_parameters(remove_duplicate=False)}.values())
        return (
            sum(int(p.numel() * p.element_size()) for p in uniq_ps if p.device.type == "cpu"),
            int(self._slab_pool.device_bytes()) + sum(int(p.numel() * p.element_size()) for p in uniq_ps if p.device.type != "cpu"),
        )
    def report_host_vs_device_bytes(self) -> dict[str, Any]:
        """Return honest host vs device memory accounting across all paged and resident parameters."""
        host_w_b = sum(int(hw.numel() * hw.element_size()) for hw in self.host_weights.values())
        num_paged = sum(int(hw.numel()) for hw in self.host_weights.values())
        host_st_b, paged_st_b = _compute_host_state_bytes(self.host_state, self.host_weights)
        cpu_res_b, dev_res_b = self._resident_param_bytes()
        slab_h_b = int(self._slab_pool.host_bytes())
        return {
            "host_weight_bytes": int(host_w_b), "host_state_bytes": int(host_st_b),
            "slab_host_bytes": slab_h_b, "host_total_bytes": int(host_w_b + host_st_b + slab_h_b),
            "cpu_resident_param_bytes": cpu_res_b, "device_resident_bytes": dev_res_b,
            "total_host_bpp": float(host_w_b + paged_st_b) / float(max(num_paged, 1)),
            "megatrain_fp32_equiv_bytes": int(num_paged * 12),
            "host_compression_ratio": float(num_paged * 12) / float(max(host_w_b + paged_st_b, 1)),
            "num_paged_layers": len(self._layer_records), "num_paged_params": int(num_paged),
            "states_initialized": bool(len(self.host_state) > 0),
        }
