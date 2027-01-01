# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Drop-in Muon + `ZipSRAdamW` auxiliary optimizer wrapper."""
from __future__ import annotations
import copy
import math
import warnings
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Sequence
from typing import Any, Literal
import torch
import torch.nn as nn
from torch.optim import Optimizer
from ..core.grad_source import clear_main_grads, resolve_param_grad, validate_use_main_grad
from ..core.moe_lazy_decay import validate_muon_lazy_mode
from ..core.primitives import (
    DELTA_MODE_SIGNED_ULP_MOD16,
    derive_hsdp_sr_seed,
    extract_dtensor_shard_coord,
    is_xla_device,
)
from ..core.primitives import unwrap_local as _unwrap_local
from ..core.runtime_hooks import get_param_name
from ..grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
)
from ..kernels.epilogue_delta_ema import DELTA_MODE_MONO_TRIT_1ULP, DeltaBuffers
from ..runtime.memory_bounds import probe_groups_total_vram_bytes, resolve_max_ortho_bucket_bytes
from .muon_int8_triton import (
    MUON_INT8_BLOCK_SIZE,
    _muon_bf16_sr_writeback_ref,
    _muon_int8_prepare_ref,
    launch_muon_bf16_sr_writeback,
    launch_muon_int8_prepare,
    register_muon_cpu_refs,
)
from ..optim import ZipSRAdamW
from ..quant import DEFAULT_PHILOX_ROUNDS
from .muon_ops import (
    _VALID_MUON_ADJUST_LR_MODES as _VALID_MUON_ADJUST_LR_MODES,
    _VALID_MUON_MOMENTUM_MODES as _VALID_MUON_MOMENTUM_MODES,
    _VALID_MUON_ORTHO_PRECONDS as _VALID_MUON_ORTHO_PRECONDS,
    _VALID_MUON_SCALE_DTYPES as _VALID_MUON_SCALE_DTYPES,
    _VALID_MUON_WEIGHT_MODES as _VALID_MUON_WEIGHT_MODES,
    _all_gather_and_ortho as _all_gather_and_ortho,
    _init_muon_moe3d_lazy_entry,
    _is_hard_muon_excluded_name,
    _is_muon_excluded_name as _is_muon_excluded_name,
    _MuonLiveStateDict as _MuonLiveStateDict,
    _resolve_rms_matched_eff_lr,
    _validate_muon_init_modes,
    _wrap_row_state_dtensor as _wrap_row_state_dtensor,
    convert_loaded_muon_entry,
    flush_muon_moe3d_lazy_entry,
    newton_schulz_5 as newton_schulz_5,
    split_muon_and_zipsr_param_groups as split_muon_and_zipsr_param_groups,
    step_muon_moe3d_lazy_inactive_wd,
)
from .muon_asm import AsmNormState, build_asm_meta, validate_asm_meta
from .muon_damped_4bit import MuonDamped4BitState
from .muon_ortho import (
    alloc_chunk_prepare_buf, apply_normuon_post_ortho_local,
    build_ortho_spec_buckets, ortho_batch_polar_express, prepare_muon_bucket_entry,
    probe_groups_free_vram_bytes, resolve_effective_ortho_batch, validate_muon_ortho_steps,
    wrap_normuon_v_dtensor,
)
from .muon_graph_ops import (
    cast_muon_groups_bf16 as _cast_muon_groups_bf16,
    clone_state_dict_entry as _clone_state_dict_entry,
    remap_groups_with_ids as _remap_groups_with_ids,
)
def _build_group_id_to_param(live_groups: list[dict[str, Any]], saved_groups: list[dict[str, Any]], load_hparams: bool, label: str) -> dict[Any, nn.Parameter]:
    if len(saved_groups) != len(live_groups):
        raise ValueError(f"Loaded {label} state_dict has {len(saved_groups)} groups, expected {len(live_groups)}")
    id_map: dict[Any, nn.Parameter] = {}
    for g_live, g_saved in zip(live_groups, saved_groups, strict=True):
        if len(g_live["params"]) != len(g_saved["params"]):
            raise ValueError(f"{label} param_group size mismatch during load_state_dict.")
        for p_live, pid_saved in zip(g_live["params"], g_saved["params"], strict=True):
            id_map[pid_saved] = p_live
        if load_hparams:
            for k, v in g_saved.items():
                if k != "params":
                    g_live[k] = copy.deepcopy(v)
    return id_map
# Register Layer-5 CPU reference callbacks on import (zero kernels -> integrations AST edges).
register_muon_cpu_refs(_muon_int8_prepare_ref, _muon_bf16_sr_writeback_ref)
class MuonWithZipSRAux(Optimizer):
    """Unified optimizer routing hidden 2D matrices to Muon and auxiliary params to `ZipS..."""
    def __init__(
        self, model: nn.Module, *, muon_lr: float = 0.02, aux_lr: float = 3e-4,
        weight_decay: float = 0.1, aux_weight_decay: float | None = None,
        betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8,
        momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5, adjust_lr: bool = True,
        muon_momentum_mode: Literal["fp32", "int8_block128"] = "fp32",
        muon_weight_mode: Literal["fp32", "bf16_sr"] = "fp32",
        muon_scale_dtype: Literal["fp32", "e8m0"] = "fp32",
        muon_adjust_lr_mode: Literal["match_shape", "moonlight", "none", "rms_matched"] | None = None,
        global_seed: int = 0, philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
        promote_embeddings: bool = True, promote_norms: bool = True, promote_dtypes: bool = True,
        exempt_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
        emb_state_fp32: bool = False, cautious_2d_only: bool = True, mode: str = "bf16_sr_noeco",
        use_triton: bool = True, use_cautious: bool = True, muon_optimizer: Any | None = None,
        muon_optimizer_factory: Callable[[list[dict[str, Any]]], Any] | None = None,
        aux_kwargs: dict[str, Any] | None = None,
        ortho_method: Literal["ns5", "polar_express"] = "ns5",
        polar_express_variant: Literal["nanochat_prebaked_1p02", "paper_v5_1p01_unbuffered_last", "smooth_knee_8bit_1p02", "smooth_knee_6bit_1p02"] = "nanochat_prebaked_1p02",
        use_normuon: bool = False, normuon_beta2: float = 0.95, normuon_eps: float = 1e-10,
        normuon_dtype: Literal["float32", "bfloat16"] = "float32", cwd_2d_only: bool = False,
        ortho_work_dtype: Literal["bfloat16", "float32"] = "bfloat16",
        max_ortho_bucket_bytes: int | Literal["auto"] = "auto",
        max_ortho_batch: int = 16,
        ortho_precond: Literal["none", "aurora_diag"] = "none",
    ) -> None:
        eff_ortho_dt, eff_adj = _validate_muon_init_modes(ortho_method, polar_express_variant, normuon_dtype, normuon_beta2, normuon_eps, ortho_work_dtype, muon_momentum_mode, muon_weight_mode, muon_scale_dtype, adjust_lr, muon_adjust_lr_mode, ortho_precond)
        validate_muon_ortho_steps(ortho_method, polar_express_variant, ns_steps)
        muon_groups, aux_groups, emb_ids, norm_ids = split_muon_and_zipsr_param_groups(
            model, muon_lr=muon_lr, aux_lr=aux_lr, weight_decay=weight_decay, aux_weight_decay=aux_weight_decay,
            betas=betas, eps=eps, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
            promote_embeddings=promote_embeddings, promote_norms=promote_norms, promote_dtypes=promote_dtypes, exempt_patterns=exempt_patterns,
        )
        if muon_weight_mode == "bf16_sr" and promote_dtypes:
            _cast_muon_groups_bf16(muon_groups)
        self.emb_param_ids, self.norm_param_ids, self.adjust_lr = emb_ids, norm_ids, (eff_adj != "none")
        self.muon_momentum_mode, self.muon_weight_mode = str(muon_momentum_mode), str(muon_weight_mode)
        self.muon_scale_dtype, self.muon_adjust_lr_mode = str(muon_scale_dtype), eff_adj
        self.ortho_method, self.polar_express_variant = str(ortho_method), str(polar_express_variant)
        self.use_normuon, self.normuon_beta2, self.normuon_eps = bool(use_normuon), float(normuon_beta2), float(normuon_eps)
        self.normuon_dtype = torch.float32 if normuon_dtype == "float32" else torch.bfloat16
        self.normuon_dtype_name, self.cwd_2d_only, self.ortho_work_dtype = str(normuon_dtype), bool(cwd_2d_only), eff_ortho_dt
        self._max_ortho_bucket_req = max_ortho_bucket_bytes
        self.max_ortho_bucket_bytes = resolve_max_ortho_bucket_bytes(max_ortho_bucket_bytes, total_vram_bytes=probe_groups_total_vram_bytes(muon_groups), free_vram_bytes=probe_groups_free_vram_bytes(muon_groups))
        self.max_ortho_batch = int(max_ortho_batch)
        self._step_free_vram_bytes: int | float | None = None
        self.ortho_precond = str(ortho_precond)
        self.lazy_expert_step = False
        self.lazy_muon_mode = "inactive_wd_only"
        self._lazy_moe3d_entries: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}
        self._delta_attachments: dict[int, tuple[DeltaBuffers, int]] = {}
        self._asm = AsmNormState()
        self._r12 = MuonDamped4BitState(use_normuon=self.use_normuon)
        self._global_seed, self._philox_rounds = int(global_seed), int(philox_rounds)
        self._aux_lr, self._aux_wd = float(aux_lr), float(weight_decay if aux_weight_decay is None else aux_weight_decay)
        self._betas, self._eps, self._mode = (float(betas[0]), float(betas[1])), float(eps), mode
        self._use_cautious, self._cautious_2d_only, self._emb_state_fp32 = bool(use_cautious), bool(cautious_2d_only), bool(emb_state_fp32)
        self._use_triton, self._promote_dtypes, self._exempt_patterns = bool(use_triton), bool(promote_dtypes), tuple(exempt_patterns)
        self._extra_aux_kwargs = dict(aux_kwargs or {})
        raw_free_grad = self._extra_aux_kwargs.pop("free_grad_in_step", False)
        if not isinstance(raw_free_grad, bool):
            raise TypeError(f"free_grad_in_step must be bool, got {type(raw_free_grad).__name__}")
        self.free_grad_in_step, self.use_main_grad = raw_free_grad, validate_use_main_grad(self._extra_aux_kwargs.get("use_main_grad", False))
        self.muon_state: dict[torch.Tensor, dict[str, Any]] = {}
        self.external_muon: Any | None = muon_optimizer if muon_optimizer is not None else (muon_optimizer_factory(muon_groups) if muon_optimizer_factory is not None else None)
        self._state_override: defaultdict[torch.Tensor, Any] | None = None
        self._live_state = _MuonLiveStateDict(self)
        self._muon_groups = list(getattr(self.external_muon, "param_groups", [])) if self.external_muon is not None else muon_groups
        for g in self._muon_groups if self.external_muon is not None else ():
            g.setdefault("is_muon", True)
        self.aux_optimizer: ZipSRAdamW | None = self._make_aux_optimizer(aux_groups, self._aux_lr, self._betas, self._eps, self._aux_wd) if aux_groups else None
        for g in (self.aux_optimizer.param_groups if self.aux_optimizer is not None else ()):
            g["is_muon"] = False
        self.defaults = {"lr": float(muon_lr), "aux_lr": self._aux_lr, "weight_decay": float(weight_decay), "momentum": float(momentum), "nesterov": bool(nesterov), "ns_steps": int(ns_steps)}
        self.param_groups = self._muon_groups + (self.aux_optimizer.param_groups if self.aux_optimizer is not None else [])
        self._optimizer_step_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_step_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._hook_for_profile = None
        self._patch_step_function()
    def _make_aux_optimizer(self, groups: list[dict[str, Any]], lr: float, betas: tuple[float, float], eps: float, wd: float) -> ZipSRAdamW:
        aux_kw = dict(self._extra_aux_kwargs)
        aux_kw.setdefault("use_main_grad", self.use_main_grad)
        return ZipSRAdamW(
            groups, lr=lr, betas=betas, eps=eps, weight_decay=wd, mode=self._mode,
            use_cautious=self._use_cautious, cautious_2d_only=self._cautious_2d_only,
            emb_state_fp32=self._emb_state_fp32, use_triton=self._use_triton, **aux_kw,
        )
    @property
    def state(self) -> defaultdict[torch.Tensor, Any]:
        if self._state_override is not None:
            return self._state_override
        return self._live_state
    @state.setter
    def state(self, value: defaultdict[torch.Tensor, Any]) -> None:
        self._state_override = value
    def _sync_param_groups(self) -> None:
        if self.external_muon is not None:
            self._muon_groups = list(getattr(self.external_muon, "param_groups", self._muon_groups))
        aux_pgs = self.aux_optimizer.param_groups if self.aux_optimizer is not None else []
        self.param_groups = self._muon_groups + aux_pgs
    def _should_route_muon(self, pg: dict[str, Any], ps_list: list[torch.Tensor], had_names: bool) -> bool:
        explicit = pg.get("is_muon")
        if explicit is not None:
            if explicit and any(not (p.is_floating_point() and _unwrap_local(p).ndim == 2) for p in ps_list):
                raise ValueError("add_param_group(is_muon=True) requires floating 2D tensors")
            return bool(explicit)
        if not had_names:
            warnings.warn("MuonWithZipSRAux.add_param_group received is_muon=None without param_names; explicitly pass is_muon or param_names to guarantee safe routing.", UserWarning, stacklevel=3)
        names = pg.get("param_names") or [get_param_name(p, pg) for p in ps_list]
        return all(p.is_floating_point() and _unwrap_local(p).ndim == 2 and not _is_hard_muon_excluded_name(str(n), p) and not _is_muon_excluded_name(str(n), self._exempt_patterns) for p, n in zip(ps_list, names, strict=True))
    def add_param_group(self, param_group: dict[str, Any]) -> None:
        pg = dict(param_group)
        raw_ps = pg.get("params", ())
        ps_list = [raw_ps] if isinstance(raw_ps, torch.Tensor) else list(raw_ps)
        if not ps_list:
            raise ValueError("add_param_group received empty 'params'.")
        pg["params"] = ps_list
        had_names = pg.get("param_names") is not None
        if not had_names and any("param_names" in g for g in self.param_groups):
            pg["param_names"] = [get_param_name(p, pg) for p in ps_list]
        if self._should_route_muon(pg, ps_list, had_names):
            if self.muon_weight_mode == "bf16_sr" and self._promote_dtypes:
                _cast_muon_groups_bf16([pg])
            pg["is_muon"] = True
            for k in ("lr", "weight_decay", "momentum", "nesterov", "ns_steps"):
                pg.setdefault(k, self.defaults[k])
            validate_muon_ortho_steps(self.ortho_method, self.polar_express_variant, pg["ns_steps"])
            if self.external_muon is not None:
                self.external_muon.add_param_group(pg)
            else:
                self._muon_groups.append(pg)
        else:
            pg["is_muon"] = False
            pg.setdefault("lr", self._aux_lr)
            pg.setdefault("betas", self._betas)
            pg.setdefault("eps", self._eps)
            pg.setdefault("weight_decay", self._aux_wd)
            if self.aux_optimizer is None:
                self.aux_optimizer = self._make_aux_optimizer([pg], float(pg["lr"]), tuple(pg["betas"]), float(pg["eps"]), float(pg["weight_decay"]))
            else:
                self.aux_optimizer.add_param_group(pg)
        self._sync_param_groups()
        if self._asm.cfg is not None:
            self._asm.reset_buffers()
    def _zero_builtin_muon_grads(self, set_to_none: bool) -> None:
        for g in self._muon_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.external_muon is not None:
            self.external_muon.zero_grad(set_to_none=set_to_none)
        elif self.use_main_grad:
            clear_main_grads(self._muon_groups, set_to_none=set_to_none)
        else:
            self._zero_builtin_muon_grads(set_to_none)
        if self.aux_optimizer is not None:
            self.aux_optimizer.zero_grad(set_to_none=set_to_none)
    def _resolve_sr_seed_and_step(self, p: torch.Tensor, p_loc: torch.Tensor, p_name: str, step_num: int) -> tuple[int, int | torch.Tensor]:
        coords = extract_dtensor_shard_coord(p)
        if is_xla_device(p_loc.device):
            st = self.muon_state.setdefault(p, {})
            step_t = st.get("xla_sr_step")
            if not isinstance(step_t, torch.Tensor):
                step_t = torch.zeros((), dtype=torch.float32, device=p_loc.device)
                st["xla_sr_step"] = step_t
            step_t.add_(1.0)
            st["step"] = step_t
            return derive_hsdp_sr_seed(self._global_seed, 0, p_name, coords), step_t
        return derive_hsdp_sr_seed(self._global_seed, step_num, p_name, coords), step_num
    def _compute_eff_lr(self, lr: float, rows: int, cols: int) -> float:
        if self.muon_adjust_lr_mode == "match_shape":
            return lr * math.sqrt(max(1.0, float(rows) / float(max(1, cols))))
        if self.muon_adjust_lr_mode == "moonlight":
            return lr * 0.2 * math.sqrt(float(max(rows, cols)))
        # "rms_matched" resolves post-ortho using global rms(full_o); placeholder lr here.
        return lr
    def attach_delta_buffers(
        self,
        param_to_bufs: dict[torch.Tensor, DeltaBuffers],
        *,
        delta_mode: int = DELTA_MODE_SIGNED_ULP_MOD16,
    ) -> None:
        """Attach `EPILOGUE=4` delta buffers (defaults to ZDR2 mode 3, safe for non-128 shapes)."""
        dm = int(delta_mode)
        for p, bufs in param_to_bufs.items():
            loc = _unwrap_local(p)
            if dm == DELTA_MODE_MONO_TRIT_1ULP and (int(loc.numel()) % MUON_INT8_BLOCK_SIZE) != 0:
                raise ValueError(
                    f"ZDR1 (mode 2) requires numel % 128 == 0, got shape {tuple(loc.shape)}; "
                    f"use default ZDR2 (mode {DELTA_MODE_SIGNED_ULP_MOD16})."
                )
            self._delta_attachments[id(p)] = (bufs, dm)
    def configure_asm(
        self, mode: str = "asm_const", *, theta_peak: Any = None, decay_power: float = 0.0,
        t_pivot: int = 1, sub_ulp_stride: int = 0, lr_peak: Any = None,
        asm_critical_clamp: bool = True, asm_critical_safety: float = 0.85,
        asm_zero_wd_policy: str = "warn_passthrough",
    ) -> None:
        """Enable/disable Track D fused-norm ASM (0-Diff PUBLIC_ABI.json patch track)."""
        self._asm.configure(self, mode, theta_peak=theta_peak, decay_power=decay_power, t_pivot=t_pivot, sub_ulp_stride=sub_ulp_stride, lr_peak=lr_peak, asm_critical_clamp=asm_critical_clamp, asm_critical_safety=asm_critical_safety, asm_zero_wd_policy=asm_zero_wd_policy)
    def configure_normuon_mode(
        self, mode: str = "bi_post", *, beta2: float | None = None, rel_floor: float = 0.01, max_gain: float = 4.0, dtype: str | None = None,
    ) -> None:
        """Configure bidirectional NorMuon / clamped Muon^2-F whitening (0-Diff PUBLIC_ABI.json)."""
        self._r12.configure_normuon(self, mode, beta2=beta2, rel_floor=rel_floor, max_gain=max_gain, dtype=dtype)
    def configure_damped_4bit(self, enabled: bool = True, *, scale_dtype: str = "e8m0", c_lambda: float = 1.5, damped_solver: str = "xaug_bf16", allow_experimental_4bit_ema: bool = False) -> None:
        """Enable/disable experimental 4-bit block-128 momentum EMA (fail-closed by default)."""
        self._r12.configure_damped_4bit(self, enabled, scale_dtype=scale_dtype, c_lambda=c_lambda, damped_solver=damped_solver, allow_experimental_4bit_ema=allow_experimental_4bit_ema)
    def invalidate_asm_norm_cache(self, params: Sequence[torch.Tensor] | None = None) -> None:
        self._asm.invalidate(params)
    def _sync_asm_w_sq_all_reduce(self) -> None:
        self._asm.sync_all_reduce()
    def _build_muon_meta(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "muon_momentum_mode": self.muon_momentum_mode,
            "muon_weight_mode": self.muon_weight_mode,
            "muon_scale_dtype": self.muon_scale_dtype,
            "muon_block_size": MUON_INT8_BLOCK_SIZE,
        }
        if self.ortho_method != "ns5" or self.use_normuon or self.cwd_2d_only:
            meta["ortho_method"] = self.ortho_method
            meta["polar_express_variant"] = self.polar_express_variant
            meta["use_normuon"] = self.use_normuon
            meta["cwd_2d_only"] = self.cwd_2d_only
        if self.ortho_precond != "none":
            meta["ortho_precond"] = self.ortho_precond
        meta.update(build_asm_meta(self._asm.cfg))
        meta.update(self._r12.build_meta())
        return meta
    def _validate_muon_meta(self, meta: Any) -> None:
        if not isinstance(meta, dict):
            raise ValueError(f"zipsr_muon_meta must be a dict, got {type(meta).__name__}")
        # Backwards-compat for historical v0.2.8.8 checkpoints lacking v0.2.9 fields.
        filled = dict(meta)
        filled.setdefault("ortho_method", "ns5")
        filled.setdefault("polar_express_variant", "nanochat_prebaked_1p02")
        filled.setdefault("use_normuon", False)
        filled.setdefault("cwd_2d_only", False)
        filled.setdefault("ortho_precond", "none")
        expected = {
            "muon_momentum_mode": self.muon_momentum_mode,
            "muon_weight_mode": self.muon_weight_mode,
            "muon_scale_dtype": self.muon_scale_dtype,
            "muon_block_size": MUON_INT8_BLOCK_SIZE,
            "ortho_method": self.ortho_method,
            "polar_express_variant": self.polar_express_variant,
            "use_normuon": self.use_normuon,
            "cwd_2d_only": self.cwd_2d_only,
            "ortho_precond": self.ortho_precond,
        }
        for k, exp_v in expected.items():
            if k not in filled or filled[k] != exp_v:
                raise ValueError(
                    f"Checkpoint zipsr_muon_meta mismatch on {k!r}: "
                    f"checkpoint={filled.get(k)!r} vs optimizer={exp_v!r}"
                )
        validate_asm_meta(self._asm.cfg, meta)
        self._r12.validate_meta(meta)
    def _ortho_and_normuon(self, entries: list[Any], *, prestacked_x: torch.Tensor | None = None, free_vram_bytes: int | float | None = None) -> list[Any]:
        """Run 3D batched Polar Express (global-shape buckets) or NS-5, then post-ortho NorMuon."""
        if not entries:
            return []
        eff_free = self._step_free_vram_bytes if free_vram_bytes is None else free_vram_bytes
        eff_lim = resolve_max_ortho_bucket_bytes(self._max_ortho_bucket_req, free_vram_bytes=eff_free) if eff_free is not None else self.max_ortho_bucket_bytes
        rms_out: dict[int, float] | None = {} if self.muon_adjust_lr_mode == "rms_matched" else None
        pe_map = self._r12.run_damped_ortho(self, entries, rms_out)
        if pe_map is None and self.ortho_method == "polar_express":
            pe_map = ortho_batch_polar_express([(e[2], e[4]) for e in entries], variant=self.polar_express_variant, steps=int(entries[0][0].get("ns_steps", 5)), work_dtype=self.ortho_work_dtype, use_normuon=self.use_normuon, max_bucket_bytes=self._max_ortho_bucket_req, max_batch=resolve_effective_ortho_batch(self._max_ortho_bucket_req, self.max_ortho_batch, eff_lim), ortho_precond=self.ortho_precond, rms_out=rms_out, prestacked_x=prestacked_x, free_vram_bytes=eff_free)  # fmt: skip
        out = self._r12.apply_post_ortho(self, [self._finish_ortho_entry(e, pe_map, rms_out) for e in entries])
        self._asm.update_eff_lr(out)
        return out
    def _finish_ortho_entry(self, entry: Any, pe_map: dict[int, Any] | None, rms_out: dict[int, float] | None = None) -> Any:
        p = entry[2]
        o_t, vm = pe_map[id(p)] if pe_map is not None else (_all_gather_and_ortho(entry[4], p, int(entry[0].get("ns_steps", 5)), ortho_precond=self.ortho_precond, rms_out=rms_out), None)  # fmt: skip
        if self.use_normuon:
            o_t, v_new = apply_normuon_post_ortho_local(o_t, self.muon_state[p].get("normuon_v"), beta2=self.normuon_beta2, eps=self.normuon_eps, v_dtype=self.normuon_dtype, v_mean_override=vm)  # fmt: skip
            self.muon_state[p]["normuon_v"] = wrap_normuon_v_dtensor(v_new, p)
        eff_lr = entry[8]
        if self.muon_adjust_lr_mode == "rms_matched":
            # Moonlight (arXiv:2502.16982v1 Sec 2.2) bounded RMS-matched LR; decoupled WD stays 1 - lr*wd.
            pre_rms = 1.0 if hasattr(p, "device_mesh") else float(entry[4].to(torch.float32).square().mean().sqrt().item())
            rms_v = 0.0 if pre_rms <= 1e-8 else (rms_out[id(p)] if (rms_out is not None and id(p) in rms_out) else float(o_t.to(torch.float32).square().mean().sqrt().item()))
            eff_lr = _resolve_rms_matched_eff_lr(float(entry[6]), int(p.shape[0]), int(p.shape[1]), rms_v)
        return (*entry[:4], o_t, entry[5], entry[6], entry[7], eff_lr)
    def _writeback_entry(
        self, g: dict[str, Any], idx: int, p: torch.Tensor, p_loc: torch.Tensor,
        ortho: torch.Tensor, step_num: int, lr: float, wd: float, eff_lr: float,
    ) -> None:
        if self._asm.cfg is not None and lr == 0.0 and id(p) in self._asm.slot_map:
            return
        if self.muon_weight_mode == "bf16_sr":
            names = g.get("param_names")
            p_name = str(names[idx]) if isinstance(names, list) and idx < len(names) else (get_param_name(p, g) or f"muon_{idx}")
            base_seed, sc_arg = self._resolve_sr_seed_and_step(p, p_loc, p_name, step_num)
            att = self._delta_attachments.get(id(p))
            launch_muon_bf16_sr_writeback(
                p_loc, ortho, lr=lr, eff_lr=eff_lr, weight_decay=wd, base_seed=base_seed,
                step_counter=sc_arg, philox_rounds=self._philox_rounds, use_triton=self._use_triton,
                epilogue=4 if att is not None else 0, delta_mode=att[1] if att is not None else 0,
                delta_buffers=att[0] if att is not None else None, use_cwd=self.cwd_2d_only,
                **self._asm.wb_kwargs(p),
            )
        elif not self._asm.write_fp32(p, p_loc, ortho, lr, wd, self.cwd_2d_only):
            if wd != 0.0:
                eff_d = torch.where((p_loc.to(torch.float32) * ortho.to(torch.float32)) > 0.0, 1.0 - lr * wd, 1.0) if self.cwd_2d_only else (1.0 - lr * wd)
                p_loc.copy_((p_loc.to(torch.float32) * eff_d).to(dtype=p_loc.dtype)) if self.cwd_2d_only else p_loc.mul_(1.0 - lr * wd)
            if eff_lr != 0.0:
                p_loc.add_(ortho.to(dtype=p_loc.dtype), alpha=-eff_lr)
        self._asm.record_version(p, p_loc)
    def _alloc_int8_state(self, p: torch.Tensor, g_loc: torch.Tensor) -> dict[str, Any]:
        rows, cols = g_loc.shape
        n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
        s_dt, s_fill = (torch.uint8, 127) if self.muon_scale_dtype == "e8m0" else (torch.float32, 1.0)
        st = {
            "step": 0,
            "m_q": _wrap_row_state_dtensor(torch.zeros((rows, cols), dtype=torch.int8, device=g_loc.device), p, is_scale=False),
            "m_scale": _wrap_row_state_dtensor(torch.full((rows, n_blk), s_fill, dtype=s_dt, device=g_loc.device), p, is_scale=True),
        }
        self.muon_state[p] = st
        return st
    def _prepare_int8_momentum(self, p: torch.Tensor, g_loc: torch.Tensor, mom: float, nesterov: bool, *, out_buf: torch.Tensor | None = None) -> tuple[torch.Tensor, int]:
        st = self.muon_state.get(p) or self._alloc_int8_state(p, g_loc)
        if is_xla_device(g_loc.device):
            is_first = not bool(st.get("_xla_inited", False))
            st["_xla_inited"], step_num = True, (1 if is_first else 2)
        else:
            step_num = int(st["step"]) + 1
            st["step"], is_first = step_num, (step_num == 1)
        upd_in = torch.empty(g_loc.shape, dtype=torch.bfloat16, device=g_loc.device) if out_buf is None else out_buf
        launch_muon_int8_prepare(g_loc, _unwrap_local(st["m_q"]), _unwrap_local(st["m_scale"]), upd_in, beta=mom, nesterov=nesterov, is_first=is_first, scale_dtype=self.muon_scale_dtype, use_triton=self._use_triton)
        return upd_in, step_num
    def _prepare_fp32_momentum(self, p: torch.Tensor, g_loc: torch.Tensor, mom: float, nesterov: bool) -> tuple[torch.Tensor, int]:
        st = self.muon_state.get(p)
        if st is None:
            st = {"momentum_buffer": _wrap_row_state_dtensor(torch.zeros_like(g_loc, dtype=torch.float32), p, is_scale=False)}
            self.muon_state[p] = st
        buf = _unwrap_local(st["momentum_buffer"])
        g_f32 = g_loc.to(dtype=torch.float32)
        buf.lerp_(g_f32, 1.0 - mom)
        upd_in = g_f32.lerp(buf, mom) if nesterov else buf
        if is_xla_device(g_loc.device):
            is_first = not bool(st.get("_xla_inited", False))
            st["_xla_inited"], step_num = True, (1 if is_first else 2)
        else:
            step_num = int(st.get("step", 0)) + 1
            if self.muon_weight_mode == "bf16_sr":
                st["step"] = step_num
        return upd_in, step_num
    def _step_muon_bucket(self, chunk: list[tuple[Any, ...]]) -> None:
        buf_x = alloc_chunk_prepare_buf(self, chunk)
        prepared = [item for i, spec in enumerate(chunk) if (item := prepare_muon_bucket_entry(self, spec, out_buf=None if buf_x is None else buf_x[i])) is not None]
        if not prepared:
            return
        pre_x = buf_x if (buf_x is not None and len(prepared) == len(chunk)) else None
        ortho_out = self._ortho_and_normuon(prepared, prestacked_x=pre_x, free_vram_bytes=self._step_free_vram_bytes)
        del prepared, pre_x, buf_x
        self._asm.zero_written_slots(ortho_out)
        for item in ortho_out:
            self._writeback_entry(*item)
        del ortho_out
    def _step_builtin_muon(self) -> None:
        active_specs: list[tuple[Any, ...]] = []
        for g in self._muon_groups:
            lr, wd = float(g["lr"]), float(g.get("weight_decay", 0.0))
            mom, nesterov = float(g.get("momentum", 0.95)), bool(g.get("nesterov", True))
            active_specs.extend((g, idx, p, _unwrap_local(p), lr, wd, mom, nesterov) for idx, p in enumerate(g["params"]) if resolve_param_grad(p, use_main_grad=self.use_main_grad) is not None and (lr != 0.0 or wd != 0.0))  # fmt: skip
        self._asm.begin_step(self._muon_groups, active_specs)
        self._r12.begin_step()
        self._step_free_vram_bytes = probe_groups_free_vram_bytes(self._muon_groups)
        self.max_ortho_bucket_bytes = resolve_max_ortho_bucket_bytes(self._max_ortho_bucket_req, total_vram_bytes=probe_groups_total_vram_bytes(self._muon_groups), free_vram_bytes=self._step_free_vram_bytes)  # fmt: skip
        for chunk in build_ortho_spec_buckets(active_specs, ortho_method=self.ortho_method, variant=self.polar_express_variant, work_dtype=self.ortho_work_dtype, max_bucket_bytes=self._max_ortho_bucket_req, max_batch=resolve_effective_ortho_batch(self._max_ortho_bucket_req, self.max_ortho_batch, self.max_ortho_bucket_bytes), free_vram_bytes=self._step_free_vram_bytes):  # fmt: skip
            self._step_muon_bucket(chunk)
        self._step_free_vram_bytes = None
        self._asm.sync_all_reduce()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            if self.external_muon is not None:
                self.external_muon.step()
            else:
                self._step_builtin_muon()
        if self.aux_optimizer is not None:
            self.aux_optimizer.step()
        return loss
    def _convert_loaded_muon_entry(self, p_live: nn.Parameter, st_saved: dict[str, Any]) -> dict[str, Any]:
        return convert_loaded_muon_entry(p_live, st_saved, momentum_mode=self.muon_momentum_mode, scale_dtype=self.muon_scale_dtype)
    def _export_muon_state_part(self, param_to_uid: dict[int, int], unified_state: dict[int, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        if self.external_muon is not None:
            ext_st = getattr(self.external_muon, "state", {})
            for p, st in ext_st.items() if isinstance(ext_st, dict) else ():
                uid = param_to_uid.get(id(p))
                if uid is not None:
                    unified_state[uid] = _clone_state_dict_entry(st)
            return "external", self.external_muon.state_dict()
        m_groups, m_id_map = _remap_groups_with_ids(self._muon_groups)
        m_state: dict[int, dict[str, Any]] = {}
        for p, st in self.muon_state.items():
            cloned = _clone_state_dict_entry(st)
            uid, sid = param_to_uid.get(id(p)), m_id_map.get(id(p))
            if uid is not None:
                unified_state[uid] = cloned
            if sid is not None:
                m_state[sid] = cloned
        return "builtin", {"state": m_state, "param_groups": m_groups}
    def _export_aux_state_part(self, param_to_uid: dict[int, int], unified_state: dict[int, dict[str, Any]]) -> dict[str, Any]:
        if self.aux_optimizer is None:
            return {"state": {}, "param_groups": []}
        aux_sd = self.aux_optimizer.state_dict()
        _, aux_id_map = _remap_groups_with_ids(self.aux_optimizer.param_groups)
        pid_to_param = {aid: p for g in self.aux_optimizer.param_groups for p in g["params"] if (aid := aux_id_map.get(id(p))) is not None}
        for a_pid, a_st in aux_sd.get("state", {}).items():
            p_obj = pid_to_param.get(int(a_pid)) if str(a_pid).isdigit() else None
            uid = param_to_uid.get(id(p_obj)) if p_obj is not None else None
            if uid is not None:
                unified_state[uid] = a_st
        return aux_sd
    def enable_lazy_moe3d(self, enabled: bool = True, *, mode: str = "inactive_wd_only") -> None:
        """Enable 3D MoE `inactive_wd_only` lazy mode (preserves `PUBLIC_ABI.json` 0-Diff)."""
        self.lazy_muon_mode = validate_muon_lazy_mode(mode)
        self.lazy_expert_step = bool(enabled)
    def step_moe3d_lazy(self, param: torch.Tensor, grad: torch.Tensor, *, lr: float | None = None, weight_decay: float | None = None, momentum: float | None = None, nesterov: bool = True, ns_steps: int = 5, active_mask: torch.Tensor | None = None) -> int:
        """Step a 3D MoE expert param under `inactive_wd_only` semantics (NOT dense Muon)."""
        pair = self._lazy_moe3d_entries.get(id(param))
        entry = pair[1] if pair is not None else self._lazy_moe3d_entries.setdefault(id(param), (param, _init_muon_moe3d_lazy_entry(_unwrap_local(param), self.muon_scale_dtype, float(self.defaults["momentum"] if momentum is None else momentum), self.lazy_muon_mode)))[1]
        cfg = {"lr": float(self.defaults["lr"] if lr is None else lr), "wd": float(self.defaults["weight_decay"] if weight_decay is None else weight_decay), "nesterov": bool(nesterov), "ns_steps": int(ns_steps), "asm_cfg": self._asm.cfg}
        return step_muon_moe3d_lazy_inactive_wd(param, grad, entry, cfg, active_mask=active_mask)
    def flush_lazy_experts(self) -> int:
        """Flush 3D MoE Muon `inactive_wd_only` slots (no ortho) and delegate to `aux_optimizer`."""
        total = sum(flush_muon_moe3d_lazy_entry(p, e) for p, e in self._lazy_moe3d_entries.values())
        return total + (int(self.aux_optimizer.flush_lazy_experts()) if (self.aux_optimizer is not None and hasattr(self.aux_optimizer, "flush_lazy_experts")) else 0)
    def state_dict(self) -> dict[str, Any]:
        """Return unified PyTorch `{"state", "param_groups"}` schema plus shared `"muon"`/`"a..."""
        self.flush_lazy_experts()
        aux_pgs = self.aux_optimizer.param_groups if self.aux_optimizer is not None else []
        unified_groups, param_to_uid = _remap_groups_with_ids(self._muon_groups + aux_pgs)
        unified_state: dict[int, dict[str, Any]] = {}
        muon_kind, muon_sd = self._export_muon_state_part(param_to_uid, unified_state)
        aux_sd = self._export_aux_state_part(param_to_uid, unified_state)
        for p, st in dict.items(self._live_state):
            uid = param_to_uid.get(id(p))
            if uid is not None and uid not in unified_state:
                unified_state[uid] = _clone_state_dict_entry(st)
        return {"state": unified_state, "param_groups": unified_groups, "muon_kind": muon_kind, "muon": muon_sd, "aux": aux_sd, "zipsr_muon_meta": self._build_muon_meta()}
    def _load_unified_state_dict(self, state_dict: dict[str, Any], load_hparams: bool, strict_meta: bool) -> None:
        saved_groups = state_dict["param_groups"]
        id_map = _build_group_id_to_param(self.param_groups, saved_groups, load_hparams, "MuonWithZipSRAux")
        muon_pids = {id(p) for g in self._muon_groups for p in g["params"]}
        new_muon_st: dict[torch.Tensor, dict[str, Any]] = {}
        aux_saved_st: dict[Any, dict[str, Any]] = {}
        for pid_saved, st_saved in state_dict["state"].items():
            p_live = id_map.get(pid_saved)
            if p_live is None:
                continue
            if id(p_live) in muon_pids:
                new_muon_st[p_live] = self._convert_loaded_muon_entry(p_live, st_saved)
            else:
                aux_saved_st[pid_saved] = st_saved
        if self.external_muon is None:
            self.muon_state = new_muon_st
        if self.aux_optimizer is not None:
            self.aux_optimizer.load_state_dict({"state": aux_saved_st, "param_groups": saved_groups[len(self._muon_groups) :]}, load_hparams=load_hparams, strict_meta=strict_meta)
        self._sync_param_groups()
        self.invalidate_asm_norm_cache()
    def _load_external_muon_sd(self, muon_sd: dict[str, Any], load_hparams: bool) -> None:
        assert self.external_muon is not None
        ext_pgs = getattr(self.external_muon, "param_groups", [])
        saved_hp = [{k: copy.deepcopy(v) for k, v in g.items() if k != "params"} for g in ext_pgs]
        self.external_muon.load_state_dict(muon_sd)
        if not load_hparams:
            for g_live, g_hp in zip(ext_pgs, saved_hp, strict=True):
                g_live.update(g_hp)
    def load_state_dict(self, state_dict: dict[str, Any], *, load_hparams: bool = True, strict_meta: bool = True) -> None:
        if strict_meta and "dion_meta" in state_dict:
            raise ValueError("Cross-optimizer load rejected: unexpected top-level 'dion_meta' (expected 'zipsr_muon_meta').")
        if strict_meta and "zipsr_meta" in state_dict:
            raise ValueError("Cross-optimizer load rejected: unexpected top-level 'zipsr_meta' (expected 'zipsr_muon_meta').")
        if strict_meta and "zipsr_muon_meta" in state_dict:
            self._validate_muon_meta(state_dict["zipsr_muon_meta"])
        if "muon" not in state_dict or "aux" not in state_dict:
            if "state" in state_dict and "param_groups" in state_dict:
                self._load_unified_state_dict(state_dict, load_hparams, strict_meta)
                return
            raise ValueError("Invalid MuonWithZipSRAux state_dict: expected 'muon'/'aux' or 'state'/'param_groups'.")
        expected_kind = "external" if self.external_muon is not None else "builtin"
        got_kind = state_dict.get("muon_kind")
        if got_kind is not None and str(got_kind) != expected_kind:
            raise ValueError(f"MuonWithZipSRAux muon_kind mismatch: checkpoint={got_kind!r} vs optimizer={expected_kind!r}")
        if self.external_muon is not None:
            self._load_external_muon_sd(state_dict["muon"], load_hparams)
        else:
            id_map = _build_group_id_to_param(self._muon_groups, state_dict["muon"]["param_groups"], load_hparams, "Muon")
            self.muon_state = {p_live: self._convert_loaded_muon_entry(p_live, st) for pid, st in state_dict["muon"]["state"].items() if (p_live := id_map.get(int(pid))) is not None}
        if self.aux_optimizer is not None:
            self.aux_optimizer.load_state_dict(state_dict["aux"], load_hparams=load_hparams, strict_meta=strict_meta)
        self._sync_param_groups()
        self.invalidate_asm_norm_cache()
ZipSRMuon = MuonWithZipSRAux
