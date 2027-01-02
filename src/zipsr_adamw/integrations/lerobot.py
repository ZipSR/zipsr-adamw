# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-dep `lerobot` integration: `ZipSRLeRobotOptimizer`, `LeRobotHostEMA`, and laz..."""
from __future__ import annotations
import copy
import importlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
from ..core.runtime_hooks import get_staged_param_tags
from ..grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _build_groups_from_named_params,
    match_exempt_cautious_names,
    split_zipsr_named_params,
    tag_zipsr_param_groups,
)
from ..optim import ZipSRAdamW
from ..runtime.builder import build_zipsr_adamw, unfreeze_module_for_zipsr
from ..runtime.ema import HostPolyakEMA
_REGISTERED_LEROBOT_CLS: type[Any] | None = None
_META_JSON_KEY = "_zipsr_meta_json"
_TUPLE_KEYS_KEY = "_zipsr_tuple_keys"
_SCALAR_KEYS_KEY = "_zipsr_scalar_keys"
_FLOAT_KEYS_KEY = "_zipsr_float_keys"
def tag_lerobot_policy_for_zipsr(policy: nn.Module) -> int:
    """Stage non-persistent ZipSR safety tags for every parameter of `policy`."""
    from .rlvr import tag_verl_model_for_zipsr
    return tag_verl_model_for_zipsr(policy)
def _is_safetensors_state_dict(sd: dict[str, Any]) -> bool:
    pgs = sd.get("param_groups")
    return bool(pgs and isinstance(pgs[0], dict) and _META_JSON_KEY in pgs[0])
def _pack_one_param_state(pid: Any, st: dict[str, Any]) -> tuple[dict[str, torch.Tensor], list[str], list[str], list[str]]:
    from ..core.state_subclass import ZipSRState4Bit
    st_out, tk, sk, fk = {}, [], [], []
    for k, v in st.items():
        if isinstance(v, torch.Tensor):
            if isinstance(v, ZipSRState4Bit) or hasattr(v, "to_local"):
                raise TypeError(f"Cannot pack {type(v).__name__} for key {k!r} into safetensors; use state_format='packed' and local CPU tensors.")
            st_out[k] = v
        elif isinstance(v, (bool, int)):
            st_out[k] = torch.tensor(int(v), dtype=torch.int64)
            sk.append(k)
        elif isinstance(v, float):
            st_out[k] = torch.tensor(float(v), dtype=torch.float32)
            fk.append(k)
        elif isinstance(v, (tuple, list)):
            st_out[k] = torch.tensor([int(x) for x in v], dtype=torch.int64)
            tk.append(k)
        else:
            raise TypeError(f"Unsupported non-tensor state field {pid}[{k!r}]={type(v).__name__} for safetensors_compat serialization.")
    return st_out, tk, sk, fk
def _pack_state_dict_for_safetensors(sd: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `sd` where every entry inside `state[pid]` is a pure `torch.Tensor`."""
    out, pgs = dict(sd), [copy.deepcopy(g) for g in sd.get("param_groups", [])]
    if not pgs:
        return out
    meta = out.pop("zipsr_meta", None)
    packed_meta: dict[str, Any] = copy.deepcopy(meta) if isinstance(meta, dict) else {}
    t_map, s_map, f_map, new_state = {}, {}, {}, {}
    for pid, st in sd.get("state", {}).items():
        if not isinstance(st, dict):
            continue
        st_out, tk, sk, fk = _pack_one_param_state(pid, st)
        if tk:
            t_map[str(pid)] = tk
        if sk:
            s_map[str(pid)] = sk
        if fk:
            f_map[str(pid)] = fk
        new_state[pid] = st_out
    for key, mp in ((_TUPLE_KEYS_KEY, t_map), (_SCALAR_KEYS_KEY, s_map), (_FLOAT_KEYS_KEY, f_map)):
        if mp:
            packed_meta[key] = mp
    pgs[0][_META_JSON_KEY] = json.dumps(packed_meta, sort_keys=True)
    out["param_groups"], out["state"] = pgs, new_state
    return out
def _unpack_one_param_state(st: dict[str, Any], tk: set[str], sk: set[str], fk: set[str]) -> dict[str, Any]:
    st_out: dict[str, Any] = {}
    for k, v in st.items():
        if not isinstance(v, torch.Tensor):
            st_out[k] = v
        elif k in tk or (k == "param_shape" and v.ndim == 1):
            st_out[k] = tuple(int(x) for x in v.reshape(-1).tolist())
        elif (k in sk or k == "ema_world_size" or (k == "step" and v.dtype == torch.int64)) and v.ndim == 0:
            st_out[k] = int(v.item())
        elif k in fk and v.ndim == 0:
            st_out[k] = float(v.item())
        else:
            st_out[k] = v
    return st_out
def _unpack_state_dict_from_safetensors(sd: dict[str, Any]) -> dict[str, Any]:
    """Restore `zipsr_meta`, scalar Python ints/floats, and `param_shape` tuples from tensors."""
    out, pgs = dict(sd), [copy.deepcopy(g) for g in sd.get("param_groups", [])]
    if not pgs:
        return out
    g0 = pgs[0]
    raw_mj = g0.pop(_META_JSON_KEY, None)
    parsed_raw = (json.loads(raw_mj) if isinstance(raw_mj, str) else raw_mj) if raw_mj is not None else None
    parsed = dict(parsed_raw) if isinstance(parsed_raw, dict) else {}
    t_map = dict((parsed.pop(_TUPLE_KEYS_KEY, None) or g0.pop(_TUPLE_KEYS_KEY, None)) or {})
    s_map = dict((parsed.pop(_SCALAR_KEYS_KEY, None) or g0.pop(_SCALAR_KEYS_KEY, None)) or {})
    f_map = dict((parsed.pop(_FLOAT_KEYS_KEY, None) or g0.pop(_FLOAT_KEYS_KEY, None)) or {})
    if parsed:
        out["zipsr_meta"] = parsed
    out["state"] = {
        pid: _unpack_one_param_state(st, set(t_map.get(str(pid), ())), set(s_map.get(str(pid), ())), set(f_map.get(str(pid), ()))) if isinstance(st, dict) else st
        for pid, st in sd.get("state", {}).items()
    }
    out["param_groups"] = pgs
    return out
class ZipSRLeRobotOptimizer(ZipSRAdamW):
    """`ZipSRAdamW` subclass providing `safetensors`-compatible pure-tensor `state_dict()`."""
    def __init__(
        self,
        params: Any,
        *,
        safetensors_compat: bool = True,
        **kwargs: Any,
    ) -> None:
        self.safetensors_compat = bool(safetensors_compat)
        super().__init__(params, **kwargs)
    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        if not self.safetensors_compat:
            return sd
        return _pack_state_dict_for_safetensors(sd)
    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = True,
        strict_meta: bool = True,
        allow_dcp_stripped: bool = True,
        _map_device: torch.device | None = None,
    ) -> None:
        unpacked = (
            _unpack_state_dict_from_safetensors(state_dict)
            if _is_safetensors_state_dict(state_dict)
            else state_dict
        )
        super().load_state_dict(
            unpacked,
            load_hparams=load_hparams,
            strict_meta=strict_meta,
            allow_dcp_stripped=allow_dcp_stripped,
            _map_device=_map_device,
        )
def _collect_staged_param_sets(params: list[torch.Tensor]) -> tuple[list[tuple[str, torch.Tensor]], set[int], set[int], set[int], dict[int, bool]]:
    named, emb_ids, norm_ids, conv_ids, moe_ids = [], set(), set(), set(), {}
    for idx, p in enumerate(params):
        tags = get_staged_param_tags(p)
        named.append((tags.name if tags is not None else f"param_{idx}", p))
        if tags is None:
            continue
        if tags.is_emb:
            emb_ids.add(id(p))
        if tags.is_norm:
            norm_ids.add(id(p))
        if tags.is_conv:
            conv_ids.add(id(p))
        if tags.is_moe_grouped:
            moe_ids[id(p)] = True
    return named, emb_ids, norm_ids, conv_ids, moe_ids
def _groups_from_tagged_params(params: list[torch.Tensor], *, lr: float, weight_decay: float, betas: tuple[float, float], eps: float, conv_fp32_max_numel: int | None, lr_rules: dict[str, dict[str, float]] | None = None, emb_state_mode: str | None = None) -> list[dict[str, Any]]:
    named, emb_ids, norm_ids, conv_ids, moe_ids = _collect_staged_param_sets(params)
    exempt_names = match_exempt_cautious_names([nm for nm, _ in named], DEFAULT_EXEMPT_CAUTIOUS_PATTERNS)
    from ..grouping import _coerce_override_rules
    q_groups, f_groups = _build_groups_from_named_params(
        named, emb_ids, norm_ids, {id(p) for nm, p in named if nm in exempt_names},
        lr=lr, weight_decay=weight_decay, betas=betas, eps=eps, emb_state_fp32=False,
        emb_state_mode=emb_state_mode, pats=DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, no_decay_1d=True,
        param_module_map={}, conv_ids=conv_ids, moe_grouped_ids=moe_ids or None,
        conv_fp32_max_numel=conv_fp32_max_numel, override_rules=_coerce_override_rules(lr_rules, None) if lr_rules else None,
    )
    return q_groups + f_groups
def _build_lerobot_optimizer_from_params(params: Any, *, lr: float = 1e-4, weight_decay: float = 1e-2, betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8, mode: str = "bf16_int8_kahan", use_cautious: bool = True, conv_fp32_max_numel: int | None = 65536, vlm_lr_scale: float = 0.1, safetensors_compat: bool = True, model: nn.Module | None = None, **kwargs: Any) -> ZipSRLeRobotOptimizer:
    lr_rules = {k: {"lr_scale": float(vlm_lr_scale)} for k in ("vision_tower", "visual", "language_model", "vlm")}
    opt_kw: dict[str, Any] = dict(lr=float(lr), weight_decay=float(weight_decay), betas=betas, eps=float(eps), mode=mode, use_cautious=use_cautious, safetensors_compat=safetensors_compat, **kwargs)
    if isinstance(params, Mapping):
        qg, fg, _e, _n = split_zipsr_named_params([(str(k), v) for k, v in params.items()], lr=float(lr), weight_decay=float(weight_decay), betas=betas, eps=float(eps), conv_fp32_max_numel=conv_fp32_max_numel, lr_rules=lr_rules)
        return ZipSRLeRobotOptimizer(qg + fg, warn_untagged_params=False, **opt_kw)
    items = list(params)
    if items and isinstance(items[0], dict) and "params" in items[0]:
        return ZipSRLeRobotOptimizer(tag_zipsr_param_groups(model, items, conv_fp32_max_numel=conv_fp32_max_numel), warn_untagged_params=False, **opt_kw) if model is not None else ZipSRLeRobotOptimizer(items, **opt_kw)
    if items and all(get_staged_param_tags(p) is not None for p in items):
        return ZipSRLeRobotOptimizer(_groups_from_tagged_params(items, lr=float(lr), weight_decay=float(weight_decay), betas=betas, eps=float(eps), conv_fp32_max_numel=conv_fp32_max_numel, lr_rules=lr_rules, emb_state_mode=kwargs.get("emb_state_mode")), warn_untagged_params=False, **opt_kw)
    return ZipSRLeRobotOptimizer(items, warn_untagged_params=False, **opt_kw)
def register_lerobot_zipsr_optimizer() -> type[Any]:
    """Lazily register `ZipSROptimizerConfig` (`--optimizer.type=zipsr`) with `lerobot` (idempotent)."""
    global _REGISTERED_LEROBOT_CLS
    if _REGISTERED_LEROBOT_CLS is not None:
        return _REGISTERED_LEROBOT_CLS
    opt_mod = importlib.import_module("lerobot.optim.optimizers")
    opt_cfg_base = opt_mod.OptimizerConfig
    @opt_cfg_base.register_subclass("zipsr")
    @dataclass
    class ZipSROptimizerConfig(opt_cfg_base):  # type: ignore[valid-type, misc]
        lr: float = 1e-4
        weight_decay: float = 1e-2
        grad_clip_norm: float = 10.0
        betas: tuple[float, float] = (0.9, 0.95)
        eps: float = 1e-8
        mode: str = "bf16_int8_kahan"
        use_cautious: bool = True
        conv_fp32_max_numel: int = 65536
        vlm_lr_scale: float = 0.1
        safetensors_compat: bool = True
        def build(self, params: Any) -> ZipSRLeRobotOptimizer:
            return _build_lerobot_optimizer_from_params(
                params,
                lr=self.lr,
                weight_decay=self.weight_decay,
                betas=self.betas,
                eps=self.eps,
                mode=self.mode,
                use_cautious=self.use_cautious,
                conv_fp32_max_numel=self.conv_fp32_max_numel,
                vlm_lr_scale=self.vlm_lr_scale,
                safetensors_compat=self.safetensors_compat,
            )
    _REGISTERED_LEROBOT_CLS = ZipSROptimizerConfig
    return ZipSROptimizerConfig
class LeRobotHostEMA:
    """`0 B` GPU VRAM drop-in duck-typing `lerobot.optim.ema.EMA` backed by `HostPolyakEMA`."""
    def __init__(
        self,
        model: nn.Module,
        *,
        mode: str = "ema",
        decay: float = 0.995,
        decay_schedule: str = "diffusers_power",
        sigma_rel: float | None = None,
        inv_gamma: float = 1.0,
        power: float = 0.75,
        min_decay: float = 0.0,
        update_every: int = 1,
        update_after_step: int = 0,
        async_cpu_thread: bool = False,
    ) -> None:
        self.model = model
        kwargs: dict[str, Any] = {
            "mode": mode,
            "decay": float(decay),
            "decay_schedule": decay_schedule,
            "inv_gamma": float(inv_gamma),
            "power": float(power),
            "min_decay": float(min_decay),
            "update_every": int(update_every),
            "update_after_step": int(update_after_step),
            "async_cpu_thread": bool(async_cpu_thread),
        }
        if sigma_rel is not None:
            kwargs["sigma_rel"] = float(sigma_rel)
        if mode == "edm2_power":
            kwargs["decay_schedule"] = "edm2_power"
        self._ema = HostPolyakEMA(model, **kwargs)
    def update(self, step: int | None = None) -> bool:
        return self._ema.update(step=step)
    def swap_for_eval(self) -> Any:
        return self._ema.swap_for_eval()
    def copy_to_model(self) -> None:
        self._ema.copy_to_model()
    def state_dict(self) -> dict[str, Any]:
        return self._ema.state_dict()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._ema.load_state_dict(state_dict)
    def save_pretrained(self, save_directory: str | Path) -> Path:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "zipsr_host_ema.pt"
        torch.save(self.state_dict(), ckpt_path)
        return ckpt_path
    @classmethod
    def from_pretrained(
        cls, load_directory: str | Path, model: nn.Module, **kwargs: Any
    ) -> LeRobotHostEMA:
        in_dir = Path(load_directory)
        ckpt_path = in_dir / "zipsr_host_ema.pt" if in_dir.is_dir() else in_dir
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        inst = cls(
            model,
            mode=str(sd.get("mode", "ema")),
            decay=float(sd.get("decay", 0.995)),
            decay_schedule=str(sd.get("decay_schedule", "diffusers_power")),
            sigma_rel=sd.get("sigma_rel"),
            inv_gamma=float(sd.get("inv_gamma", 1.0)),
            power=float(sd.get("power", 0.75)),
            min_decay=float(sd.get("min_decay", 0.0)),
            update_every=int(sd.get("update_every", 1)),
            update_after_step=int(sd.get("update_after_step", 0)),
            **kwargs,
        )
        inst.load_state_dict(sd)
        return inst
    def report_memory_bytes(self) -> dict[str, int]:
        return self._ema.report_memory_bytes()
    def close(self) -> None:
        self._ema.close()
def unfreeze_lerobot_stage(
    model: nn.Module,
    module_or_prefix: nn.Module | str | Iterable[nn.Parameter],
    optimizer: ZipSRAdamW,
    *,
    lr: float | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Convenience wrapper delegating staged policy unfreezing to `unfreeze_module_for_zipsr`."""
    return unfreeze_module_for_zipsr(model, module_or_prefix, optimizer, lr=lr, **kwargs)
def build_lerobot_zipsr_bundle(policy: nn.Module, **kwargs: Any) -> Any:
    """Direct `build_zipsr_adamw` helper for custom `lerobot` scripts."""
    return build_zipsr_adamw(policy, **kwargs)
__all__ = [
    "LeRobotHostEMA",
    "ZipSRLeRobotOptimizer",
    "build_lerobot_zipsr_bundle",
    "register_lerobot_zipsr_optimizer",
    "tag_lerobot_policy_for_zipsr",
    "unfreeze_lerobot_stage",
]
