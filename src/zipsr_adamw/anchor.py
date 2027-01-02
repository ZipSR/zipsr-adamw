# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-VRAM pinned-host anchor (`HostAnchorW0`), proximal pull, and `WiSE-FT` weight blending."""
from __future__ import annotations
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
import torch
import torch.nn as nn
from .core.primitives import unwrap_local
from .core.runtime_hooks import (
    ParamStepStats,
    StepContext,
    get_expert_pager,
    get_host_weight,
    get_layer_pager,
)
from .quant import (
    ADAMW4BIT_BLOCK_SIZE,
    DEFAULT_PHILOX_ROUNDS,
    NF4_LEVELS_TUPLE,
    bf16_half_ulp_f32,
    dequantize_table_block128,
    fp32_to_bf16_sr_u16,
    make_codebook_tensor,
    pack_kahan_i8_rtn,
    philox4x32,
    quantize_nf4_block128,
)
AnchorStorageDType = Literal["bf16", "nf4_block128"]
WiseFTMode = Literal["linear", "slerp"]
def _is_excluded(name: str, exclude_patterns: Sequence[str] | None) -> bool:
    if not exclude_patterns:
        return False
    return any(pat in name for pat in exclude_patterns)
def _safe_pin(t: torch.Tensor) -> torch.Tensor:
    from .runtime.host_dma import safe_pin_memory
    return safe_pin_memory(t, enabled=True)
def _validate_anchor_init(storage_dtype: str, anchor_decay: float, pull_every: int, staging_chunk_mb: float) -> None:
    if storage_dtype not in ("bf16", "nf4_block128"):
        raise ValueError(f"Unsupported storage_dtype={storage_dtype!r}; expected 'bf16' or 'nf4_block128'.")
    if anchor_decay < 0.0 or not math.isfinite(anchor_decay):
        raise ValueError(f"anchor_decay must be finite and >= 0, got {anchor_decay}")
    if pull_every < 1:
        raise ValueError(f"pull_every must be >= 1, got {pull_every}")
    if staging_chunk_mb <= 0.0:
        raise ValueError(f"staging_chunk_mb must be > 0, got {staging_chunk_mb}")
def _resolve_param_local(param: torch.Tensor) -> tuple[torch.Tensor, bool]:
    p_local = unwrap_local(param)
    if p_local.numel() == 0 and isinstance(hw := get_host_weight(param), torch.Tensor) and hw.numel() > 0:
        return unwrap_local(hw), True
    return p_local, False
class HostAnchorW0:
    """Read-only host-resident initial weight anchor (`0 B` persistent GPU VRAM)."""
    def __init__(
        self,
        model: nn.Module,
        *,
        storage_dtype: AnchorStorageDType = "bf16",
        anchor_decay: float = 0.01,
        pull_every: int = 16,
        anchor_2d_only: bool = True,
        pin_anchor: bool = False,
        staging_chunk_mb: float = 64.0,
        exclude_patterns: Sequence[str] | None = None,
        sr_seed: int = 0,
        skip_cold_experts: bool = True,
    ) -> None:
        _validate_anchor_init(storage_dtype, anchor_decay, pull_every, staging_chunk_mb)
        self.storage_dtype, self.anchor_decay, self.pull_every = storage_dtype, float(anchor_decay), int(pull_every)
        self.anchor_2d_only, self.pin_anchor, self.skip_cold_experts = bool(anchor_2d_only), bool(pin_anchor), bool(skip_cold_experts)
        self.staging_chunk_elems = max(ADAMW4BIT_BLOCK_SIZE, int(staging_chunk_mb * 1024 * 1024) // 4)
        self.sr_seed, self._step_count = int(sr_seed), 0
        self._hook_handle: Any | None = None
        self._attached_opt_ref: Any = None
        self._names_by_pid: dict[int, str] = {}
        self._params_by_name: dict[str, nn.Parameter] = {}
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._numels: dict[str, int] = {}
        self._bf16_anchors: dict[str, torch.Tensor] = {}
        self._nf4_anchors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._nf4_codebook_cpu = make_codebook_tensor(NF4_LEVELS_TUPLE, "cpu") if storage_dtype == "nf4_block128" else None
        self._snapshot_model_anchors(model, exclude_patterns)
    def _snapshot_model_anchors(self, model: nn.Module, exclude_patterns: Sequence[str] | None) -> None:
        seen_ptrs: set[int] = set()
        for name, param in model.named_parameters(remove_duplicate=False):
            if not param.requires_grad or _is_excluded(name, exclude_patterns):
                continue
            p_loc = _resolve_param_local(param)[0]
            if (self.anchor_2d_only and p_loc.ndim < 2) or p_loc.numel() == 0 or not p_loc.is_floating_point():
                continue
            if (ptr := int(p_loc.data_ptr())) in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            self._names_by_pid[id(param)], self._params_by_name[name] = name, param
            self._shapes[name], self._numels[name] = tuple(int(d) for d in p_loc.shape), int(p_loc.numel())
            if self.storage_dtype == "bf16":
                snap = p_loc.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().clone()
                self._bf16_anchors[name] = _safe_pin(snap) if self.pin_anchor else snap
            else:
                pk, sc = quantize_nf4_block128(p_loc.detach().cpu(), block_size=ADAMW4BIT_BLOCK_SIZE)
                self._nf4_anchors[name] = (_safe_pin(pk), _safe_pin(sc)) if self.pin_anchor else (pk, sc)
    def tracked_names(self) -> list[str]:
        return list(self._params_by_name.keys())
    def total_tracked_params(self) -> int:
        return sum(self._numels.values())
    def host_bytes(self) -> int:
        total = 0
        for t in self._bf16_anchors.values():
            total += int(t.numel() * t.element_size())
        for packed, scale in self._nf4_anchors.values():
            total += int(packed.numel() * packed.element_size())
            total += int(scale.numel() * scale.element_size())
        return total
    def gpu_persistent_bytes(self) -> int:
        """Anchor tensors live strictly on CPU/pinned host RAM (`0 B` persistent GPU VRAM)."""
        return 0
    def bytes_per_param(self) -> float:
        n = self.total_tracked_params()
        return (self.host_bytes() / n) if n > 0 else 0.0
    def get_w0_cpu(self, name: str, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Materialize a single parameter's anchor tensor on CPU."""
        if name not in self._shapes:
            raise KeyError(f"Unknown anchor parameter name: {name!r}")
        shape = self._shapes[name]
        if self.storage_dtype == "bf16":
            return self._bf16_anchors[name].to(dtype=dtype).reshape(shape).contiguous()
        packed, scale = self._nf4_anchors[name]
        assert self._nf4_codebook_cpu is not None
        vals = dequantize_table_block128(
            packed,
            scale,
            self._nf4_codebook_cpu,
            self._numels[name],
            block_size=ADAMW4BIT_BLOCK_SIZE,
        )
        return vals.reshape(shape).to(dtype=dtype).contiguous()
    def attach(self, optimizer: Any) -> Any:
        """Register an optimizer `step_post_hook` invoking `apply_pull` every `pull_every` steps."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        def _post_hook(opt: Any, _args: Any, _kwargs: Any) -> None:
            self.apply_pull(opt, force=False)
        self._hook_handle = optimizer.register_step_post_hook(_post_hook)
        return self._hook_handle
    name: str = "host_anchor_w0"
    def detach(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        opt_ref = getattr(self, "_attached_opt_ref", None)
        opt = opt_ref() if opt_ref is not None else None
        if opt is not None:
            plugins = getattr(opt, "_plugins", None)
            if isinstance(plugins, dict) and plugins.get(self.name) is self:
                plugins.pop(self.name, None)
        self._attached_opt_ref = None
    def on_attach(self, optimizer: Any) -> None:
        """Attach via `ZipSRPlugin` (dispatched at outer `step()` boundary)."""
        import weakref
        self.detach()
        try:
            self._attached_opt_ref = weakref.ref(optimizer)
        except TypeError:
            self._attached_opt_ref = lambda: optimizer
    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx
    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None:
        del optimizer, param, group, stats
    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        if step_ctx.has_nonfinite:
            return
        self.apply_pull(optimizer, force=False)
    def on_detach(self, optimizer: Any) -> None:
        del optimizer
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        self._attached_opt_ref = None
    def close(self) -> None:
        """Detach hooks and release all host anchor tensors and param references (`RT1-18`)."""
        self.detach()
        self._bf16_anchors.clear()
        self._nf4_anchors.clear()
        self._params_by_name.clear()
        self._names_by_pid.clear()
        self._shapes.clear()
        self._numels.clear()
    def state_dict(self) -> dict[str, Any]:
        """Return portable CPU state dict for checkpoint/resume (`RT1-18`)."""
        return {
            "storage_dtype": self.storage_dtype,
            "anchor_decay": self.anchor_decay,
            "pull_every": self.pull_every,
            "anchor_2d_only": self.anchor_2d_only,
            "skip_cold_experts": self.skip_cold_experts,
            "sr_seed": self.sr_seed,
            "step_count": self._step_count,
            "shapes": {k: list(v) for k, v in self._shapes.items()},
            "numels": dict(self._numels),
            "bf16_anchors": {k: v.detach().cpu().clone() for k, v in self._bf16_anchors.items()},
            "nf4_anchors": {
                k: (p.detach().cpu().clone(), s.detach().cpu().clone())
                for k, (p, s) in self._nf4_anchors.items()
            },
        }
    def _validate_bf16_load(self, state_dict: Mapping[str, Any], expected: set[str]) -> dict[str, torch.Tensor] | None:
        raw_a = state_dict.get("bf16_anchors")
        if expected and not isinstance(raw_a, Mapping):
            raise ValueError("HostAnchorW0 state_dict missing 'bf16_anchors'.")
        if not isinstance(raw_a, Mapping):
            return None
        missing = sorted(expected - {str(k) for k in raw_a})
        if missing:
            raise ValueError(f"HostAnchorW0 state_dict missing anchor keys: {missing}")
        out: dict[str, torch.Tensor] = {}
        for k, v in raw_a.items():
            sk = str(k)
            if sk in self._numels and int(v.numel()) != self._numels[sk]:
                raise ValueError(f"HostAnchorW0 anchor numel mismatch for {sk!r}: {int(v.numel())} vs {self._numels[sk]}")
            out[sk] = v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().clone()
        return out
    def _validate_nf4_load(self, state_dict: Mapping[str, Any], expected: set[str]) -> dict[str, tuple[torch.Tensor, torch.Tensor]] | None:
        raw_n = state_dict.get("nf4_anchors")
        if expected and not isinstance(raw_n, Mapping):
            raise ValueError("HostAnchorW0 state_dict missing 'nf4_anchors'.")
        if not isinstance(raw_n, Mapping):
            return None
        missing = sorted(expected - {str(k) for k in raw_n})
        if missing:
            raise ValueError(f"HostAnchorW0 state_dict missing anchor keys: {missing}")
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for k, (p_t, s_t) in raw_n.items():
            sk = str(k)
            if sk in self._nf4_anchors and (tuple(p_t.shape) != tuple(self._nf4_anchors[sk][0].shape) or tuple(s_t.shape) != tuple(self._nf4_anchors[sk][1].shape)):
                raise ValueError(f"HostAnchorW0 NF4 shape mismatch for {sk!r}.")
            out[sk] = (p_t.detach().cpu().contiguous().clone(), s_t.detach().cpu().contiguous().clone())
        return out
    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore `HostAnchorW0` metadata and CPU anchor buffers transactionally (`RT1-18`)."""
        sd_dtype = str(state_dict.get("storage_dtype", self.storage_dtype))
        if sd_dtype != self.storage_dtype:
            raise ValueError(f"HostAnchorW0 storage_dtype mismatch: state_dict={sd_dtype!r} vs instance={self.storage_dtype!r}")
        expected = set(self._params_by_name.keys())
        new_shapes = {str(k): tuple(int(d) for d in v) for k, v in state_dict["shapes"].items()} if "shapes" in state_dict else dict(self._shapes)
        new_numels = {str(k): int(v) for k, v in state_dict["numels"].items()} if "numels" in state_dict else dict(self._numels)
        for k in expected:
            if (k in new_shapes and new_shapes[k] != self._shapes[k]) or (k in new_numels and new_numels[k] != self._numels[k]):
                raise ValueError(f"HostAnchorW0 shape/numel mismatch for {k!r}.")
        new_bf16 = self._validate_bf16_load(state_dict, expected) if self.storage_dtype == "bf16" else None
        new_nf4 = self._validate_nf4_load(state_dict, expected) if self.storage_dtype != "bf16" else None
        self._step_count = int(state_dict.get("step_count", 0))
        self.skip_cold_experts = bool(state_dict.get("skip_cold_experts", self.skip_cold_experts))
        self.sr_seed = int(state_dict.get("sr_seed", self.sr_seed))
        self._shapes, self._numels = new_shapes, new_numels
        if new_bf16 is not None:
            self._bf16_anchors = new_bf16
        if new_nf4 is not None:
            self._nf4_anchors = new_nf4
    def _w0_chunk_f32(self, name: str, start: int, end: int, device: torch.device) -> torch.Tensor:
        if self.storage_dtype == "bf16":
            flat = self._bf16_anchors[name].reshape(-1)
            return flat[start:end].to(device=device, dtype=torch.float32, non_blocking=False)
        packed, scale = self._nf4_anchors[name]
        assert self._nf4_codebook_cpu is not None
        b0 = start // ADAMW4BIT_BLOCK_SIZE
        b1 = (end + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
        p0 = b0 * (ADAMW4BIT_BLOCK_SIZE // 2)
        p1 = min(int(packed.numel()), b1 * (ADAMW4BIT_BLOCK_SIZE // 2))
        blk_numel = min(
            self._numels[name] - b0 * ADAMW4BIT_BLOCK_SIZE, (b1 - b0) * ADAMW4BIT_BLOCK_SIZE
        )
        chunk_f32 = dequantize_table_block128(
            packed[p0:p1],
            scale[b0:b1],
            self._nf4_codebook_cpu,
            blk_numel,
            block_size=ADAMW4BIT_BLOCK_SIZE,
        )
        local_off = start - b0 * ADAMW4BIT_BLOCK_SIZE
        return chunk_f32[local_off : local_off + (end - start)].to(device=device)
    def _pull_ranges_for_param(self, p_local: torch.Tensor, st: Mapping[str, Any]) -> tuple[list[tuple[int, int]], int]:
        numel = int(p_local.numel())
        if not (self.skip_cold_experts and p_local.ndim in (3, 4) and isinstance(st.get("expert_steps"), torch.Tensor)):
            return [(0, numel)], 0
        es_cpu = unwrap_local(st["expert_steps"]).detach().to(device="cpu").reshape(-1)
        num_e = int(p_local.shape[0])
        if int(es_cpu.numel()) != num_e:
            return [(0, numel)], 0
        e_ne = numel // max(1, num_e)
        active = [int(e) for e in torch.nonzero(es_cpu > 0, as_tuple=False).reshape(-1).tolist() if 0 <= int(e) < num_e]
        return [(e * e_ne, (e + 1) * e_ne) for e in active], num_e - len(active)
    def _pull_chunk(self, param: nn.Parameter, name: str, p_flat: torch.Tensor, kahan_flat: torch.Tensor | None, start: int, end: int, alpha_pull: float, dtype: torch.dtype) -> int:
        dev = p_flat.device
        w_c = p_flat[start:end].to(dtype=torch.float32)
        if kahan_flat is not None and dtype == torch.bfloat16:
            w_c = w_c + (kahan_flat[start:end].to(device=dev, dtype=torch.float32) / 127.0) * bf16_half_ulp_f32(w_c)
        w_new = w_c - alpha_pull * (w_c - self._w0_chunk_f32(name, start, end, dev))
        if not bool(torch.isfinite(w_new).all().item()):
            return 1
        if dtype != torch.bfloat16:
            p_flat[start:end].copy_(w_new.to(dtype=dtype))
            return 0
        if kahan_flat is not None:
            w_bf = w_new.to(dtype=torch.bfloat16)
            w_bf_f = w_bf.to(dtype=torch.float32)
            p_flat[start:end].copy_(w_bf)
            kahan_flat[start:end].copy_(pack_kahan_i8_rtn(w_new - w_bf_f, bf16_half_ulp_f32(w_bf_f)))
            return 0
        from .core.primitives import derive_hsdp_sr_seed, extract_dtensor_shard_coord
        p_seed = derive_hsdp_sr_seed(int(self.sr_seed), int(self._step_count), name, extract_dtensor_shard_coord(param))
        r0 = philox4x32(p_seed, torch.arange(start, end, dtype=torch.int64, device=dev), step_counter=int(self._step_count), n_rounds=DEFAULT_PHILOX_ROUNDS)[0]
        p_flat[start:end].copy_(fp32_to_bf16_sr_u16(w_new, r0 & 0xFFFF))
        return 0
    def _pull_one_param(self, optimizer: Any, param: nn.Parameter, alpha_pull: float, chunk_step: int, state_maps: tuple[Any, Any], cleared_box: list[bool]) -> tuple[int, int, int]:
        if (name := self._names_by_pid.get(id(param))) is None:
            return 0, 0, 0
        p_loc, from_hw = _resolve_param_local(param)
        if not p_loc.is_floating_point() or p_loc.numel() == 0:
            return 0, 0, 0
        st = state_maps[0].get(param) or (state_maps[1].get(param) if isinstance(state_maps[1], Mapping) else None) or {}
        if from_hw and not cleared_box[0] and hasattr(optimizer, "flush_async"):
            optimizer.flush_async()
        ranges, cold_skip = self._pull_ranges_for_param(p_loc, st)
        if not ranges:
            return 0, 0, cold_skip
        k_flat = unwrap_local(st["kahan_i8"]).reshape(-1) if isinstance(st.get("kahan_i8"), torch.Tensor) and int(st["kahan_i8"].numel()) == int(p_loc.numel()) else None
        if from_hw and not cleared_box[0]:
            _clear_pager_caches((optimizer,))
            cleared_box[0] = True
        return 1, sum(self._pull_chunk(param, name, p_loc.reshape(-1), k_flat, s, min(re, s + chunk_step), alpha_pull, p_loc.dtype) for rs, re in ranges for s in range(rs, re, chunk_step)), cold_skip
    def _pull_group(self, optimizer: Any, group: dict[str, Any], chunk_step: int, state_maps: tuple[Any, Any], cleared_box: list[bool]) -> tuple[int, int, int, list[float]]:
        lr_raw = group.get("lr", 0.0)
        raw_a = (float(lr_raw.item()) if isinstance(lr_raw, torch.Tensor) else float(lr_raw)) * self.anchor_decay * float(self.pull_every)
        if not math.isfinite(raw_a) or raw_a <= 0.0:
            return 0, 0, 0, []
        alpha_pull, acc = min(1.0, raw_a), [0, 0, 0]
        alphas: list[float] = []
        for param in group["params"]:
            dn, dnf, dcold = self._pull_one_param(optimizer, param, alpha_pull, chunk_step, state_maps, cleared_box)
            acc = [acc[0] + dn, acc[1] + dnf, acc[2] + dcold]
            if dn:
                alphas.append(alpha_pull)
        return acc[0], acc[1], acc[2], alphas
    @torch.no_grad()
    def apply_pull(self, optimizer: Any, *, force: bool = False) -> dict[str, Any]:
        """Execute proximal L2-SP pull toward `W_0` if due (or when `force=True`)."""
        if not force:
            self._step_count += 1
            if self._step_count % self.pull_every != 0:
                return {"pulled": False, "step": self._step_count, "n_params": 0}
        if self.anchor_decay == 0.0:
            return {"pulled": False, "step": self._step_count, "n_params": 0}
        chunk_step = max(ADAMW4BIT_BLOCK_SIZE, (self.staging_chunk_elems // ADAMW4BIT_BLOCK_SIZE) * ADAMW4BIT_BLOCK_SIZE)
        state_maps, cleared_box = (getattr(optimizer, "state", {}), getattr(optimizer, "host_state", None)), [False]
        acc, alphas = [0, 0, 0], []
        for group in optimizer.param_groups:
            dn, dnf, dcold, g_a = self._pull_group(optimizer, group, chunk_step, state_maps, cleared_box)
            acc = [acc[0] + dn, acc[1] + dnf, acc[2] + dcold]
            alphas.extend(g_a)
        return {"pulled": True, "step": self._step_count, "n_params": acc[0], "alpha_min": min(alphas) if alphas else 0.0, "alpha_max": max(alphas) if alphas else 0.0, "nonfinite_skipped": acc[1], "cold_experts_skipped": acc[2]}
def _slerp_rows_f32(w0_f32: torch.Tensor, wft_f32: torch.Tensor, alpha: float, *, eps: float = 1e-8, collinear_cos: float = 0.9995) -> tuple[torch.Tensor, int, int]:
    """Row-wise SLERP with smooth linear fallback when `cos(theta) > 0.9995` or norm <= `eps`."""
    r0 = w0_f32.reshape(1, -1) if w0_f32.ndim <= 1 else w0_f32.reshape(int(w0_f32.shape[0]), -1)
    r1 = wft_f32.reshape(1, -1) if wft_f32.ndim <= 1 else wft_f32.reshape(int(wft_f32.shape[0]), -1)
    n0, n1 = torch.linalg.norm(r0, dim=1, keepdim=True), torch.linalg.norm(r1, dim=1, keepdim=True)
    cos_t = torch.clamp(((r0 / torch.clamp(n0, min=eps)) * (r1 / torch.clamp(n1, min=eps))).sum(dim=1, keepdim=True), -1.0, 1.0)
    use_lin = (cos_t.abs() > float(collinear_cos)) | (n0 <= float(eps)) | (n1 <= float(eps))
    theta = torch.acos(torch.clamp(cos_t, -1.0 + 1e-7, 1.0 - 1e-7))
    slerp_out = ((torch.sin((1.0 - alpha) * theta) / torch.clamp(torch.sin(theta), min=float(eps))) * (r0 / torch.clamp(n0, min=eps)) + (torch.sin(alpha * theta) / torch.clamp(torch.sin(theta), min=float(eps))) * (r1 / torch.clamp(n1, min=eps))) * ((1.0 - alpha) * n0 + alpha * n1)
    n_lin = int(use_lin.sum().item())
    return torch.where(use_lin, (1.0 - alpha) * r0 + alpha * r1, slerp_out).reshape(w0_f32.shape), int(use_lin.numel()) - n_lin, n_lin
def _load_w0_tensor_for_blend(name: str, w0_source: HostAnchorW0 | Mapping[str, torch.Tensor] | str | Path, state_src: Mapping[str, torch.Tensor] | None) -> torch.Tensor | None:
    if isinstance(w0_source, HostAnchorW0):
        return w0_source.get_w0_cpu(name, dtype=torch.float32) if name in w0_source._shapes else None
    assert state_src is not None
    return state_src[name].detach().to(device="cpu", dtype=torch.float32) if name in state_src else None
def _clear_pager_caches(objs: Sequence[Any]) -> None:
    for pg in objs:
        for attr in ("_lru_cache", "_bwd_weight_pin"):
            box = getattr(pg, attr, None)
            if box is not None and hasattr(box, "clear"):
                box.clear()
def _blend_one_param(name: str, p_loc: torch.Tensor, w0_cpu: torch.Tensor, a: float, mode: WiseFTMode, eps: float) -> tuple[int, int]:
    w0_dev = w0_cpu.to(device=p_loc.device, dtype=torch.float32)
    if tuple(w0_dev.shape) != tuple(p_loc.shape):
        raise ValueError(f"Shape mismatch blending {name!r}: anchor {tuple(w0_dev.shape)} vs model {tuple(p_loc.shape)}")
    wft_f32 = p_loc.detach().to(dtype=torch.float32)
    if mode == "linear":
        p_loc.copy_(((1.0 - a) * w0_dev + a * wft_f32).to(dtype=p_loc.dtype))
        return 0, 0
    blended, s_rows, l_rows = _slerp_rows_f32(w0_dev, wft_f32, a, eps=eps)
    p_loc.copy_(blended.to(dtype=p_loc.dtype))
    return s_rows, l_rows
def _blend_model_loop(model: nn.Module, w0_source: Any, state_src: Mapping[str, torch.Tensor] | None, a: float, mode: WiseFTMode, eps: float, exclude_patterns: Sequence[str] | None) -> tuple[int, int, int, int]:
    seen, acc = set(), [0, 0, 0, 0]
    for name, param in model.named_parameters(remove_duplicate=False):
        p_loc = _resolve_param_local(param)[0]
        if _is_excluded(name, exclude_patterns) or not p_loc.is_floating_point() or p_loc.numel() == 0:
            acc[1] += 1
            continue
        if (ptr := int(p_loc.data_ptr())) in seen:
            continue
        w0_cpu = _load_w0_tensor_for_blend(name, w0_source, state_src)
        if w0_cpu is None:
            acc[1] += 1
            continue
        sr, lr = _blend_one_param(name, p_loc, w0_cpu, a, mode, eps)
        seen.add(ptr)
        acc = [acc[0] + 1, acc[1], acc[2] + sr, acc[3] + lr]
    return acc[0], acc[1], acc[2], acc[3]
@torch.no_grad()
def wise_ft_blend(model: nn.Module, w0_source: HostAnchorW0 | Mapping[str, torch.Tensor] | str | Path, *, alpha: float = 0.5, mode: WiseFTMode = "linear", eps: float = 1e-8, exclude_patterns: Sequence[str] | None = None) -> dict[str, Any]:
    """In-place zero-extra-VRAM `WiSE-FT` blend between `W_0` and `model` weights."""
    if not math.isfinite(alpha) or not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be finite and in [0, 1], got {alpha}")
    if mode not in ("linear", "slerp"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'linear' or 'slerp'.")
    state_src: Mapping[str, torch.Tensor] | None = None
    if not isinstance(w0_source, HostAnchorW0):
        from .sync.delta_artifact import load_state_dict_source
        state_src = w0_source if isinstance(w0_source, Mapping) else load_state_dict_source(w0_source)
    pagers = [pg for pg in (get_expert_pager(model), get_layer_pager(model)) if pg is not None]
    for pg in pagers:
        if hasattr(pg, "flush_async"):
            pg.flush_async()
    n_b, n_s, n_sr, n_lr = _blend_model_loop(model, w0_source, state_src, float(alpha), mode, eps, exclude_patterns)
    if n_b > 0:
        _clear_pager_caches(pagers)
    return {"mode": mode, "alpha": float(alpha), "n_blended": n_b, "n_skipped": n_s, "n_slerp_rows": n_sr, "n_linear_fallback_rows": n_lr}
__all__ = [
    "AnchorStorageDType",
    "HostAnchorW0",
    "WiseFTMode",
    "wise_ft_blend",
]
