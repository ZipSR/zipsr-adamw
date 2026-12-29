# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""`ZipSRState4Bit` Tensor subclass for FSDP2 / DTensor / DCP / PT2 compatibility.
Inherits from `torchao.utils.TorchAOBaseTensor` when `torchao` is installed, and falls back
cleanly to pure `torch.Tensor` (`__torch_dispatch__` + `__torch_function__`) with zero
hard `torchao` dependency.
"""
from __future__ import annotations
import contextlib
import contextvars
import hashlib
import math
import pickle
import sys
from collections.abc import Callable, Iterator
from typing import Any, TypeGuard
import torch
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    DEFAULT_PHILOX_ROUNDS,
    DYN4_LEVELS_TUPLE,
    dequantize_table_block128,
    make_codebook_tensor,
    pack_uint4,
    quantize_nf4_block128,
)
from .primitives import unwrap_local
_ALLOW_UNALIGNED_DIM0_RESHARD: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "zipsr_allow_unaligned_dim0_reshard", default=False
)
@contextlib.contextmanager
def allow_unaligned_dim0_reshard(enabled: bool = True) -> Iterator[None]:
    """Allow unaligned `dim=0` slicing via explicit dequantize->slice->requant fallback."""
    tok = _ALLOW_UNALIGNED_DIM0_RESHARD.set(bool(enabled))
    try:
        yield
    finally:
        _ALLOW_UNALIGNED_DIM0_RESHARD.reset(tok)
def _resolve_torchao_base() -> tuple[type[torch.Tensor], bool]:
    # Never eagerly trigger a third-party `torchao` import at module load time.
    if "torchao" in sys.modules:
        try:
            from torchao.utils import (
                TorchAOBaseTensor as _OptionalTorchAOBase,
            )
            return _OptionalTorchAOBase, True
        except ImportError:
            pass
    return torch.Tensor, False
_BaseTensorClass, TORCHAO_BASE_AVAILABLE = _resolve_torchao_base()
_VALID_KINDS = ("nf4", "dyn4", "dyn_signed")
aten = torch.ops.aten
def _get_codebook(kind: str, device: torch.device) -> torch.Tensor:
    if kind in ("nf4", "dyn_signed"):
        from ..quant import m_codebook_levels
        return make_codebook_tensor(m_codebook_levels(kind), device)
    return make_codebook_tensor(DYN4_LEVELS_TUPLE, device)
def _quantize_dyn4_rtn_codes(v_pos: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
    """Nearest-level Dyn4 RTN quantization used by generic `copy_` fallback."""
    v_bar = torch.clamp(v_pos * inv_scale, 0.0, 1.0)
    cb = make_codebook_tensor(DYN4_LEVELS_TUPLE, v_pos.device)
    diffs = (v_bar.unsqueeze(-1) - cb).abs()
    return diffs.argmin(dim=-1).to(dtype=torch.uint8) & 0x0F
def _quantize_for_kind(
    tensor: torch.Tensor,
    kind: str,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if kind == "nf4":
        return quantize_nf4_block128(tensor, block_size=block_size)
    if kind == "dyn_signed":
        from ..quant import quantize_m_rtn_codes
        flat = tensor.reshape(-1).to(dtype=torch.float32)
        n_blk = (flat.numel() + block_size - 1) // block_size
        pad = n_blk * block_size - flat.numel()
        blocks = (torch.nn.functional.pad(flat, (0, pad)) if pad else flat).view(n_blk, block_size)
        scale = torch.clamp(blocks.abs().amax(dim=1), min=1e-12)
        return pack_uint4(quantize_m_rtn_codes(blocks, (1.0 / scale).view(n_blk, 1), kind)), scale.contiguous()  # fmt: skip
    flat = torch.clamp(tensor.reshape(-1).to(dtype=torch.float32), min=0.0)
    numel = flat.numel()
    n_blk = (numel + block_size - 1) // block_size
    pad = n_blk * block_size - numel
    padded = torch.nn.functional.pad(flat, (0, pad)) if pad else flat
    blocks = padded.view(n_blk, block_size)
    scale = torch.clamp(blocks.amax(dim=1), min=1e-12)
    inv_scale = (1.0 / scale).view(n_blk, 1)
    codes = _quantize_dyn4_rtn_codes(blocks, inv_scale)
    return pack_uint4(codes), scale.contiguous()
class ZipSRState4Bit(_BaseTensorClass):  # type: ignore[misc,valid-type]
    """Block-scaled 4-bit optimizer state wrapper subclass (`NF4` or `Dyn4`).
    Internal storage stays strictly `codes` (`uint8`, packed 2 nibbles/byte) and
    `scale` (`float32`, one scalar per `block_size=128` elements) across `.to(...)`,
    `DTensor` sharding, `all_gather_into_tensor`, and DCP resharding.
    """
    tensor_data_names: list[str] = ["codes", "scale"]
    tensor_attribute_names: list[str] = ["kind", "shape", "block_size", "dtype"]
    _ATEN_OP_TABLE: dict[Any, Callable[..., Any]] = {}
    _TORCH_FN_TABLE: dict[Any, Callable[..., Any]] = {}
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._ATEN_OP_TABLE = dict(cls._ATEN_OP_TABLE)
        cls._TORCH_FN_TABLE = dict(cls._TORCH_FN_TABLE)
    @staticmethod
    def __new__(
        cls,
        codes: torch.Tensor,
        scale: torch.Tensor,
        kind: str = "nf4",
        shape: torch.Size | tuple[int, ...] = (),
        block_size: int = ADAMW4BIT_BLOCK_SIZE,
        dtype: torch.dtype | None = torch.float32,
    ) -> ZipSRState4Bit:
        if kind not in _VALID_KINDS:
            raise ValueError(f"Unsupported ZipSRState4Bit kind={kind!r}, expected {_VALID_KINDS}")
        if codes.dtype is not torch.uint8 or codes.ndim != 1:
            raise ValueError(
                f"codes must be 1D uint8 tensor, got shape={tuple(codes.shape)}, dtype={codes.dtype}"
            )
        if scale.dtype is not torch.float32 or scale.ndim != 1:
            raise ValueError(
                f"scale must be 1D float32 tensor, got shape={tuple(scale.shape)}, dtype={scale.dtype}"
            )
        shape_t = torch.Size(tuple(int(s) for s in shape))
        expected_numel = math.prod(shape_t) if len(shape_t) > 0 else 0
        if expected_numel % 2 != 0 or codes.numel() * 2 != expected_numel:
            raise ValueError(
                f"codes numel ({codes.numel()} bytes = {codes.numel() * 2} nibbles) "
                f"does not match shape={tuple(shape_t)} (numel={expected_numel})"
            )
        if expected_numel > 0 and scale.numel() * int(block_size) != expected_numel:
            raise ValueError(
                f"scale numel ({scale.numel()}) * block_size ({block_size}) != {expected_numel}"
            )
        app_dtype = torch.float32 if dtype is None else dtype
        obj = torch.Tensor._make_wrapper_subclass(
            cls,
            shape_t,
            device=codes.device,
            dtype=app_dtype,
            requires_grad=False,
        )
        return obj
    def __init__(
        self,
        codes: torch.Tensor,
        scale: torch.Tensor,
        kind: str = "nf4",
        shape: torch.Size | tuple[int, ...] = (),
        block_size: int = ADAMW4BIT_BLOCK_SIZE,
        dtype: torch.dtype | None = torch.float32,
    ) -> None:
        self.codes = codes
        self.scale = scale
        self.kind = str(kind)
        self._shape = torch.Size(tuple(int(s) for s in shape))
        self.block_size = int(block_size)
    @classmethod
    def zeros(
        cls,
        shape: torch.Size | tuple[int, ...],
        *,
        kind: str = "nf4",
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        block_size: int = ADAMW4BIT_BLOCK_SIZE,
    ) -> ZipSRState4Bit:
        shape_t = torch.Size(tuple(int(s) for s in shape))
        numel = math.prod(shape_t) if len(shape_t) > 0 else 0
        if numel % block_size != 0:
            raise ValueError(
                f"ZipSRState4Bit.zeros requires numel % {block_size} == 0, got {numel}"
            )
        n_blk = numel // block_size
        fill_byte = 0x77 if kind in ("nf4", "dyn_signed") else 0x00
        codes = torch.full((numel // 2,), fill_byte, dtype=torch.uint8, device=device)
        scale = torch.full((n_blk,), 1e-12, dtype=torch.float32, device=device)
        return cls(codes, scale, kind=kind, shape=shape_t, block_size=block_size, dtype=dtype)
    @classmethod
    def from_float(
        cls,
        tensor: torch.Tensor,
        *,
        kind: str = "nf4",
        block_size: int = ADAMW4BIT_BLOCK_SIZE,
        dtype: torch.dtype | None = None,
    ) -> ZipSRState4Bit:
        if tensor.numel() % block_size != 0:
            raise ValueError(
                f"ZipSRState4Bit requires numel divisible by {block_size}, got {tensor.numel()}"
            )
        codes, scale = _quantize_for_kind(tensor, kind, block_size)
        return cls(
            codes,
            scale,
            kind=kind,
            shape=tensor.shape,
            block_size=block_size,
            dtype=tensor.dtype if dtype is None else dtype,
        )
    def dequantize(self, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        out_dtype = self.dtype if dtype is None else dtype
        numel = math.prod(self._shape) if len(self._shape) > 0 else 0
        if numel == 0:
            return torch.empty(self._shape, dtype=out_dtype, device=self.codes.device)
        cb = _get_codebook(self.kind, self.codes.device)
        flat = dequantize_table_block128(
            self.codes, self.scale, cb, numel, block_size=self.block_size
        )
        return flat.view(self._shape).to(dtype=out_dtype)
    def _stable_hash_for_caching(self) -> str:
        """Process-independent deterministic hash for PyTorch AOT autograd cache keys."""
        payload = (
            type(self).__qualname__,
            tuple(self._shape),
            str(self.dtype),
            bool(self.requires_grad),
            self.kind,
            int(self.block_size),
            (
                tuple(self.codes.shape),
                str(self.codes.dtype),
                tuple(self.codes.stride()),
                str(self.codes.device.type),
            ),
            (
                tuple(self.scale.shape),
                str(self.scale.dtype),
                tuple(self.scale.stride()),
                str(self.scale.device.type),
            ),
        )
        raw = pickle.dumps(payload, protocol=4)
        return hashlib.blake2b(raw, digest_size=16).hexdigest()
    def __tensor_flatten__(self) -> tuple[list[str], list[Any]]:
        return ["codes", "scale"], [self.kind, tuple(self._shape), self.block_size, self.dtype]
    @classmethod
    def __tensor_unflatten__(
        cls,
        tensor_data_dict: dict[str, torch.Tensor],
        tensor_attributes: list[Any],
        outer_size: Any = None,
        outer_stride: Any = None,
    ) -> ZipSRState4Bit:
        kind, shape, block_size, dtype = tensor_attributes
        base_shape = tuple(int(s) for s in shape)
        eff_shape = tuple(int(s) for s in outer_size) if outer_size is not None else base_shape
        if math.prod(eff_shape) != math.prod(base_shape):
            raise ValueError(
                f"ZipSRState4Bit outer_size={eff_shape} numel mismatch vs {base_shape}"
            )
        return cls(
            tensor_data_dict["codes"],
            tensor_data_dict["scale"],
            kind=kind,
            shape=eff_shape,
            block_size=block_size,
            dtype=dtype,
        )
    def __repr__(self) -> str:
        return (
            f"ZipSRState4Bit(shape={tuple(self._shape)}, kind={self.kind!r}, "
            f"block_size={self.block_size}, dtype={self.dtype}, device={self.codes.device})"
        )
    @classmethod
    def register_aten(cls, op: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            cls._ATEN_OP_TABLE[op] = fn
            return fn
        return _wrap
    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = {} if kwargs is None else kwargs
        handler = cls._TORCH_FN_TABLE.get(func)
        if handler is not None:
            return handler(func, types, args, kw)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kw)
    @classmethod
    def __torch_dispatch__(
        cls,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = {} if kwargs is None else kwargs
        handler = cls._ATEN_OP_TABLE.get(func)
        if handler is not None:
            return handler(func, types, args, kw)
        func_name = str(func)
        if any(
            func_name.startswith(prefix)
            for prefix in (
                "c10d_functional.all_gather_into_tensor.",
                "_c10d_functional.all_gather_into_tensor.",
                "c10d_functional.wait_tensor.",
                "_c10d_functional.wait_tensor.",
                "c10d_functional._wrap_tensor_autograd.",
                "_c10d_functional._wrap_tensor_autograd.",
            )
        ):
            return _op_c10d_forward(func, types, args, kw)
        arg_types = tuple(type(a).__name__ for a in args)
        raise NotImplementedError(
            f"ZipSRState4Bit has no dispatch implementation for {func} with arg_types={arg_types}"
        )
def is_zipsr_state_4bit(t: Any) -> TypeGuard[ZipSRState4Bit]:
    """Narrow an arbitrary object or unwrapped Tensor to `ZipSRState4Bit`."""
    return isinstance(t, ZipSRState4Bit)
def wrap_local_state_for_dtensor(
    local_state: ZipSRState4Bit, ref_param: torch.Tensor
) -> torch.Tensor:
    """Wrap a local `ZipSRState4Bit` as a `DTensor` matching `ref_param` (and its CPU/GPU device).
    Explicitly moves the constructed `DTensor` back to `ref_param.device` so FSDP2 CPU offload
    tensors are never dragged back onto `device_mesh.device_type`.
    """
    mesh = getattr(ref_param, "device_mesh", None)
    placements = getattr(ref_param, "placements", None)
    if mesh is None or placements is None:
        return local_state
    from .primitives import _import_dtensor
    DTensor = _import_dtensor()
    if DTensor is None:
        raise ImportError("torch.distributed.tensor.DTensor is unavailable.")
    out = DTensor.from_local(
        local_tensor=local_state,
        device_mesh=mesh,
        placements=placements,
        run_check=False,
        shape=ref_param.shape,
        stride=ref_param.stride(),
    )
    return out.to(ref_param.device)
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([ZipSRState4Bit])
from .state_ops import (  # noqa: E402
    _op_c10d_forward as _op_c10d_forward,
)
from .state_ops import (  # noqa: E402
    _register_builtin_ops as _register_builtin_ops,
)
_register_builtin_ops(ZipSRState4Bit)
class _StateProbeStats(tuple):
    """3-tuple `(n_quant, n_fp32, state_bytes)` carrying odd-dim fallback telemetry attrs."""
    num_odd_dim_fp32_fallback: int
    odd_dim_fp32_fallback_bytes: int
    def __new__(cls, n_quant: int, n_fp32: int, state_bytes: int, *, num_odd_dim_fp32_fallback: int = 0, odd_dim_fp32_fallback_bytes: int = 0) -> _StateProbeStats:  # fmt: skip
        self = super().__new__(cls, (n_quant, n_fp32, state_bytes))
        self.num_odd_dim_fp32_fallback = int(num_odd_dim_fp32_fallback)
        self.odd_dim_fp32_fallback_bytes = int(odd_dim_fp32_fallback_bytes)
        return self
def _t_nbytes(val: Any) -> int:
    if not isinstance(val, torch.Tensor):
        return 0
    loc = unwrap_local(val)
    return int(loc.numel()) * int(loc.element_size())
def _count_single_state_entry(st: dict[str, Any]) -> tuple[bool, int]:
    if "m_q" in st:
        return True, sum(_t_nbytes(t) for k, t in st.items() if k != "step")
    ea_raw = st.get("exp_avg")
    ea_loc = unwrap_local(ea_raw) if isinstance(ea_raw, torch.Tensor) else ea_raw
    if isinstance(ea_loc, ZipSRState4Bit):
        es_raw = st.get("exp_avg_sq")
        es_loc = unwrap_local(es_raw) if isinstance(es_raw, torch.Tensor) else es_raw
        b = ea_loc.codes.numel() + ea_loc.scale.numel() * 4
        b += (es_loc.codes.numel() + es_loc.scale.numel() * 4) if isinstance(es_loc, ZipSRState4Bit) else 0  # fmt: skip
        return True, b + sum(_t_nbytes(st.get(k)) for k in ("kahan_i8", "ema_grad_norm", "ema_norm_step", "expert_steps"))  # fmt: skip
    return False, sum(_t_nbytes(t) for k, t in st.items() if k != "step")
def compute_state_probe_stats(
    state: dict[Any, dict[str, Any]], *, odd_dim_fallback_map: dict[int, tuple[str, int]] | None = None
) -> _StateProbeStats:  # fmt: skip
    """Count `(num_quantized_params, num_fp32_params, state_bytes)` plus odd-dim telemetry."""
    n_quant = n_fp32 = state_bytes = 0
    for st in state.values():
        is_q, b = _count_single_state_entry(st)
        n_quant += int(is_q)
        n_fp32 += int(not is_q)
        state_bytes += b
    n_odd = len(odd_dim_fallback_map) if odd_dim_fallback_map else 0
    odd_bytes = sum(int(b) for _n, b in odd_dim_fallback_map.values()) if odd_dim_fallback_map else 0  # fmt: skip
    return _StateProbeStats(n_quant, n_fp32, state_bytes, num_odd_dim_fp32_fallback=n_odd, odd_dim_fp32_fallback_bytes=odd_bytes)  # fmt: skip
def _resolve_v1_meta(old_meta: Any, defaults: dict[str, Any]) -> dict[str, Any]:
    from . import schema as _s
    src = old_meta if isinstance(old_meta, dict) else {}
    ver = int(src.get("schema_version", 1))
    if ver not in (1, _s.ZIPSR_STATE_SCHEMA_VERSION):
        raise ValueError(f"Unsupported source schema_version={ver}; expected 1 or 2.")
    out = {k: (type(v)(src.get(k, v)) if v is not None else src.get(k)) for k, v in defaults.items()}  # fmt: skip
    out["mode"] = str(defaults["mode"] if defaults["mode"] is not None else src.get("mode", "bf16_sr_noeco"))  # fmt: skip
    if out["mode"] not in _s.SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode={out['mode']!r}; expected one of {_s.SUPPORTED_MODES}")
    return {"schema_version": _s.ZIPSR_STATE_SCHEMA_VERSION, **out, "triton_kernel_version": "v3"}
def migrate_v1_state_dict(
    state_dict: dict[str, Any], *, mode: str | None = None, block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS, use_l1_lut: bool = True, use_cautious: bool = True,
    cautious_2d_only: bool = True, m_nf4_sr: bool = False, emb_state_fp32: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """Migrate a legacy Schema v1 `state_dict` (`"m"`/`"v"`, 3-key meta) to Schema v2 (`P2-03`)."""
    import copy
    from . import schema as _s
    if "state" not in state_dict or "param_groups" not in state_dict:
        raise ValueError("Invalid optimizer state_dict: missing 'state' or 'param_groups'.")
    old_meta = state_dict.get("zipsr_meta")
    if isinstance(old_meta, dict) and int(old_meta.get("schema_version", 1)) == _s.ZIPSR_STATE_SCHEMA_VERSION:  # fmt: skip
        return copy.deepcopy(state_dict)
    defaults = {"mode": mode, "block_size": block_size, "philox_rounds": philox_rounds, "use_l1_lut": use_l1_lut, "use_cautious": use_cautious, "cautious_2d_only": cautious_2d_only, "m_nf4_sr": m_nf4_sr, "emb_state_fp32": emb_state_fp32}  # fmt: skip
    new_meta = _resolve_v1_meta(old_meta, defaults)
    renames = {"m": "exp_avg", "v": "exp_avg_sq"}
    new_state = {
        pid: {
            (renames[k] if k in renames and renames[k] not in st_old else k): (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
            for k, v in st_old.items()
        }
        for pid, st_old in state_dict["state"].items()
    }  # fmt: skip
    return {"state": new_state, "param_groups": copy.deepcopy(state_dict["param_groups"]), "zipsr_meta": new_meta}  # fmt: skip
