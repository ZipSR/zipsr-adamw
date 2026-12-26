# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""`ZipSRState4Bit` Tensor subclass for FSDP2 / DTensor / DCP / PT2 compatibility.

Inherits from `torchao.utils.TorchAOBaseTensor` when `torchao` is installed, and falls back
cleanly to pure `torch.Tensor` (`__torch_dispatch__` + `__torch_function__`) with zero
hard `torchao` dependency.
"""

from __future__ import annotations

import hashlib
import math
import pickle
import sys
from collections.abc import Callable, Sequence
from typing import Any, TypeGuard

import torch
from torch.utils._python_dispatch import return_and_correct_aliasing

from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    DYN4_LEVELS_TUPLE,
    dequantize_table_block128,
    make_codebook_tensor,
    pack_uint4,
    quantize_nf4_block128,
)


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
        return cls(
            tensor_data_dict["codes"],
            tensor_data_dict["scale"],
            kind=kind,
            shape=shape,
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
    _register_builtin_ops as _register_builtin_ops,
)

_register_builtin_ops(ZipSRState4Bit)
