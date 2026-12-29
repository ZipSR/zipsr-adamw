# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Block-128 ZeRO-3 resharding, Zero-FP32-RAM SafeTensors export & Muon/Dion route guard."""
from __future__ import annotations

import ctypes
import json
import os
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from ...quant import (
    DYN4_LEVELS_TUPLE,
    GUARDED_ABSMAX_EPS,
    dequantize_table_block128,
    m_codebook_levels,
    make_codebook_tensor,
    pack_uint4,
    quantize_m_rtn_codes,
)
from ...sync.checkpoint_io import _load_pt_safe, _validate_safe_path

_DTYPE_TO_ST: dict[torch.dtype, str] = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int64: "I64",
}


def is_block128_divisible_reshard(
    total_numel: int, old_world: int, new_world: int, block_size: int = 128
) -> bool:
    """Return True iff both `old_world` and `new_world` divide `total_numel` on block edges."""
    n, ow, nw, bs = int(total_numel), int(old_world), int(new_world), int(block_size)
    return ow > 0 and nw > 0 and bs > 0 and (n % (bs * ow) == 0) and (n % (bs * nw) == 0)


def _concat_key_blocks(
    shards: Sequence[Mapping[str, Any]], key: str, total_units: int, *, pad_to: int = 0
) -> torch.Tensor:
    parts = [s[key].reshape(-1).contiguous() for s in shards]
    joined = torch.cat(parts, dim=0)
    if int(joined.numel()) < int(total_units):
        raise ValueError(f"Shard key {key!r} numel {joined.numel()} < expected {total_units}.")
    joined = joined[:total_units]
    if pad_to > total_units:
        pad = torch.zeros(pad_to - total_units, dtype=joined.dtype, device=joined.device)
        joined = torch.cat([joined, pad], dim=0)
    return joined


def _slice_direct_shards(
    joined_map: Mapping[str, torch.Tensor | None],
    new_world: int,
    blks_per_rank: int,
    valid_numels: Sequence[int],
    block_size: int,
) -> list[dict[str, Any]]:
    bs = int(block_size)
    q_stride = bs // 2
    out: list[dict[str, Any]] = []
    for r in range(int(new_world)):
        b0, b1 = r * blks_per_rank, (r + 1) * blks_per_rank
        row: dict[str, Any] = {
            "m_q": joined_map["m_q"][b0 * q_stride : b1 * q_stride].clone(),  # type: ignore[index]
            "v_q": joined_map["v_q"][b0 * q_stride : b1 * q_stride].clone(),  # type: ignore[index]
            "m_scale": joined_map["m_scale"][b0:b1].clone(),  # type: ignore[index]
            "v_scale": joined_map["v_scale"][b0:b1].clone(),  # type: ignore[index]
            "valid_numel": int(valid_numels[r]),
            "fp32_state": False,
        }
        k_full = joined_map.get("kahan_i8")
        if k_full is not None:
            row["kahan_i8"] = k_full[b0 * bs : b1 * bs].clone()
        out.append(row)
    return out


def reshard_4bit_state_direct(
    shards: Sequence[Mapping[str, Any]],
    *,
    total_numel: int,
    old_world: int,
    new_world: int,
    block_size: int = 128,
) -> list[dict[str, Any]]:
    """Direct `0-ULP` Block-128 slice reshard bypassing `ds_to_universal.py`."""
    n, ow, nw, bs = int(total_numel), int(old_world), int(new_world), int(block_size)
    if len(shards) != ow:
        raise ValueError(f"Expected {ow} shards, got {len(shards)}.")
    if not is_block128_divisible_reshard(n, ow, nw, bs):
        raise ValueError(f"non-divisible reshard: numel={n}, old_world={ow}, new_world={nw}, block={bs}.")
    total_blks = n // bs
    joined: dict[str, torch.Tensor | None] = {
        "m_q": _concat_key_blocks(shards, "m_q", n // 2),
        "v_q": _concat_key_blocks(shards, "v_q", n // 2),
        "m_scale": _concat_key_blocks(shards, "m_scale", total_blks),
        "v_scale": _concat_key_blocks(shards, "v_scale", total_blks),
        "kahan_i8": _concat_key_blocks(shards, "kahan_i8", n) if shards[0].get("kahan_i8") is not None else None,
    }
    valid_list = [n // nw] * nw
    return _slice_direct_shards(joined, nw, total_blks // nw, valid_list, bs)


def _dequant_joined_fp32(
    shards: Sequence[Mapping[str, Any]], total_numel: int, block_size: int, m_codebook: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n_blks = (int(total_numel) + int(block_size) - 1) // int(block_size)
    dev = shards[0]["m_q"].device
    m_fp32 = dequantize_table_block128(
        _concat_key_blocks(shards, "m_q", n_blks * (int(block_size) // 2)),
        _concat_key_blocks(shards, "m_scale", n_blks),
        make_codebook_tensor(m_codebook_levels(m_codebook), dev),
        n_blks * int(block_size),
        block_size=int(block_size),
    )[: int(total_numel)]
    v_fp32 = dequantize_table_block128(
        _concat_key_blocks(shards, "v_q", n_blks * (int(block_size) // 2)),
        _concat_key_blocks(shards, "v_scale", n_blks),
        make_codebook_tensor(DYN4_LEVELS_TUPLE, dev),
        n_blks * int(block_size),
        block_size=int(block_size),
    )[: int(total_numel)]
    k_full = _concat_key_blocks(shards, "kahan_i8", int(total_numel)) if shards[0].get("kahan_i8") is not None else None
    return m_fp32, v_fp32, k_full


def _rebin_slice_rtn(
    m_sl: torch.Tensor, v_sl: torch.Tensor, bs: int, m_codebook: str
) -> dict[str, Any]:
    valid = int(m_sl.numel())
    n_blks = (valid + bs - 1) // bs
    z_pad = torch.zeros(n_blks * bs - valid, dtype=torch.float32, device=m_sl.device)
    m_2d = torch.cat([m_sl, z_pad]).view(n_blks, bs)
    v_2d = torch.cat([v_sl, z_pad]).view(n_blks, bs).clamp(min=0.0)
    m_sc = torch.clamp(m_2d.abs().amax(dim=1), min=GUARDED_ABSMAX_EPS)
    v_sc = torch.clamp(v_2d.amax(dim=1), min=GUARDED_ABSMAX_EPS)
    q_m = quantize_m_rtn_codes(m_2d, (1.0 / m_sc).view(n_blks, 1), m_codebook)
    q_v = torch.argmin(
        ((v_2d / v_sc.view(n_blks, 1)).unsqueeze(-1) - make_codebook_tensor(DYN4_LEVELS_TUPLE, v_2d.device)).abs(),
        dim=-1,
    ).to(dtype=torch.uint8)
    return {
        "m_q": pack_uint4(q_m), "v_q": pack_uint4(q_v),
        "m_scale": m_sc, "v_scale": v_sc,
        "valid_numel": valid, "fp32_state": False, "lossy_rebin": True,
    }


def _reshard_aligned_padding(
    shards: Sequence[Mapping[str, Any]], total_numel: int, new_world: int, bs: int
) -> list[dict[str, Any]]:
    n, nw = int(total_numel), int(new_world)
    raw_part = (n + nw - 1) // nw
    new_part = ((raw_part + bs - 1) // bs) * bs
    new_blks = new_part // bs
    pad_blks = new_blks * nw
    src_blks = (n + bs - 1) // bs
    joined: dict[str, torch.Tensor | None] = {
        "m_q": _concat_key_blocks(shards, "m_q", src_blks * (bs // 2), pad_to=pad_blks * (bs // 2)),
        "v_q": _concat_key_blocks(shards, "v_q", src_blks * (bs // 2), pad_to=pad_blks * (bs // 2)),
        "m_scale": _concat_key_blocks(shards, "m_scale", src_blks, pad_to=pad_blks),
        "v_scale": _concat_key_blocks(shards, "v_scale", src_blks, pad_to=pad_blks),
        "kahan_i8": _concat_key_blocks(shards, "kahan_i8", n, pad_to=pad_blks * bs)
        if shards[0].get("kahan_i8") is not None else None,
    }
    valid_list = [max(0, min(new_part, n - r * new_part)) for r in range(nw)]
    return _slice_direct_shards(joined, nw, new_blks, valid_list, bs)


def _reshard_fp32_or_rebin(
    shards: Sequence[Mapping[str, Any]],
    total_numel: int,
    new_world: int,
    block_size: int,
    allow_lossy_rebin: bool,
    m_codebook: str,
) -> tuple[str, list[dict[str, Any]]]:
    m_fp32, v_fp32, k_full = _dequant_joined_fp32(shards, total_numel, block_size, m_codebook)
    part = (total_numel + new_world - 1) // new_world
    out: list[dict[str, Any]] = []
    for r in range(new_world):
        lo, hi = r * part, min(total_numel, (r + 1) * part)
        row = (
            _rebin_slice_rtn(m_fp32[lo:hi].clone(), v_fp32[lo:hi].clone(), block_size, m_codebook)
            if allow_lossy_rebin
            else {"m_fp32": m_fp32[lo:hi].clone(), "v_fp32": v_fp32[lo:hi].clone(), "valid_numel": hi - lo, "fp32_state": True}
        )
        if k_full is not None:
            row["kahan_i8"] = k_full[lo:hi].clone()
        out.append(row)
    return ("lossy_rebin_4bit" if allow_lossy_rebin else "fp32_streaming_lossless"), out


def reshard_4bit_state(
    shards: Sequence[Mapping[str, Any]],
    *,
    total_numel: int,
    old_world: int,
    new_world: int,
    block_size: int = 128,
    allow_lossy_rebin: bool = False,
    m_codebook: str = "nf4",
    zero_partition_alignment: int = 1,
) -> tuple[str, list[dict[str, Any]]]:
    """Reshard 4-bit ZeRO-3 optimizer state (`8->4` `0-ULP`; `4->3` lossless FP32 or opt-in rebin)."""
    if len(shards) != int(old_world):
        raise ValueError(f"Expected {old_world} shards, got {len(shards)}.")
    if is_block128_divisible_reshard(total_numel, old_world, new_world, block_size):
        return "direct_block128_0ulp", reshard_4bit_state_direct(
            shards, total_numel=total_numel, old_world=old_world, new_world=new_world, block_size=block_size
        )
    if int(zero_partition_alignment) == int(block_size) and int(total_numel) % int(block_size) == 0:
        return "aligned128_direct_0ulp", _reshard_aligned_padding(shards, int(total_numel), int(new_world), int(block_size))
    return _reshard_fp32_or_rebin(
        shards, int(total_numel), int(new_world), int(block_size), allow_lossy_rebin, m_codebook
    )


def _append_one_shard_header(
    header: dict[str, Any],
    plan: list[tuple[Path, str, str]],
    sp: Path,
    idx: int,
    cursor: int,
    allow_unsafe_pickle: bool,
    tensor_prefix: str,
) -> tuple[int, int]:
    obj = _load_pt_safe(sp, allow_unsafe_pickle=allow_unsafe_pickle)
    if not isinstance(obj, Mapping):
        raise ValueError(f"Expected mapping checkpoint at {sp}, got {type(obj).__name__}.")
    fp32_add = 0
    for k in sorted(obj.keys()):
        val = obj[k]
        if not isinstance(val, torch.Tensor):
            continue
        st_dt = _DTYPE_TO_ST.get(val.dtype)
        if st_dt is None:
            raise ValueError(f"Unsupported tensor dtype {val.dtype} for key {k!r}.")
        nbytes = int(val.numel()) * int(val.element_size())
        fp32_add += nbytes if val.dtype == torch.float32 else 0
        out_key = f"{tensor_prefix}shard{idx}.{k}"
        header[out_key] = {"dtype": st_dt, "shape": [int(d) for d in val.shape], "data_offsets": [cursor, cursor + nbytes]}
        plan.append((sp, str(k), out_key))
        cursor += nbytes
    return cursor, fp32_add


def _collect_shard_header(
    safe_inputs: Sequence[Path], *, allow_unsafe_pickle: bool, tensor_prefix: str
) -> tuple[dict[str, Any], list[tuple[Path, str, str]], int]:
    header: dict[str, Any] = {}
    plan: list[tuple[Path, str, str]] = []
    cursor, fp32_bytes = 0, 0
    for idx, sp in enumerate(safe_inputs):
        cursor, fp32_add = _append_one_shard_header(header, plan, sp, idx, cursor, allow_unsafe_pickle, tensor_prefix)
        fp32_bytes += fp32_add
    return header, plan, fp32_bytes


def _write_safetensors_stream(
    tmp_path: Path, hdr_bytes: bytes, plan: Sequence[tuple[Path, str, str]], allow_unsafe_pickle: bool
) -> None:
    cur_path: Path | None = None
    cur_obj: Mapping[str, Any] = {}
    with open(tmp_path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for sp, raw_key, _out_key in plan:
            if cur_path != sp:
                cur_obj = _load_pt_safe(sp, allow_unsafe_pickle=allow_unsafe_pickle)
                cur_path = sp
            t = cur_obj[raw_key].detach().contiguous().cpu()
            fh.write(b"" if t.numel() == 0 else ctypes.string_at(t.data_ptr(), t.numel() * t.element_size()))


def export_zero3_bf16_safetensors(
    shard_paths: Sequence[Path],
    out_path: Path,
    *,
    base_dir: Path | None = None,
    allow_unsafe_pickle: bool = False,
    tensor_prefix: str = "",
) -> dict[str, Any]:
    """Two-pass Zero-FP32-RAM SafeTensors exporter guarded by `_validate_safe_path`."""
    safe_out = _validate_safe_path(Path(out_path), "output", base_dir=base_dir)
    safe_in = [_validate_safe_path(Path(p), "input", base_dir=base_dir) for p in shard_paths]
    if not safe_in:
        raise ValueError("export_zero3_bf16_safetensors requires at least one shard path.")
    header, plan, fp32_bytes = _collect_shard_header(
        safe_in, allow_unsafe_pickle=allow_unsafe_pickle, tensor_prefix=tensor_prefix
    )
    safe_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = safe_out.with_name(f".{safe_out.name}.tmp.{os.getpid()}")
    try:
        hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        _write_safetensors_stream(tmp_path, hdr_bytes, plan, allow_unsafe_pickle)
        os.replace(tmp_path, safe_out)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return {"out_path": str(safe_out), "tensor_count": len(plan), "fp32_bytes_present": fp32_bytes, "zero_fp32_ram_cast": True}


def validate_muon_dion_zero3_route(
    orig_shape: tuple[int, ...],
    partition_numel: int,
    *,
    has_sharded_comm_hook: bool = False,
    use_dion_sharded: bool = False,
) -> tuple[bool, str]:
    """Enforce row-divisibility (`partition_numel % cols == 0`) for Muon/Dion under ZeRO-3."""
    if len(orig_shape) != 2:
        return False, "Non-2D tensor must use ZipSR-AdamW 1D / FP32 island route."
    cols = int(orig_shape[1])
    if cols <= 0 or int(partition_numel) % cols != 0:
        return (
            False,
            f"partition_numel={partition_numel} not divisible by cols={cols}; "
            "switch to FSDP2 or fall back to ZipSR-AdamW 1D path.",
        )
    if not has_sharded_comm_hook:
        return (
            False,
            "Missing cross-DP sharded orthogonal/low-rank comm hook; "
            "attach dion_sharded/muon_async_overlap or fall back to ZipSR-AdamW.",
        )
    return True, ("dion_sharded_row_aligned" if use_dion_sharded else "muon_row_aligned")


def register_reshard_subparser(subparsers: Any) -> None:
    """Register `zipsr-convert reshard-zero3` without modifying `convert_io.py`."""
    p = subparsers.add_parser("reshard-zero3", help="Reshard ZeRO-3 ZipSR 4-bit shards (bypass ds_to_universal).")
    p.add_argument("--shards", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--old-world", type=int, required=True)
    p.add_argument("--new-world", type=int, required=True)
    p.add_argument("--total-numel", type=int, required=True)
    p.add_argument("--zero-partition-alignment", type=int, default=1)
    p.add_argument("--allow-lossy-rebin", action="store_true")
    p.add_argument("--allow-unsafe-pickle", action="store_true")


def reshard_zero3_cli(args: Any) -> int:
    """CLI handler for `zipsr-convert reshard-zero3`."""
    out_dir = _validate_safe_path(Path(args.out), "output")
    shards = [_load_pt_safe(_validate_safe_path(Path(s), "input"), allow_unsafe_pickle=args.allow_unsafe_pickle) for s in args.shards]  # fmt: skip
    mode, resharded = reshard_4bit_state(
        shards, total_numel=args.total_numel, old_world=args.old_world, new_world=args.new_world,
        allow_lossy_rebin=args.allow_lossy_rebin, zero_partition_alignment=args.zero_partition_alignment,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for r, row in enumerate(resharded):
        torch.save(row, out_dir / f"shard_r{r}.pt")
    print(json.dumps({"mode": mode, "new_world": len(resharded), "out_dir": str(out_dir)}))
    return 0


__all__ = [
    "export_zero3_bf16_safetensors",
    "is_block128_divisible_reshard",
    "register_reshard_subparser",
    "reshard_4bit_state",
    "reshard_4bit_state_direct",
    "reshard_zero3_cli",
    "validate_muon_dion_zero3_route",
]
