# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""MoE backend allow/deny guards, vLLM StaticBufferPool probes, and bounded zstd1 codecs."""
from __future__ import annotations
import io
import re
import shutil
import subprocess
import threading
import time
from typing import Any
import torch
from .zdr_guards import check_model_eplb_and_aliases, check_offload_map_and_draft_lock
CHECKPOINT_LAYOUT: str = "checkpoint_layout"
REPACKED_MOE_LAYOUT: str = "repacked_moe"
_ALLOWED_MOE_BACKENDS: frozenset[str] = frozenset(
    {"TRITON", "BATCHED_TRITON", "CHECKPOINT_LAYOUT", "UNFUSED"}
)
_BLOCKED_BACKEND_SUBSTRS: tuple[str, ...] = (
    "CUTEDSL",
    "TRTLLM",
    "CUTLASS",
    "MARLIN",
    "DEEPGEMM",
    "DEEP_GEMM",
    "FLASHINFER",
    "REPACK",
    "AITER",
    "EPLB",
    "ONLINE_QUANT",
    "HUMMING",
    "FLYDSL",
    "MOONEP",
    "VLLM_CUTLASS",
    "ROCM_AITER",
)
_BLOCKED_BACKEND_EXACT_TOKENS: frozenset[str] = frozenset({"CPU", "XPU", "OOT", "HPC", "MONE"})
REPACKED_MOE_BACKENDS: frozenset[str] = frozenset(
    {
        "FLASHINFER_CUTEDSL",
        "FLASHINFER_MOE_EP_CUTEDSL",
        "FLASHINFER_TRTLLM",
        "FLASHINFER_CUTLASS",
        "CUTLASS_REPACKED",
        "VLLM_CUTLASS",
        "MARLIN",
        "MARLIN_FP8",
        "DEEPGEMM",
        "DEEPGEMM_FP8",
        "DEEP_GEMM",
        "HOPPER_CUTEDSL",
        "HUMMING",
        "FLYDSL",
        "MOONEP",
        "HPC",
        "MONE",
        "ROCM_AITER",
        "AITER_MEGA_MOE",
        "AITER_FLYDSL_MXFP4_BF16",
        "CPU",
        "XPU",
        "OOT",
    }
)
_UNSAFE_REPACKED_MOE_BACKENDS: frozenset[str] = frozenset(
    {
        "FLASHINFER_CUTEDSL",
        "FLASHINFER_CUTLASS",
        "FLASHINFER_TRTLLM",
        "AITER",
    }
)
def _norm_moe_backend(val: Any) -> str:
    """Normalize MoE backend names (strip, upper, collapse delimiters to underscores)."""
    if val is None:
        return ""
    s = str(val).strip().upper()
    if not s:
        return ""
    return re.sub(r"[\s./:\\-]+", "_", s)
def _is_blocked_moe_backend(norm: str) -> bool:
    """Return True if a normalized MoE backend is repacked or unsafe for sparse delta sync."""
    if not norm:
        return False
    return (
        norm in _UNSAFE_REPACKED_MOE_BACKENDS
        or norm in REPACKED_MOE_BACKENDS
        or any(tok in norm for tok in _BLOCKED_BACKEND_SUBSTRS)
        or bool(set(norm.split("_")) & _BLOCKED_BACKEND_EXACT_TOKENS)
    )
def _inspect_static_buffer_pool_node(label: str, obj: Any) -> str:
    cname = type(obj).__name__
    if "StaticBufferPool" in cname:
        return f"{label}:type={cname}"
    og = getattr(obj, "offload_group_size", None)
    if isinstance(og, int) and not isinstance(og, bool) and og > 0:
        return f"{label}.offload_group_size={og}"
    extra_hit = check_offload_map_and_draft_lock(label, obj)
    if extra_hit:
        return extra_hit
    for attr in ("pool", "buffer_pool", "static_buffer_pool"):
        sub = getattr(obj, attr, None)
        if sub is not None and "StaticBufferPool" in type(sub).__name__:
            return f"{label}.{attr}:type={type(sub).__name__}"
    if callable(getattr(obj, "named_parameters", None)):
        for _pn, p in obj.named_parameters():
            p_og = getattr(p, "offload_group_size", 0)
            if p_og and int(p_og) > 0:
                return f"{label}.param.offload_group_size={int(p_og)}"
            if getattr(p, "_cpu_storage", None) is not None:
                return f"{label}.param._cpu_storage"
            pool_h = getattr(p, "_static_buffer_pool", None) or getattr(p, "_prefetch_pool", None)
            if pool_h is not None or "StaticBufferPool" in type(getattr(p, "_offload_pool", None)).__name__:
                return f"{label}.param:StaticBufferPool"
    return ""
def detect_vllm_static_buffer_pool_offload(
    engine: Any = None, model: Any | None = None
) -> tuple[bool, str]:
    """Detect vLLM StaticBufferPool / offload_group_size > 0 prefetch offload via reflection."""
    cfg_attrs = ("vllm_config", "offload_config", "cache_config", "model_config", "parallel_config", "engine_args", "model_runner", "model_executor", "driver_worker", "offloader", "weight_offloader", "model")
    seen: set[int] = set()
    stack: list[tuple[str, Any]] = []
    if engine is not None:
        stack.append(("engine", engine))
        if (eng_inner := getattr(engine, "llm_engine", None)) is not None:
            stack.append(("llm_engine", eng_inner))
    if model is not None:
        stack.append(("model", model))
    while stack:
        label, obj = stack.pop()
        if obj is None or isinstance(obj, (str, bytes, int, float, bool, torch.Tensor)) or id(obj) in seen:
            continue
        seen.add(id(obj))
        if (hit := _inspect_static_buffer_pool_node(label, obj)):
            return True, hit
        for attr in cfg_attrs:
            child = getattr(obj, attr, None)
            if child is not None and id(child) not in seen:
                stack.append((f"{label}.{attr}", child))
    return False, ""
def assert_vllm_static_buffer_pool_safe(
    engine: Any = None, model: Any | None = None, *, context: str = "ZipSRWeightSync"
) -> None:
    """Unconditionally fail closed on vLLM StaticBufferPool / offload_group_size > 0 offload."""
    bad, detail = detect_vllm_static_buffer_pool_offload(engine, model)
    if bad:
        raise RuntimeError(
            f"{context} refused unsafe vLLM StaticBufferPool prefetch offload ({detail}): "
            "in-place reload risks stale prefetch slots, process_weights_after_loading layout "
            "reordering mismatches, and ring-slot aliasing; bare CPU-storage writes are forbidden. "
            "Use --cpu-offload-gb (with offload_group_size=0) for online RLVR weight sync and "
            "verify step-0 reload parity via numdiff-kit weights_sha256."
        )
def check_sparse_plannable(
    moe_backend: str | None = None,
    *,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    model: Any | None = None,
    engine: Any | None = None,
) -> tuple[bool, str]:
    """Fail-closed vLLM/SGLang `SparsePlan` layout guard matching `formal/AsyncDeltaSync.tla`."""
    if layout != CHECKPOINT_LAYOUT:
        return False, f"unsupported_layout:{layout}"
    norm = _norm_moe_backend(moe_backend)
    if _is_blocked_moe_backend(norm):
        return False, f"repacked_moe_backend:{norm}"
    if is_moe and not use_load_plan:
        return False, "use_load_plan_required_for_moe"
    if is_moe and norm not in _ALLOWED_MOE_BACKENDS:
        return False, f"unverified_moe_backend:{norm or 'NONE'}"
    off_bad, off_detail = detect_vllm_static_buffer_pool_offload(engine, model)
    if off_bad:
        return False, f"vllm_static_buffer_pool_offload:{off_detail}"
    if model is None:
        return True, "ok"
    bad_reason = check_model_eplb_and_aliases(model, use_load_plan=use_load_plan)
    if bad_reason:
        return False, bad_reason
    return _check_vllm_sparse_plannable(model)
def _check_vllm_sparse_plannable(model: Any) -> tuple[bool, str]:
    try:
        from vllm.model_executor.model_loader.reload.plan import check_sparse_plannable as _vllm_chk
    except ImportError:
        return True, "ok"
    if not callable(_vllm_chk):
        return True, "ok"
    try:
        res = _vllm_chk(model)
    except Exception as exc:
        return False, f"vllm_check_sparse_plannable_error:{type(exc).__name__}"
    if isinstance(res, tuple) and len(res) == 2 and not bool(res[0]):
        return False, f"vllm_check_sparse_plannable:{res[1]}"
    if not isinstance(res, tuple) and res is not None and not bool(res):
        return False, "vllm_check_sparse_plannable:false"
    return True, "ok"
def compress_delta_zstd1(raw_bytes: bytes) -> bytes:
    """Compress raw delta stream using `zstd -1` (optional `zstandard` pkg or system `zstd` CLI)."""
    try:
        zstd_mod = __import__("zstandard")
        return bytes(zstd_mod.ZstdCompressor(level=1).compress(raw_bytes))
    except ImportError as exc:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is None:
            raise RuntimeError("Neither python 'zstandard' nor 'zstd' CLI is available.") from exc
        res = subprocess.run(
            [zstd_bin, "-1", "-q", "-c", f"--stream-size={len(raw_bytes)}"],
            input=raw_bytes,
            capture_output=True,
            check=True,
            timeout=30.0,
        )
        return res.stdout
def _read_stream_bounded(stream: Any, limit: int, deadline: float, timeout_s: float, label: str, on_abort: Any = None) -> bytes:
    out = bytearray()
    while True:
        if time.monotonic() > deadline:
            if on_abort is not None:
                on_abort()
            raise TimeoutError(f"{label} decompression exceeded {timeout_s}s timeout.")
        chunk = stream.read(65536)
        if not chunk:
            return bytes(out)
        if len(out) + len(chunk) > limit:
            if on_abort is not None:
                on_abort()
            raise ValueError(f"{label} output exceeded max_output_bytes={limit}.")
        out.extend(chunk)
def _decompress_zstd_cli(blob: bytes, limit: int, deadline: float, timeout_s: float, exc: ImportError) -> bytes:
    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        raise RuntimeError("Neither python 'zstandard' nor 'zstd' CLI is available.") from exc
    proc = subprocess.Popen([zstd_bin, "-d", "-q", "-c"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    def _feed() -> None:
        try:
            assert proc.stdin is not None
            proc.stdin.write(blob)
        except BrokenPipeError:
            pass
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
    writer = threading.Thread(target=_feed, daemon=True)
    writer.start()
    try:
        assert proc.stdout is not None
        data = _read_stream_bounded(proc.stdout, limit, deadline, timeout_s, "zstd CLI", proc.kill)
        rc = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        if rc != 0:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"zstd CLI failed (rc={rc}): {err.strip()}")
        return data
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        writer.join(timeout=2.0)
def decompress_delta_zstd1(blob: bytes, *, max_output_bytes: int = 256 * 1024 * 1024, timeout_s: float = 30.0) -> bytes:
    """Bounded `zstd -1` decompression protecting against zip-bombs and hung CLI pipes."""
    limit = int(max_output_bytes)
    if limit <= 0:
        raise ValueError(f"max_output_bytes must be > 0, got {max_output_bytes}")
    deadline = time.monotonic() + float(timeout_s)
    try:
        zstd_mod = __import__("zstandard")
    except ImportError as exc:
        return _decompress_zstd_cli(blob, limit, deadline, timeout_s, exc)
    with zstd_mod.ZstdDecompressor().stream_reader(io.BytesIO(blob)) as reader:
        return _read_stream_bounded(reader, limit, deadline, timeout_s, "zstd")
