# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Backend profile dataclass, env parsing, dtype guards, and 4-bit state extraction."""
from __future__ import annotations
import math
import os
import warnings
from dataclasses import dataclass
from typing import Any
import torch
from ..core.primitives import is_dtensor, is_xpu_bf16_supported, unwrap_local
from ..quant import DYN_SIGNED_LEVELS_TUPLE, WEIGHT_MODE_BF16_INT8_KAHAN, build_l1_tables, make_codebook_tensor, validate_m_codebook
_ALLOWED_PARAM_DTYPES = (torch.bfloat16, torch.float32)
_ALLOWED_GRAD_DTYPES = (torch.bfloat16, torch.float32)
_L1_TABLE_CACHE: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}
def _parse_positive_int_env(
    var_name: str, *, power_of_two: bool = False, max_value: int | None = None
) -> int | None:
    raw = os.environ.get(var_name)
    if raw is None or not raw.strip():
        return None
    s = raw.strip()
    try:
        val = int(s, 10)
    except ValueError as exc:
        raise ValueError(f"{var_name} must be a positive integer, got {raw!r}") from exc
    if val < 1:
        raise ValueError(f"{var_name} must be >= 1, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{var_name} must be <= {max_value}, got {val}")
    if power_of_two and (val & (val - 1)) != 0:
        raise ValueError(f"{var_name} must be a positive power of 2, got {val}")
    return val
@dataclass(frozen=True)
class BackendProfile:
    """Backend-specific Triton v3 launch defaults resolved from device architecture."""
    family: str
    num_warps: int
    num_stages: int
    blocks_per_program: int
    blocks_per_program_mt: int
    use_l1_lut: bool
    lut_cache_mod: str
    mt_max_numel: int
    waves_per_eu: int | None
    allow_maxnreg: bool
    tile_rows: int = 1
    launch_pdl: bool = False
    grf_mode: str | None = None
    widevec_block_elems: int = 0
def _validate_widevec_elems(val: int | None) -> int:
    if val is None or int(val) == 0:
        return 0
    v = int(val)
    if v not in (1024, 2048, 4096):
        raise ValueError(f"ZIPSR_TRITON_WIDEVEC_ELEMS must be 0, 1024, 2048, or 4096, got {val!r}")
    return v
def _read_widevec_env() -> tuple[int, bool | None]:
    raw_w = os.environ.get("ZIPSR_TRITON_WIDEVEC_ELEMS")
    w_val = 0 if (raw_w is None or not raw_w.strip()) else _validate_widevec_elems(int(raw_w.strip(), 10))
    raw_l = os.environ.get("ZIPSR_TRITON_USE_L1_LUT")
    if raw_l is None or not raw_l.strip():
        return w_val, None
    s = raw_l.strip()
    if s not in ("0", "1"):
        raise ValueError(f"ZIPSR_TRITON_USE_L1_LUT must be '0' or '1', got {raw_l!r}")
    return w_val, (s == "1")
def _validate_xpu_grf_mode(val: str | None) -> str | None:
    if val is None or not str(val).strip():
        return None
    s = str(val).strip()
    if s not in ("128", "256"):
        raise ValueError(f"ZIPSR_XPU_GRF_MODE must be '128' or '256', got {val!r}")
    return s
PVC_TUNING_ARMS: dict[str, dict[str, Any]] = {
    "A0": {"tile_rows": 1, "bpp": 4, "num_warps": 4, "grf_mode": None, "widevec_block_elems": 0, "debug": False},
    "A1": {"tile_rows": 1, "bpp": 4, "num_warps": 4, "grf_mode": None, "widevec_block_elems": 0, "debug": False},
    "A2": {"tile_rows": 4, "bpp": 16, "num_warps": 8, "grf_mode": "128", "widevec_block_elems": 1024, "debug": False},
    "A3": {"tile_rows": 8, "bpp": 32, "num_warps": 16, "grf_mode": "128", "widevec_block_elems": 2048, "debug": False},
    "A4": {"tile_rows": 8, "bpp": 32, "num_warps": 16, "grf_mode": "128", "widevec_block_elems": 4096, "debug": False},
    "A5": {"tile_rows": 8, "bpp": 32, "num_warps": 16, "grf_mode": "128", "widevec_block_elems": 4096, "debug": False},
}
def _detect_hip_family(device: torch.device) -> str:
    """Classify AMD ROCm GPU architecture from `gcnArchName`."""
    try:
        props = torch.cuda.get_device_properties(device)
        arch = str(getattr(props, "gcnArchName", "") or "").lower().split(":")[0]
    except Exception:
        return "hip_generic"
    if arch.startswith(("gfx11", "gfx12")):
        return "rdna34"
    if arch.startswith("gfx95"):
        return "cdna4"
    if arch.startswith("gfx94"):
        return "cdna3"
    if arch.startswith("gfx90"):
        return "cdna2"
    return "hip_generic"
def _validate_tile_rows(val: int | None) -> int | None:
    if val is None:
        return None
    if val not in (1, 4, 8):
        raise ValueError(f"ZIPSR_TRITON_TILE_ROWS must be one of (1, 4, 8), got {val}")
    return val
def _read_triton_env(
    dev: torch.device, hip_ver: Any
) -> tuple[int | None, int | None, int | None, int | None]:
    max_warps = 16 if (dev.type == "cuda" and hip_ver is not None and _detect_hip_family(dev) in ("cdna2", "cdna3", "cdna4")) else 32  # fmt: skip
    return (
        _parse_positive_int_env("ZIPSR_TRITON_NUM_WARPS", power_of_two=True, max_value=max_warps),
        _parse_positive_int_env("ZIPSR_TRITON_NUM_STAGES", max_value=16),
        _parse_positive_int_env("ZIPSR_TRITON_BPP", max_value=64),
        _validate_tile_rows(_parse_positive_int_env("ZIPSR_TRITON_TILE_ROWS", power_of_two=True, max_value=8)),  # fmt: skip
    )
def resolve_effective_tile_rows(
    prof: BackendProfile,
    eff_bpp: int,
    eff_warps: int,
    epilogue: int,
    *,
    requested_tile_rows: int | None = None,
    is_moe3d: bool = False,
) -> tuple[int, int]:
    """Return `(tile_rows, num_warps)` obeying W2-1 pairing, divisibility, and epilogue guards."""
    tr = prof.tile_rows if requested_tile_rows is None else _validate_tile_rows(int(requested_tile_rows))
    eff_tr = 1 if tr is None else int(tr)
    if is_moe3d or int(epilogue) not in (0, 3):
        return 1, (1 if prof.tile_rows > 1 and eff_warps == prof.num_warps else eff_warps)
    if eff_warps <= 1:
        return 1, max(1, int(eff_warps))
    if eff_tr > 1 and (int(eff_bpp) < eff_tr or (int(eff_bpp) % eff_tr) != 0):
        return 1, (1 if prof.tile_rows > 1 and eff_warps == prof.num_warps else eff_warps)
    return eff_tr, int(eff_warps)
def build_zipsr_v3_l1_tables(
    device: torch.device | str,
    m_codebook: str = "nf4",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build or fetch cached 256 B L1 codebook tables `(packed_f32_tbl, sqrt_pair_u64_tbl)`."""
    cb = validate_m_codebook(m_codebook)
    dev = torch.device(device)
    key: tuple[Any, ...] = (dev.type, dev.index) if cb == "nf4" else (dev.type, dev.index, cb)
    cached = _L1_TABLE_CACHE.get(key)
    if cached is not None and cached[0].device == dev:
        return cached
    tables = build_l1_tables(dev)
    if cb == "dyn_signed":
        packed_ds = tables[0].clone()
        packed_ds[0:16] = make_codebook_tensor(DYN_SIGNED_LEVELS_TUPLE, dev)
        tables = (packed_ds, tables[1])
    _L1_TABLE_CACHE[key] = tables
    return tables
def validate_triton_kernel_dtypes(
    param: torch.Tensor,
    grad: torch.Tensor,
    *,
    strict: bool = False,
) -> bool:
    """Validate parameter and gradient dtypes accepted by the Triton v3 kernels."""
    ok = param.dtype in _ALLOWED_PARAM_DTYPES and grad.dtype in _ALLOWED_GRAD_DTYPES
    if not ok:
        if strict:
            raise TypeError(
                f"ZipSR Triton v3 supports BF16/FP32 only, got param={param.dtype}, grad={grad.dtype}"
            )
        return False
    if param.device.type == "xpu" and (
        param.dtype == torch.bfloat16 or grad.dtype == torch.bfloat16
    ):
        if not is_xpu_bf16_supported(param.device):
            if strict:
                raise RuntimeError(
                    "Intel XPU device does not report BF16 support (torch.xpu.is_bf16_supported() == False)."
                )
            return False
    return True
def normalize_cautious_max_scale(val: float | None) -> float:
    """Convert optional `cautious_max_scale` to Triton `tl.constexpr` float (`0.0` = unbounded)."""
    if val is None:
        return 0.0
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"cautious_max_scale must be finite and >= 1.0 or None, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 1.0:
        raise ValueError(f"cautious_max_scale must be finite and >= 1.0, got {val!r}")
    return fval
def warn_triton_dtype_fallback_once(
    optimizer: Any,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    *,
    stacklevel: int = 6,
) -> None:
    """Emit at most one `UserWarning` per optimizer instance when Triton skips unsupported dtypes."""
    if getattr(optimizer, "_warned_dtype_fallback", False):
        return
    optimizer._warned_dtype_fallback = True
    if p_local.dtype == torch.float16 or g_local.dtype == torch.float16:
        msg = (
            f"ZipSRAdamW: torch.float16 tensor(s) (param={p_local.dtype}, grad={g_local.dtype}) "
            "skip fused Triton v3 kernels and fall back to PyTorch eager step_cpu.py "
            "(higher memory/latency); cast to torch.bfloat16 or torch.float32 for Triton."
        )
    else:
        msg = (
            "Falling back to PyTorch eager path for unsupported Triton dtypes "
            f"param={p_local.dtype}, grad={g_local.dtype}."
        )
    warnings.warn(msg, UserWarning, stacklevel=stacklevel)
def supports_cvt_rs_bf16x2(
    device: torch.device | str,
    *,
    capability: tuple[int, int] | None = None,
    ptx_version: tuple[int, int] | None = None,
) -> bool:
    """Exact LLVM NVPTX guard: `sm_100a/103a/107a` + `PTX >= 8.7` (explicitly excludes `sm_120a`)."""
    dev = torch.device(device)
    if dev.type != "cuda" or getattr(torch.version, "hip", None) is not None or ptx_version is None:
        return False
    if (int(ptx_version[0]), int(ptx_version[1])) < (8, 7):
        return False
    cap = capability if capability is not None else (tuple(int(x) for x in torch.cuda.get_device_capability(dev)[:2]) if torch.cuda.is_available() else (0, 0))  # fmt: skip
    return int(cap[0]) == 10 and int(cap[1]) in (0, 3, 7)
def is_triton_pdl_safe(
    device: torch.device | str,
    *,
    warp_specialize: bool = False,
    triton_version: str | None = None,
    capability: tuple[int, int] | None = None,
    num_stages: int = 1,
    has_gdc_pair: bool = False,
) -> bool:
    """Return True iff Triton PDL is safe (CUDA SM90+, Triton >= 3.8, env enabled, GDC paired)."""
    del num_stages
    if os.environ.get("ZIPSR_DISABLE_TRITON_PDL") == "1" or not has_gdc_pair:
        return False
    dev = torch.device(device)
    if warp_specialize or dev.type != "cuda" or getattr(torch.version, "hip", None) is not None:
        return False
    if capability is None:
        if not torch.cuda.is_available():
            return False
        try:
            cap = tuple(int(x) for x in torch.cuda.get_device_capability(dev)[:2])
        except Exception:
            return False
    else:
        cap = (int(capability[0]), int(capability[1]))
    if cap < (9, 0):
        return False
    if triton_version is not None:
        ver_str = triton_version
    else:
        try:
            import triton as _tr
            ver_str = str(getattr(_tr, "__version__", ""))
        except ImportError:
            ver_str = ""
    try:
        parts = str(ver_str).strip().split("+")[0].split(".")
        t_maj, t_min = int(parts[0]), int("".join(c for c in parts[1][:3] if c.isdigit()) or "")
    except Exception:
        return False
    return (t_maj, t_min) >= (3, 8)
def _is_compiling() -> bool:
    return bool(
        hasattr(torch, "compiler")
        and hasattr(torch.compiler, "is_compiling")
        and torch.compiler.is_compiling()
    )
def extract_and_validate_4bit_state(
    st: dict[str, Any], state_format: str, p_plain: torch.Tensor, *,
    weight_mode: int, alloc_kahan_shape: tuple[int, ...] | None = None,
    allow_sharded: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:  # fmt: skip
    """Extract `(m_q, m_scale, v_q, v_scale, kahan)` for packed or subclass state."""
    from ..core.primitives import is_shard_placement
    def _unw(t: torch.Tensor, nm: str) -> torch.Tensor:
        if not allow_sharded and is_dtensor(t) and any(is_shard_placement(pl) for pl in getattr(t, "placements", ())):  # fmt: skip
            raise ValueError(f"Sharded DTensor {nm!r} rejected; pass allow_sharded_dtensor=True.")
        return unwrap_local(t)
    if state_format == "subclass":
        from ..core.state_subclass import is_zipsr_state_4bit
        m_o, v_o = _unw(st["exp_avg"], "exp_avg"), _unw(st["exp_avg_sq"], "exp_avg_sq")
        if not is_zipsr_state_4bit(m_o) or not is_zipsr_state_4bit(v_o):
            raise TypeError("state_format='subclass' requires ZipSRState4Bit for exp_avg and exp_avg_sq")  # fmt: skip
        m_q, m_sc, v_q, v_sc = m_o.codes, m_o.scale, v_o.codes, v_o.scale
    else:
        m_q, m_sc = _unw(st["m_q"], "m_q"), _unw(st["m_scale"], "m_scale")
        v_q, v_sc = _unw(st["v_q"], "v_q"), _unw(st["v_scale"], "v_scale")
    k_raw = st.get("kahan_i8")
    if k_raw is None and int(weight_mode) == WEIGHT_MODE_BF16_INT8_KAHAN and alloc_kahan_shape is not None:  # fmt: skip
        k_raw = torch.zeros_like(p_plain, dtype=torch.int8) if alloc_kahan_shape == tuple(p_plain.shape) else torch.zeros(alloc_kahan_shape, dtype=torch.int8, device=p_plain.device)  # fmt: skip
        st["kahan_i8"] = k_raw
    k_plain = _unw(k_raw, "kahan_i8") if k_raw is not None else None
    return m_q, m_sc, v_q, v_sc, k_plain


def scan_zebin_spills(asm: dict[str, Any]) -> tuple[int, list[str]]:
    """Inspect Intel XPU `ze_info` (dict/str/bytes) or `zebin` bytes for `spill_size > 0`."""
    import re
    ze_src = asm.get("ze_info")
    if isinstance(ze_src, dict):
        sz = int(ze_src.get("spill_size", 0) or 0)
        return (sz, [f"zebin_spill_size={sz}"]) if sz > 0 else (0, [])
    ze_raw = ze_src if isinstance(ze_src, (str, bytes, bytearray)) else asm.get("zebin")
    ze_txt = ze_raw.decode("latin-1") if isinstance(ze_raw, (bytes, bytearray)) else (ze_raw if isinstance(ze_raw, str) else "")
    max_sz, issues = 0, []
    for match in re.finditer(r"spill_size[\"']?\s*[:=]\s*(\d+)", ze_txt):
        if (sz := int(match.group(1))) > 0:
            max_sz = max(max_sz, sz)
            issues.append(f"zebin_spill_size={sz}")
    return max_sz, issues
