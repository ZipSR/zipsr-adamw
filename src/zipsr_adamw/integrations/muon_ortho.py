# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""3D batched Polar Express / NS-5 orthogonalization, FSDP2 global-shape bucketing, and NorMuon.
Implements `arXiv:2505.16932v5` (standard two-enum Polar Express plus optional prebaked `1.02`
`smooth_knee_8bit_1p02` / `smooth_knee_6bit_1p02` enums; FP16 forbidden, zero double division,
4-bit variant intentionally omitted) and `arXiv:2510.05491v1` (post-orthogonalization NorMuon).
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal
import torch
import torch.distributed as dist

from ..runtime.memory_bounds import DEFAULT_MUON_ORTHO_BUCKET_BYTES, resolve_max_ortho_bucket_bytes
from .muon_ortho_tight import (
    pe_loop_reuse_gram0,
    resolve_polar_express_coeffs_strict,
    schatten4_prenorm_and_gram0,
    streaming_frobenius_norm,
    validate_ortho_steps_contract,
)
# Strict two-enum Polar Express coefficients (arXiv:2505.16932v5).
# NEVER divide nanochat_prebaked_1p02 a second time by 1.01 or 1.02.
POLAR_EXPRESS_COEFFS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "nanochat_prebaked_1p02": (
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739, -2.808917465908714, 0.5000178451051316),
        (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
        (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ),
    "paper_v5_1p01_unbuffered_last": (
        (8.205160414005574, -22.901934987056048, 16.460724910180314),
        (4.066395159942775, -2.861154086755143, 0.518399522669474),
        (3.909594904437915, -2.823351735039516, 0.525036976939003),
        (3.285564017198615, -2.415301959635945, 0.485294065527909),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    ),
    # Optional prebaked 1.02 smooth-knee coefficients (NEVER divide a second time; 4-bit held).
    "smooth_knee_8bit_1p02": (
        (5.16914933670535, -5.458679604344805, 0.7152506578368151),
        (4.220687660909013, -2.789131269816539, 0.5063764415977041),
        (2.375027047114492, -0.8977290981985204, 0.11991167167196295),
        (2.5788511291265164, -1.127670075384295, 0.09549050476844934),
        (2.2450830580065575, -1.5845122306118162, 0.3922058448115416),
    ),
    "smooth_knee_6bit_1p02": (
        (6.34646874301518, -12.843894068332762, 8.358881275785349),
        (1.7259322894870215, -0.9752680919831803, 0.16127647551032584),
        (2.138448662767934, 0.0020910318944648756, -1.5041434836500984),
        (1.4487628847153646, -1.8494137231463088, 0.7101523491141057),
        (3.5362270281033847, -1.7555261026555669, -18.020838133970628),
    ),
}
_NS5_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
DEFAULT_MAX_BUCKET_BYTES: int | Literal["auto"] = "auto"
DEFAULT_MAX_BUCKET_BATCH: int = 64
def probe_groups_free_vram_bytes(groups: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> int | None:
    """Best-effort live free VRAM query via `mem_get_info` (`cuda`/`xpu`); `None` on CPU."""
    for grp in groups:
        for p in grp.get("params", ()) if isinstance(grp, dict) else ():
            dev = getattr(p, "device", None)
            if dev is None or dev.type not in ("cuda", "xpu"):
                continue
            mod = getattr(torch, "xpu" if dev.type == "xpu" else "cuda", None)
            info_fn = getattr(mod, "mem_get_info", None)
            if not callable(info_fn):
                continue
            try:
                free_b = info_fn(dev)[0]
                return int(free_b)
            except Exception:
                continue
    return None
def validate_ortho_dtype(work_dtype: torch.dtype | str) -> torch.dtype:
    """Resolve and enforce BF16/FP32-only Polar Express work dtype (hard-forbid FP16)."""
    if isinstance(work_dtype, str):
        mapping = {
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "float16": torch.float16,
        }
        if work_dtype not in mapping:
            raise ValueError(f"Unsupported ortho work_dtype={work_dtype!r}")
        dt = mapping[work_dtype]
    else:
        dt = work_dtype
    if dt == torch.float16:
        raise ValueError(
            "Polar Express forbids float16 due to exponent overflow; use bfloat16 or float32."
        )
    if dt not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Polar Express requires bfloat16 or float32, got {dt}.")
    return dt
def validate_muon_ortho_steps(ortho_method: str, variant: str, steps: int) -> int:
    """Validate `(ortho_method, variant, steps)` eagerly (fail-fast in `__init__`)."""
    return validate_ortho_steps_contract(ortho_method, variant, steps, POLAR_EXPRESS_COEFFS)
def _get_coeffs(
    ortho_method: str, variant: str, steps: int
) -> tuple[tuple[float, float, float], ...]:
    if ortho_method not in ("polar_express", "ns5"):
        raise ValueError(f"Unsupported ortho_method={ortho_method!r}")
    if variant not in POLAR_EXPRESS_COEFFS:
        raise ValueError(f"Unsupported polar_express_variant={variant!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or int(steps) < 1:
        raise ValueError(f"ortho_steps must be a positive int, got {steps!r}")
    n = int(steps)
    if ortho_method == "polar_express":
        return resolve_polar_express_coeffs_strict(variant, n, POLAR_EXPRESS_COEFFS)
    return (_NS5_COEFFS,) * n
def _pe_loop(
    x: torch.Tensor, coeffs: tuple[tuple[float, float, float], ...], w_dt: torch.dtype, *, syrk_mode: str | None = None
) -> torch.Tensor:
    return pe_loop_reuse_gram0(x, None, coeffs, w_dt, syrk_mode=syrk_mode)
_AURORA_ZERO_EPS: float = 1e-8
_AURORA_DAMP_MAX: float = 4.0
def _aurora_diag_stage2_f32(x_mid_f32: torch.Tensor, active_mask: torch.Tensor, *, tall: bool) -> torch.Tensor:
    """Aurora Alg. 3 Stage-2 damped re-balancing with operator norm <= 1.0 (`[BG-STA-STAGE2-OPNORM]`)."""
    row_norm_dim, row_idx_dim = (-2, -1) if tall else (-1, -2)
    mask_t = active_mask.transpose(1, 2) if tall else active_mask
    r1 = torch.sqrt(x_mid_f32.square().sum(dim=row_norm_dim, keepdim=True))
    act = mask_t & (r1 > _AURORA_ZERO_EPS)
    act_f = act.to(dtype=torch.float32)
    cnt = torch.clamp(act_f.sum(dim=row_idx_dim, keepdim=True), min=1.0)
    r1_rms = torch.sqrt(torch.clamp((r1.square() * act_f).sum(dim=row_idx_dim, keepdim=True) / cnt, min=1e-16))
    d2_cap = torch.where(act, torch.clamp(torch.sqrt(r1_rms / torch.clamp(r1, min=_AURORA_ZERO_EPS)), max=_AURORA_DAMP_MAX), 0.0)
    d2_max = torch.clamp(d2_cap.amax(dim=row_idx_dim, keepdim=True), min=_AURORA_ZERO_EPS)
    return x_mid_f32 * (d2_cap / d2_max)
def _aurora_diag_step1_f32(m32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r0 = torch.sqrt(m32.square().sum(dim=-1, keepdim=True))
    active_mask = r0 > _AURORA_ZERO_EPS
    return m32 * torch.where(active_mask, 1.0 / torch.clamp(r0, min=_AURORA_ZERO_EPS), 0.0), active_mask
def _run_pe_reuse_core(
    x_view: torch.Tensor, w_dt: torch.dtype, coeffs: tuple[tuple[float, float, float], ...], *,
    ortho_method: str, active_mask: torch.Tensor | None, tall: bool,
    use_frob: bool, eps: float, in_place_input: bool,
) -> torch.Tensor:
    g_shape = (int(x_view.shape[0]), int(x_view.shape[1]), int(x_view.shape[1]))
    buf_x = x_view if (in_place_input and active_mask is None and not tall and x_view.dtype == w_dt and x_view.is_contiguous()) else torch.empty(x_view.shape, dtype=w_dt, device=x_view.device)
    buf_g = torch.empty(g_shape, dtype=w_dt, device=x_view.device)
    if use_frob:
        inv_frob = (1.0 / (streaming_frobenius_norm(x_view) + float(eps))).to(dtype=w_dt)
        buf_x.copy_(x_view)
        x0, gram0 = buf_x.mul_(inv_frob), None
    else:
        x0, gram0 = schatten4_prenorm_and_gram0(x_view, w_dt, is_pe=(ortho_method == "polar_express"), buf_x=buf_x, buf_g=buf_g)
    if active_mask is not None and len(coeffs) > 1:
        # [BG-STA-STAGE2-OPNORM]: NO second Frobenius norm before coeffs[s1:].
        s1 = min(2, max(1, len(coeffs) - 1))
        mid = _aurora_diag_stage2_f32(pe_loop_reuse_gram0(x0, gram0, coeffs[:s1], w_dt, buf_g=buf_g).to(dtype=torch.float32), active_mask, tall=tall).to(dtype=w_dt)
        return pe_loop_reuse_gram0(mid, None, coeffs[s1:], w_dt, buf_g=buf_g)
    return pe_loop_reuse_gram0(x0, gram0, coeffs, w_dt, buf_g=buf_g)
def batched_polar_express_3d(
    mats: torch.Tensor,
    *,
    ortho_method: str = "polar_express",
    variant: str = "nanochat_prebaked_1p02",
    steps: int = 5,
    work_dtype: torch.dtype | str = torch.bfloat16,
    ortho_precond: str = "none",
    norm_mode: str | None = None,
    eps: float = 1e-7,
    in_place_input: bool = False,
) -> torch.Tensor:
    """3D batched Polar Express or NS-5 orthogonalization over `[B, R, C]` via `torch.bmm`."""
    if mats.ndim != 3 or mats.dtype == torch.float16:
        raise ValueError(f"Expected 3D non-float16 tensor, got {tuple(mats.shape)} {mats.dtype}")
    if ortho_precond not in ("none", "aurora_diag"):
        raise ValueError(f"Unsupported ortho_precond={ortho_precond!r}; expected 'none' or 'aurora_diag'.")
    if norm_mode not in (None, "frobenius", "schatten4"):
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}; expected None, 'frobenius', or 'schatten4'.")
    x_in, active_mask = _aurora_diag_step1_f32(mats.to(dtype=torch.float32)) if ortho_precond == "aurora_diag" else (mats, None)
    tall = int(mats.shape[1]) > int(mats.shape[2])
    use_frob = (norm_mode or ("schatten4" if ortho_method == "polar_express" else "frobenius")) == "frobenius"
    x = _run_pe_reuse_core(
        x_in.transpose(1, 2) if tall else x_in, validate_ortho_dtype(work_dtype), _get_coeffs(ortho_method, variant, steps),
        ortho_method=ortho_method, active_mask=active_mask, tall=tall, use_frob=use_frob, eps=eps, in_place_input=in_place_input,
    )
    return (x.transpose(1, 2) if tall else x).to(dtype=mats.dtype).contiguous()
def polar_express_2d(
    mat: torch.Tensor,
    *,
    ortho_method: str = "polar_express",
    variant: str = "nanochat_prebaked_1p02",
    steps: int = 5,
    work_dtype: torch.dtype | str = torch.bfloat16,
    ortho_precond: str = "none",
    norm_mode: str | None = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    """2D Polar Express or NS-5 orthogonalization (delegates to `batched_polar_express_3d`)."""
    if mat.ndim != 2:
        raise ValueError(f"polar_express_2d expects 2D tensor, got {tuple(mat.shape)}")
    return batched_polar_express_3d(
        mat.unsqueeze(0),
        ortho_method=ortho_method,
        variant=variant,
        steps=steps,
        work_dtype=work_dtype,
        ortho_precond=ortho_precond,
        norm_mode=norm_mode,
        eps=eps,
    ).squeeze(0)
@dataclass(frozen=True)
class OrthoBucketItem:
    key: tuple[Any, ...]
    param: torch.Tensor
    upd_local: torch.Tensor
def _placement_sig(p: torch.Tensor) -> str:
    if hasattr(p, "placements"):
        return ",".join(repr(pl) for pl in p.placements)
    return "local"
def resolve_effective_ortho_batch(
    req_bucket_bytes: int | Literal["auto"],
    requested_batch: int,
    resolved_bucket_bytes: int,
) -> int:
    """Auto-promote legacy `16` batch default to `64` when `"auto"` unlocks `> 128 MiB`."""
    if (
        isinstance(req_bucket_bytes, str)
        and int(requested_batch) == 16
        and int(resolved_bucket_bytes) > DEFAULT_MUON_ORTHO_BUCKET_BYTES
    ):
        return DEFAULT_MAX_BUCKET_BATCH
    return int(requested_batch)
def _resolve_auto_bucket_limit(
    max_bucket_bytes: int | Literal["auto"],
    free_vram_bytes: int | float | None,
    sample_tensor: torch.Tensor | None,
) -> int:
    eff_free = free_vram_bytes
    if (
        eff_free is None
        and sample_tensor is not None
        and isinstance(max_bucket_bytes, str)
        and max_bucket_bytes.strip().lower() == "auto"
    ):
        eff_free = probe_groups_free_vram_bytes([{"params": [sample_tensor]}])
    return resolve_max_ortho_bucket_bytes(max_bucket_bytes, free_vram_bytes=eff_free)
def build_ortho_buckets(
    items: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    ortho_method: str,
    variant: str,
    steps: int,
    work_dtype: torch.dtype,
    max_bucket_bytes: int | Literal["auto"] = DEFAULT_MAX_BUCKET_BYTES,
    max_batch: int = DEFAULT_MAX_BUCKET_BATCH,
    free_vram_bytes: int | float | None = None,
) -> list[list[OrthoBucketItem]]:
    """Deterministically group tensors by global shape `(g_rows, g_cols, dtype, device, placement)`.
    Never keys on local shard shape, preventing FSDP2 non-divisible `Shard(0)` deadlocks.
    """
    eff_lim = _resolve_auto_bucket_limit(max_bucket_bytes, free_vram_bytes, items[0][1] if items else None)
    grouped: dict[tuple[Any, ...], list[OrthoBucketItem]] = defaultdict(list)
    for p, upd_local in items:
        bkey = (
            int(p.shape[0]), int(p.shape[1]), str(work_dtype), str(upd_local.device),
            _placement_sig(p), int(steps), ortho_method, variant,
        )  # fmt: skip
        grouped[bkey].append(OrthoBucketItem(bkey, p, upd_local))
    return _chunk_grouped_buckets(grouped, 2 if work_dtype == torch.bfloat16 else 4, eff_lim, max_batch)
def _spec_bucket_key(spec: tuple[Any, ...], work_dtype: torch.dtype, ortho_method: str, variant: str) -> tuple[Any, ...]:
    g, p, p_loc = spec[0], spec[2], spec[3]
    return (int(p.shape[0]), int(p.shape[1]), str(work_dtype), str(p_loc.device), _placement_sig(p), int(g.get("ns_steps", 5)), ortho_method, variant)  # fmt: skip
def _chunk_grouped_buckets(grouped: dict[tuple[Any, ...], list[Any]], elem_bytes: int, max_bucket_bytes: int, max_batch: int) -> list[list[Any]]:
    eff_b = max(1, min(int(max_batch), DEFAULT_MAX_BUCKET_BATCH))
    lim = max(1, int(max_bucket_bytes))
    chunks: list[list[Any]] = []
    for bkey in sorted(grouped):
        cap = max(1, min(eff_b, lim // max(1, bkey[0] * bkey[1] * elem_bytes)))
        chunks.extend(grouped[bkey][i : i + cap] for i in range(0, len(grouped[bkey]), cap))
    return chunks
def build_ortho_spec_buckets(
    specs: list[tuple[Any, ...]], *, ortho_method: str, variant: str,
    work_dtype: torch.dtype, max_bucket_bytes: int | Literal["auto"] = DEFAULT_MAX_BUCKET_BYTES,
    max_batch: int = DEFAULT_MAX_BUCKET_BATCH, free_vram_bytes: int | float | None = None,
) -> list[list[tuple[Any, ...]]]:
    """Group zero-allocation active param specs into streaming global-shape ortho buckets."""
    grouped: dict[tuple[Any, ...], list[tuple[Any, ...]]] = defaultdict(list)
    for spec in specs:
        grouped[_spec_bucket_key(spec, work_dtype, ortho_method, variant)].append(spec)
    eff_lim = _resolve_auto_bucket_limit(max_bucket_bytes, free_vram_bytes, specs[0][3] if specs else None)
    return _chunk_grouped_buckets(grouped, 2 if work_dtype == torch.bfloat16 else 4, eff_lim, max_batch)
def alloc_chunk_prepare_buf(opt: Any, chunk: list[tuple[Any, ...]]) -> torch.Tensor | None:
    """Preallocate contiguous `[N, R, C]` BF16 `buf_x` for unsharded `int8_block128` PE chunks."""
    r12 = getattr(opt, "_r12", None)
    if r12 is not None and r12.uses_custom_prepare():
        return None
    if not chunk or opt.ortho_method != "polar_express" or opt.muon_momentum_mode != "int8_block128":
        return None
    if opt.ortho_work_dtype != torch.bfloat16 or opt.muon_adjust_lr_mode == "rms_matched":
        return None
    p0 = chunk[0][3]
    if any(hasattr(sp[2], "device_mesh") and hasattr(sp[2], "placements") and any(type(pl).__name__ == "Shard" for pl in sp[2].placements) for sp in chunk):
        return None
    if any(sp[3].shape != p0.shape or sp[3].device != p0.device for sp in chunk):
        return None
    return torch.empty((len(chunk), int(p0.shape[0]), int(p0.shape[1])), dtype=torch.bfloat16, device=p0.device)
def prepare_muon_bucket_entry(
    opt: Any, spec: tuple[Any, ...], *, out_buf: torch.Tensor | None = None
) -> tuple[Any, ...] | None:
    """Prepare one active parameter's BF16 update buffer; release `.grad` only if opted in."""
    from ..core.grad_source import resolve_param_grad
    from ..core.primitives import unwrap_local
    p = spec[2]
    grad = resolve_param_grad(p, use_main_grad=opt.use_main_grad)
    if grad is None:
        return None
    r12 = getattr(opt, "_r12", None)
    if r12 is not None and r12.uses_custom_prepare():
        upd_in, step_num = r12.prepare_entry(opt, p, unwrap_local(grad.detach()), spec[6], spec[7], out_buf=out_buf)
    elif opt.muon_momentum_mode == "int8_block128":
        upd_in, step_num = opt._prepare_int8_momentum(p, unwrap_local(grad.detach()), spec[6], spec[7], out_buf=out_buf)
    else:
        upd_in, step_num = opt._prepare_fp32_momentum(p, unwrap_local(grad.detach()), spec[6], spec[7])
    del grad
    if opt.free_grad_in_step and not opt.use_main_grad:
        p.grad = None
    return (spec[0], spec[1], p, spec[3], upd_in, step_num, spec[4], spec[5], opt._compute_eff_lr(spec[4], int(p.shape[0]), int(p.shape[1])))  # fmt: skip
def apply_normuon_post_ortho_local(
    ortho: torch.Tensor,
    v_prev: torch.Tensor | None,
    *,
    beta2: float = 0.95,
    eps: float = 1e-10,
    v_dtype: torch.dtype = torch.float32,
    v_mean_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Post-ortho NorMuon row normalization (single-pass Frobenius-norm-preserving)."""
    o32 = ortho.to(dtype=torch.float32)
    cols = float(max(1, int(o32.shape[-1])))
    v_mean = (
        v_mean_override.to(device=o32.device, dtype=torch.float32)
        if v_mean_override is not None
        else o32.square().mean(dim=-1, keepdim=True)
    )
    b2 = float(beta2)
    v_new = (
        (1.0 - b2) * v_mean
        if v_prev is None
        else (b2 * v_prev.to(device=o32.device, dtype=torch.float32) + (1.0 - b2) * v_mean)
    )
    row_s = 1.0 / (torch.sqrt(v_new) + float(eps))
    v_norm = torch.sqrt(torch.clamp(v_mean.sum() * cols, min=0.0))
    hat_norm = torch.sqrt(torch.clamp((v_mean * (row_s * row_s)).sum() * cols, min=0.0))
    o_out = (o32 * (row_s * (v_norm / (hat_norm + float(eps))))).to(dtype=ortho.dtype)
    return o_out, v_new.to(dtype=v_dtype)
def apply_bi_normuon_post_ortho_local(
    ortho: torch.Tensor,
    v_row_prev: torch.Tensor | None,
    v_col_prev: torch.Tensor | None,
    *,
    beta2: float = 0.95,
    eps: float = 1e-10,
    rel_floor: float = 0.01,
    v_dtype: torch.dtype = torch.float32,
    v_row_mean_override: torch.Tensor | None = None,
    v_col_mean_override: torch.Tensor | None = None,
    orig_sq_override: torch.Tensor | None = None,
    tilde_sq_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Post-ortho bidirectional row/col EMA normalization with exact `||O_out||_F == ||O||_F`."""
    o32 = ortho.to(dtype=torch.float32)
    vr_m = o32.square().mean(dim=-1, keepdim=True) if v_row_mean_override is None else v_row_mean_override.to(device=o32.device, dtype=torch.float32)  # fmt: skip
    vc_m = o32.square().mean(dim=-2, keepdim=True) if v_col_mean_override is None else v_col_mean_override.to(device=o32.device, dtype=torch.float32)  # fmt: skip
    vr = (1.0 - float(beta2)) * vr_m if v_row_prev is None else (float(beta2) * v_row_prev.to(device=o32.device, dtype=torch.float32) + (1.0 - float(beta2)) * vr_m)  # fmt: skip
    vc = (1.0 - float(beta2)) * vc_m if v_col_prev is None else (float(beta2) * v_col_prev.to(device=o32.device, dtype=torch.float32) + (1.0 - float(beta2)) * vc_m)  # fmt: skip
    floor = torch.clamp(float(rel_floor) * vc.mean(), min=float(eps))
    o_tilde = o32 * torch.clamp(vr, min=floor).rsqrt().sqrt() * torch.clamp(vc, min=floor).rsqrt().sqrt()
    orig_sq = o32.square().sum() if orig_sq_override is None else orig_sq_override.to(device=o32.device, dtype=torch.float32)
    tilde_sq = o_tilde.square().sum() if tilde_sq_override is None else tilde_sq_override.to(device=o32.device, dtype=torch.float32)
    return (o_tilde * (torch.sqrt(torch.clamp(orig_sq, min=0.0)) / (torch.sqrt(torch.clamp(tilde_sq, min=0.0)) + float(eps)))).to(dtype=ortho.dtype), vr.to(dtype=v_dtype), vc.to(dtype=v_dtype)  # fmt: skip
def wrap_normuon_v_col_dtensor(v_col: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Wrap Bi-NorMuon column EMA `v_col [1, g_cols]` as `Replicate()` DTensor on sharded params."""
    if not (hasattr(p, "device_mesh") and hasattr(p, "placements")):
        return v_col
    from torch.distributed.tensor import DTensor, Replicate
    g_cols = int(p.shape[1])
    return DTensor.from_local(
        v_col.contiguous(),
        device_mesh=p.device_mesh,
        placements=[Replicate() for _ in p.placements],
        run_check=False,
        shape=torch.Size((1, g_cols)),
        stride=(g_cols, 1),
    ).to(p.device)
def wrap_normuon_v_dtensor(v_local: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Wrap NorMuon `v_row [g_rows, 1]`: `Shard(0)` stays `Shard(0)`, `Shard(1)` uses `Replicate()`."""
    if not (hasattr(p, "device_mesh") and hasattr(p, "placements")):
        return v_local
    from torch.distributed.tensor import DTensor, Replicate
    mesh = p.device_mesh
    placements = p.placements
    shard_dims = [int(pl.dim) for pl in placements if type(pl).__name__ == "Shard"]
    target_pl = [Replicate() for _ in placements] if any(d == 1 for d in shard_dims) else placements
    g_rows = int(p.shape[0])
    return DTensor.from_local(
        v_local.contiguous(),
        device_mesh=mesh,
        placements=target_pl,
        run_check=False,
        shape=torch.Size((g_rows, 1)),
        stride=(1, 1),
    ).to(p.device)
def _dt_to_full(upd_local: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    from torch.distributed.tensor import DTensor
    p_dt: Any = p
    gs = torch.Size(tuple(int(d) for d in p.shape))
    return DTensor.from_local(
        upd_local.contiguous(), p_dt.device_mesh, p_dt.placements,
        run_check=False, shape=gs, stride=(max(1, int(gs[1])), 1),
    ).full_tensor()  # fmt: skip
def _full_to_local(full_o: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    from torch.distributed.tensor import DTensor, Replicate
    p_dt: Any = p
    gs = torch.Size(tuple(int(d) for d in p.shape))
    return (
        DTensor.from_local(
            full_o.contiguous(), p_dt.device_mesh, [Replicate() for _ in p_dt.placements],
            run_check=False, shape=gs, stride=(max(1, int(gs[1])), 1),
        )
        .redistribute(p_dt.device_mesh, p_dt.placements)
        .to_local()
        .contiguous()
    )  # fmt: skip
def _record_rms(
    param: torch.Tensor,
    mat: torch.Tensor,
    rms_out: dict[int, float] | None,
    rms_tensor_out: dict[int, torch.Tensor] | None,
) -> None:
    if rms_tensor_out is None and rms_out is None:
        return
    rms_t = mat.to(torch.float32).square().mean().sqrt()
    if rms_tensor_out is not None:
        rms_tensor_out[id(param)] = rms_t
    if rms_out is not None:
        rms_out[id(param)] = float(rms_t.item())
def _run_sharded_pe_chunk(
    chunk: list[OrthoBucketItem],
    *,
    steps: int,
    variant: str,
    work_dtype: torch.dtype,
    use_normuon: bool,
    ortho_precond: str = "none",
    rms_out: dict[int, float] | None = None,
    rms_tensor_out: dict[int, torch.Tensor] | None = None,
) -> dict[int, tuple[torch.Tensor, torch.Tensor | None]]:
    fulls = [_dt_to_full(it.upd_local, it.param) for it in chunk]
    batched = batched_polar_express_3d(
        torch.stack(fulls, dim=0), ortho_method="polar_express", variant=variant,
        steps=steps, work_dtype=work_dtype, ortho_precond=ortho_precond,
    )  # fmt: skip
    out: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
    for it, full_o in zip(chunk, batched.unbind(0), strict=True):
        param_dt: Any = it.param
        _record_rms(it.param, full_o, rms_out, rms_tensor_out)
        is_s1 = any(type(pl).__name__ == "Shard" and int(pl.dim) == 1 for pl in param_dt.placements)
        vm = full_o.to(torch.float32).square().mean(dim=-1, keepdim=True) if (use_normuon and is_s1) else None  # fmt: skip
        out[id(it.param)] = (_full_to_local(full_o, it.param), vm)
    return out
def ortho_batch_polar_express(
    pair_items: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    variant: str,
    steps: int,
    work_dtype: torch.dtype,
    use_normuon: bool,
    max_bucket_bytes: int | Literal["auto"],
    max_batch: int,
    ortho_precond: str = "none",
    rms_out: dict[int, float] | None = None,
    rms_tensor_out: dict[int, torch.Tensor] | None = None,
    prestacked_x: torch.Tensor | None = None,
    free_vram_bytes: int | float | None = None,
) -> dict[int, tuple[torch.Tensor, torch.Tensor | None]]:
    """Run global-shape bucketed 3D Polar Express across plain and sharded DTensor params."""
    out: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
    if prestacked_x is not None and len(pair_items) == int(prestacked_x.shape[0]):
        batched = batched_polar_express_3d(
            prestacked_x, ortho_method="polar_express", variant=variant,
            steps=steps, work_dtype=work_dtype, ortho_precond=ortho_precond, in_place_input=True,
        )
        for (param, _upd), o_mat in zip(pair_items, batched.unbind(0), strict=True):
            _record_rms(param, o_mat, rms_out, rms_tensor_out)
            out[id(param)] = (o_mat.contiguous(), None)
        return out
    for chunk in build_ortho_buckets(
        pair_items, ortho_method="polar_express", variant=variant, steps=steps,
        work_dtype=work_dtype, max_bucket_bytes=max_bucket_bytes, max_batch=max_batch,
        free_vram_bytes=free_vram_bytes,
    ):  # fmt: skip
        sharded = any(
            hasattr(it.param, "device_mesh") and hasattr(it.param, "placements")
            and any(type(pl).__name__ == "Shard" for pl in it.param.placements)
            for it in chunk
        )  # fmt: skip
        if sharded:
            out.update(_run_sharded_pe_chunk(chunk, steps=steps, variant=variant, work_dtype=work_dtype, use_normuon=use_normuon, ortho_precond=ortho_precond, rms_out=rms_out, rms_tensor_out=rms_tensor_out))  # fmt: skip
            continue
        batched = batched_polar_express_3d(
            torch.stack([it.upd_local.contiguous() for it in chunk], dim=0),
            ortho_method="polar_express", variant=variant, steps=steps,
            work_dtype=work_dtype, ortho_precond=ortho_precond,
        )  # fmt: skip
        for it, o_mat in zip(chunk, batched.unbind(0), strict=True):
            _record_rms(it.param, o_mat, rms_out, rms_tensor_out)
            out[id(it.param)] = (o_mat.contiguous(), None)
    return out
def global_grad_present_mask_tensor(local_has_grad: bool, p: torch.Tensor) -> torch.Tensor:
    """Device-resident `grad_present` collective flag (`int32`, zero `.item()` host sync)."""
    flag = torch.tensor(1 if local_has_grad else 0, dtype=torch.int32, device=p.device)
    if not (hasattr(p, "device_mesh") and hasattr(p, "placements") and dist.is_initialized()):
        return flag
    if not any(type(pl).__name__ == "Shard" for pl in p.placements):
        return flag
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=p.device_mesh.get_group())
    return flag
def global_grad_present_mask(local_has_grad: bool, p: torch.Tensor) -> bool:
    """Synchronize `grad_present` across FSDP2 shard ranks so collective sequences never diverge."""
    if not (hasattr(p, "device_mesh") and hasattr(p, "placements") and dist.is_initialized()):
        return bool(local_has_grad)
    if not any(type(pl).__name__ == "Shard" for pl in p.placements):
        return bool(local_has_grad)
    return bool(global_grad_present_mask_tensor(local_has_grad, p).item() > 0)
