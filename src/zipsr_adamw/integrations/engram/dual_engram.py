# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-VRAM pageable `DualEngramTable` with double-buffered pinned slabs (`WBF-ENG-01/02`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ...core.moe_lazy_decay import LazyDecaySchedule, LazySlotTracker
from ...core.primitives import derive_hsdp_sr_seed, get_device_module
from ...quant import fp32_to_bf16_sr_u16, philox4x32
from ...runtime.host_dma import HostMemoryBudget, create_device_event, create_device_stream
from ...runtime.host_dma_arena import SlabSlot

VALID_OPTIM_MODES: tuple[str, ...] = ("lazy_row_v_nomom", "lazy_row_v_int8_m")
DEFAULT_SLAB_BYTES: int = 32 * 1024 * 1024
_BYTES_PER_GIB: float = float(1024 ** 3)


@dataclass(frozen=True)
class HostRAMLedger:
    """Exact CPU byte accounting distinguishing nomom (`3.0398 GiB`) vs int8_m (`4.5598 GiB`)."""

    optim_mode: str
    table_bytes: int
    last_step_bytes: int
    v_row_bytes: int
    m_q_i8_bytes: int
    m_scale_i8_bytes: int
    pinned_slab_bytes: int

    @property
    def persistent_bytes(self) -> int:
        return self.table_bytes + self.last_step_bytes + self.v_row_bytes + self.m_q_i8_bytes + self.m_scale_i8_bytes

    @property
    def total_host_bytes(self) -> int:
        return self.persistent_bytes + self.pinned_slab_bytes

    @property
    def total_host_gib(self) -> float:
        return self.total_host_bytes / _BYTES_PER_GIB


def compute_engram_host_ledger(
    num_slots: int, dim: int, optim_mode: str, *, slab_bytes: int = DEFAULT_SLAB_BYTES, num_slabs: int = 2
) -> HostRAMLedger:
    """Compute exact host-RAM ledger without allocating the full table (`WBF-ENG-01`)."""
    if optim_mode not in VALID_OPTIM_MODES:
        raise ValueError(f"Invalid optim_mode={optim_mode!r}; expected {VALID_OPTIM_MODES}.")
    n, d = int(num_slots), int(dim)
    has_m = optim_mode == "lazy_row_v_int8_m"
    return HostRAMLedger(
        optim_mode=optim_mode,
        table_bytes=n * d * 2,
        last_step_bytes=n * 4,
        v_row_bytes=n * 4,
        m_q_i8_bytes=(n * d) if has_m else 0,
        m_scale_i8_bytes=(n * 4) if has_m else 0,
        pinned_slab_bytes=int(slab_bytes) * int(num_slabs),
    )


def _philox_bf16_sr_rows(
    w_ideal: torch.Tensor, ids: torch.Tensor, *, global_seed: int, step_int: int, param_name: str
) -> torch.Tensor:
    dim = int(w_ideal.shape[1])
    seed_u64 = derive_hsdp_sr_seed(int(global_seed), int(step_int), param_name, (), use_global_block_offset=True)
    pairs = (dim + 1) // 2
    base_pairs = ids.to(dtype=torch.int64).unsqueeze(1) * pairs + torch.arange(pairs, dtype=torch.int64).unsqueeze(0)
    r0 = philox4x32(seed_u64, base_pairs.reshape(-1), step_counter=step_int, n_rounds=7)[0]
    r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).view(ids.numel(), pairs * 2)[:, :dim]
    return fp32_to_bf16_sr_u16(w_ideal, r16)


def _dequant_m_rows(m_q: torch.Tensor | None, m_sc: torch.Tensor | None, ids: torch.Tensor, dim: int) -> torch.Tensor:
    if m_q is None or m_sc is None:
        return torch.zeros((ids.numel(), dim), dtype=torch.float32)
    return m_q[ids].to(dtype=torch.float32) * m_sc[ids].unsqueeze(1)


def _quant_store_m_rows(m_q: torch.Tensor | None, m_sc: torch.Tensor | None, ids: torch.Tensor, m_new: torch.Tensor) -> None:
    if m_q is None or m_sc is None:
        return
    sc = torch.clamp(m_new.abs().amax(dim=1), min=1e-12) * (1.0 / 127.0)
    m_sc[ids] = sc
    m_q[ids] = torch.clamp(torch.round(m_new / sc.unsqueeze(1)), min=-127.0, max=127.0).to(dtype=torch.int8)


class DualEngramTable:
    """Zero-VRAM pageable CPU Engram table with double-buffered pinned staging (`WBF-ENG-01/02`)."""

    def __init__(
        self, num_slots: int, dim: int = 64, *, optim_mode: str = "lazy_row_v_nomom",
        beta1: float = 0.0, beta2: float = 0.999, slab_bytes: int = DEFAULT_SLAB_BYTES,
        budget: HostMemoryBudget | None = None, enable_pin: bool = False,
        target_device: torch.device | str = "cpu", init_std: float = 0.0, init_seed: int = 0,
    ) -> None:
        if optim_mode not in VALID_OPTIM_MODES:
            raise ValueError(f"Unsupported optim_mode={optim_mode!r}; expected {VALID_OPTIM_MODES}.")
        if optim_mode == "lazy_row_v_nomom" and float(beta1) != 0.0:
            raise ValueError("optim_mode='lazy_row_v_nomom' requires beta1 == 0.0 (WBF-ENG-01).")
        if optim_mode == "lazy_row_v_int8_m" and float(beta1) <= 0.0:
            raise ValueError("optim_mode='lazy_row_v_int8_m' requires beta1 > 0.0 (WBF-ENG-01).")
        if float(init_std) < 0.0:
            raise ValueError(f"init_std must be >= 0.0, got {init_std}.")
        self.num_slots, self.dim = int(num_slots), int(dim)
        self.optim_mode, self.beta1, self.beta2 = optim_mode, float(beta1), float(beta2)
        self.slab_bytes = int(slab_bytes)
        self.table = torch.zeros((self.num_slots, self.dim), dtype=torch.bfloat16, device="cpu")
        if float(init_std) > 0.0:
            self.init_nonzero(seed=init_seed, std=init_std)
        self.tracker = LazySlotTracker(self.num_slots, device="cpu")
        self.schedule = LazyDecaySchedule()
        self.v_row = torch.zeros(self.num_slots, dtype=torch.float32, device="cpu")
        has_m = optim_mode == "lazy_row_v_int8_m"
        self.m_q_i8: torch.Tensor | None = (
            torch.zeros((self.num_slots, self.dim), dtype=torch.int8) if has_m else None
        )
        self.m_scale_i8: torch.Tensor | None = (
            torch.zeros(self.num_slots, dtype=torch.float32) if has_m else None
        )
        self._cum_log_f64 = torch.tensor([0.0], dtype=torch.float64)
        self._slabs = [
            SlabSlot(0, slot_id=i, budget=budget, owner="dual_engram")
            for i in range(2)
        ]
        self._target_device = torch.device(target_device)
        self._enable_pin = bool(enable_pin)
        self._active_buf = 0
        self._pending_ev: Any = None
        self._pending_ids: torch.Tensor | None = None
        self._pending_gpu: torch.Tensor | None = None
        self._cached_ids: torch.Tensor | None = None
        self._cached_gpu: torch.Tensor | None = None
        self.h2d_events_recorded = 0
        self.record_stream_calls = 0
        if self.slab_bytes > 0:
            for sl in self._slabs:
                sl.ensure_capacity(self.slab_bytes, device=self._target_device, use_pin=self._enable_pin)

    @torch.no_grad()
    def init_nonzero(self, *, seed: int = 0, std: float = 0.02, chunk_rows: int = 65_536) -> None:
        """Chunk-initialize the CPU table to break the `(table==0, gate_w==0)` saddle point (B8)."""
        if float(std) <= 0.0:
            raise ValueError(f"init_nonzero requires std > 0.0, got {std}.")
        if int(chunk_rows) < 1:
            raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}.")
        if self.table.device.type != "cpu":
            raise RuntimeError("DualEngramTable.table must reside on CPU for chunked init_nonzero().")
        gen = torch.Generator(device="cpu").manual_seed(int(seed) ^ 0x3E7B1C)
        step_sz = int(chunk_rows)
        for lo in range(0, self.num_slots, step_sz):
            hi = min(self.num_slots, lo + step_sz)
            vals = torch.randn((hi - lo, self.dim), generator=gen, dtype=torch.float32) * float(std)
            self.table[lo:hi].copy_(vals.to(dtype=torch.bfloat16))

    def ledger(self) -> HostRAMLedger:
        return compute_engram_host_ledger(
            self.num_slots,
            self.dim,
            self.optim_mode,
            slab_bytes=self.slab_bytes,
            num_slabs=len(self._slabs),
        )

    def _sync_log_wd_tensor(self) -> torch.Tensor:
        if int(self._cum_log_f64.numel()) != len(self.schedule.cum_log_wd):
            self._cum_log_f64 = torch.tensor(self.schedule.cum_log_wd, dtype=torch.float64)
        return self._cum_log_f64

    def issue_prefetch(self, uniq_ids: torch.Tensor, *, target_device: torch.device | str | None = None, h2d_stream: Any = None) -> torch.Tensor:
        """Fence prior slot DMA, gather into double-buffered slab, and launch async H2D."""
        ids_cpu = uniq_ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        dev = self._target_device if target_device is None else torch.device(target_device)
        self._active_buf = (self._active_buf + 1) % 2
        slot = self._slabs[self._active_buf]
        slot.wait_and_drain()
        slot.reset()
        req_bytes = int(ids_cpu.numel()) * self.dim * 2
        if slot.cap_bytes < req_bytes:
            slot.ensure_capacity(req_bytes, device=dev, use_pin=self._enable_pin)
        staging = slot.view(torch.bfloat16, (int(ids_cpu.numel()), self.dim))
        if ids_cpu.numel() > 0:
            torch.index_select(self.table, 0, ids_cpu, out=staging)
        if dev.type != "cpu":
            stream = h2d_stream if h2d_stream is not None else create_device_stream(dev)
            with get_device_module(dev).stream(stream) if dev.type in ("cuda", "xpu") else _null_ctx():
                gpu_buf = staging.to(device=dev, non_blocking=bool(slot.is_pinned))
                ev = create_device_event(dev)
                if ev is not None:
                    ev.record(stream)
                    slot.events.append(ev)
                    self.h2d_events_recorded += 1
        else:
            gpu_buf, ev = staging, None
        self._pending_ev, self._pending_ids, self._pending_gpu = ev, ids_cpu, gpu_buf
        return gpu_buf

    def wait_prefetch(self, compute_stream: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Wait for prefetched H2D slab and call `record_stream(compute_stream)` (`WBF-ENG-02`)."""
        if self._pending_ids is None or self._pending_gpu is None:
            raise RuntimeError("wait_prefetch() called without a preceding issue_prefetch().")
        if self._pending_ev is not None:
            if compute_stream is not None and hasattr(compute_stream, "wait_event"):
                compute_stream.wait_event(self._pending_ev)
            else:
                self._pending_ev.synchronize()
        if compute_stream is not None and self._pending_gpu.device.type != "cpu":
            self._pending_gpu.record_stream(compute_stream)
            self.record_stream_calls += 1
        self._cached_ids, self._cached_gpu = self._pending_ids, self._pending_gpu
        self._pending_ev = self._pending_ids = self._pending_gpu = None
        return self._cached_ids, self._cached_gpu

    def cached_prefetch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached `[U, dim]` GPU view for `layers[41]` reuse with zero extra copy."""
        if self._cached_ids is None or self._cached_gpu is None:
            raise RuntimeError("No cached prefetch available; call wait_prefetch() first.")
        return self._cached_ids, self._cached_gpu

    def _decay_pow_f64(self, base: float, dt: torch.Tensor, never: torch.Tensor, eps: float) -> torch.Tensor:
        raw = torch.where(never, torch.zeros_like(dt, dtype=torch.float64), float(base) ** dt.to(dtype=torch.float64))
        return torch.where(raw < float(eps), torch.zeros_like(raw), raw)

    def _apply_lazy_rows(self, ids: torch.Tensor, cur_step: int, *, underflow_eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        ls = self.tracker.i32_view(cur_step)[ids].to(dtype=torch.int64)
        never = ls == 0
        dt = torch.where(never, torch.zeros_like(ls), torch.clamp((cur_step - 1) - ls, min=0))
        log_t = self._sync_log_wd_tensor()
        d_wd = torch.where(never, torch.ones_like(dt, dtype=torch.float64), torch.exp(log_t[cur_step - 1] - log_t[ls]))
        w_f = self.table[ids].to(dtype=torch.float32) * d_wd.to(dtype=torch.float32).unsqueeze(1)
        v_prev = self.v_row[ids] * self._decay_pow_f64(self.beta2, dt, never, underflow_eps).to(dtype=torch.float32)
        m_prev = (
            _dequant_m_rows(self.m_q_i8, self.m_scale_i8, ids, self.dim)
            * self._decay_pow_f64(self.beta1, dt, never, underflow_eps).to(dtype=torch.float32).unsqueeze(1)
            if self.optim_mode == "lazy_row_v_int8_m"
            else torch.zeros_like(w_f)
        )
        return w_f, torch.cat([v_prev.unsqueeze(1), m_prev], dim=1)

    def _write_updated_rows(self, ids: torch.Tensor, w_ideal: torch.Tensor, v_new: torch.Tensor, m_new: torch.Tensor, cur_step: int, global_seed: int, param_name: str) -> None:
        self.table[ids] = _philox_bf16_sr_rows(w_ideal, ids, global_seed=global_seed, step_int=cur_step, param_name=param_name)
        self.v_row[ids] = v_new
        _quant_store_m_rows(self.m_q_i8, self.m_scale_i8, ids, m_new)
        self.tracker.i32_view(cur_step)[ids] = int(cur_step)

    def step_sparse_rows(
        self, uniq_ids: torch.Tensor, grads: torch.Tensor, *, lr: float, wd: float,
        eps: float = 1e-8, global_seed: int = 0, param_name: str = "engram.table",
        underflow_eps: float = 1e-9,
    ) -> int:
        """Vectorized `O(|U|)` lazy row update with scalar row `v_row` + Philox BF16-SR."""
        cur_step = self.schedule.advance(float(lr), float(wd))
        ids = uniq_ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        if ids.numel() == 0:
            return cur_step
        g_f = grads.detach().to(device="cpu", dtype=torch.float32).reshape(ids.numel(), self.dim)
        w_f, vm = self._apply_lazy_rows(ids, cur_step, underflow_eps=underflow_eps)
        v_new = float(self.beta2) * vm[:, 0] + (1.0 - float(self.beta2)) * (g_f * g_f).mean(dim=1)
        m_new = (float(self.beta1) * vm[:, 1:] + (1.0 - float(self.beta1)) * g_f) if self.optim_mode == "lazy_row_v_int8_m" else g_f
        bc1 = (1.0 - (float(self.beta1) ** cur_step)) if self.optim_mode == "lazy_row_v_int8_m" else 1.0
        den = torch.sqrt(torch.clamp(v_new, min=0.0) / max(1.0 - (float(self.beta2) ** cur_step), 1e-30)) + float(eps)
        w_ideal = w_f * (1.0 - float(lr) * float(wd)) - float(lr) * ((m_new / max(bc1, 1e-30)) / den.unsqueeze(1))
        self._write_updated_rows(ids, w_ideal, v_new, m_new, cur_step, global_seed, param_name)
        return cur_step

    def _flush_chunk(self, view: torch.Tensor, log_t: torch.Tensor, lo: int, hi: int, cur_step: int, underflow_eps: float) -> int:
        ls_sl = view[lo:hi].to(dtype=torch.int64)
        rel = torch.nonzero((ls_sl > 0) & (ls_sl < cur_step), as_tuple=False).reshape(-1)
        if rel.numel() == 0:
            return 0
        ids = rel + lo
        dt = (cur_step - ls_sl[rel]).to(dtype=torch.float64)
        wd_scale = torch.exp(log_t[cur_step] - log_t[ls_sl[rel]]).to(dtype=torch.float32).unsqueeze(1)
        self.table[ids] = (self.table[ids].to(dtype=torch.float32) * wd_scale).to(dtype=torch.bfloat16)
        b2_pow = float(self.beta2) ** dt
        b2_decay = torch.where(b2_pow < underflow_eps, 0.0, b2_pow).to(dtype=torch.float32)
        self.v_row[ids] = self.v_row[ids] * b2_decay
        if self.optim_mode == "lazy_row_v_int8_m" and self.m_q_i8 is not None and self.m_scale_i8 is not None:
            b1_pow = float(self.beta1) ** dt
            b1_decay = torch.where(b1_pow < underflow_eps, 0.0, b1_pow).to(dtype=torch.float32)
            self.m_scale_i8[ids] = self.m_scale_i8[ids] * b1_decay
        view[ids] = int(cur_step)
        return int(ids.numel())

    def flush_lazy_rows(self, *, chunk_size: int = 65_536, underflow_eps: float = 1e-9) -> int:
        """Chunked idempotent flush of lagging active rows (preserves untouched `ls == 0` slots)."""
        cur_step = self.schedule.step
        if cur_step <= 0 or self.num_slots == 0:
            return 0
        view = self.tracker.i32_view(cur_step)
        log_t = self._sync_log_wd_tensor()
        step_sz = max(1, int(chunk_size))
        flushed = 0
        for lo in range(0, self.num_slots, step_sz):
            hi = min(self.num_slots, lo + step_sz)
            flushed += self._flush_chunk(view, log_t, lo, hi, cur_step, underflow_eps)
        return flushed


class _null_ctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_a: Any) -> None:
        return None


__all__ = [
    "DEFAULT_SLAB_BYTES", "DualEngramTable", "HostRAMLedger",
    "VALID_OPTIM_MODES", "compute_engram_host_ledger",
]
