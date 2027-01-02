# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paired positive/negative regression tests for INTEG-01 (DDP/FSDP guard) and INTEG-10 (ZeRO-3 param_groups)."""
from __future__ import annotations
import os
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
import pytest
import torch
import torch.nn as nn
from zipsr_adamw.integrations.deepspeed_zero3.optimizer_wrapper import ZipSRDeepSpeedOptimizer
from zipsr_adamw.integrations.rlvr import ZipSRTRLConfig, make_zipsr_grpo_trainer_cls
from zipsr_adamw.integrations.trainers import compute_chunked_ce_loss, has_unbypassable_dist_wrapper, resolve_base_and_lm_head
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SEED_BASE = 4201
class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.model = nn.Sequential(nn.Embedding(vocab, dim), nn.Linear(dim, dim, bias=False))
        self.lm_head = nn.Linear(dim, vocab, bias=False)
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs: Any) -> Any:
        h = self.model(input_ids)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return type("_Out", (), {"logits": logits, "loss": loss})()
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
def test_integ01_dist_wrappers_refused_in_resolve_and_grpo() -> None:
    """Negative control: DataParallel/DDP/FSDP wrappers never get unwrapped by chunked CE."""
    base = _TinyCausalLM()
    assert not has_unbypassable_dist_wrapper(base)
    assert resolve_base_and_lm_head(base) is not None
    dp_model = nn.DataParallel(base)
    assert has_unbypassable_dist_wrapper(dp_model)
    with pytest.warns(UserWarning, match="refusing to unwrap"):
        assert resolve_base_and_lm_head(dp_model) is None
    assert compute_chunked_ce_loss(
        dp_model,
        {"input_ids": torch.randint(0, 32, (2, 8)), "labels": torch.randint(0, 32, (2, 8))},
    ) is None
    # Nested non-sync outer wrapper around DataParallel must also be caught.
    class _Nested(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.module = m
    assert has_unbypassable_dist_wrapper(_Nested(dp_model))
    assert resolve_base_and_lm_head(_Nested(dp_model)) is None
    # GRPO trainer must delegate to super() instead of calling backbone directly.
    called_super = {"count": 0}
    class _MinimalGRPOBase:
        temperature = 1.0
        def _get_per_token_logps_and_entropies(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, None]:
            called_super["count"] += 1
            return torch.zeros((2, 3)), None
    grpo_cls = make_zipsr_grpo_trainer_cls(_MinimalGRPOBase)
    trainer = grpo_cls(zipsr_config=ZipSRTRLConfig(use_chunked_ce=True))
    out, ent = trainer._get_per_token_logps_and_entropies(
        dp_model, torch.randint(0, 32, (2, 8)), None, 3
    )
    assert called_super["count"] == 1
    assert out.shape == (2, 3) and ent is None
def test_integ01_ddp_2rank_gloo_chunked_ce_matches_allreduced_grads(tmp_path: Path) -> None:
    """Positive control: 2-rank gloo DDP with chunked CE falls back and produces identical grads."""
    port = _free_port()
    script = r"""
import os, sys
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.multiprocessing as mp
from zipsr_adamw.integrations.trainers import ZipSRTrainerMixin, resolve_base_and_lm_head

class _TinyLM(nn.Module):
    def __init__(self, vocab=32, dim=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.lin = nn.Linear(dim, dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.model = self
    def forward(self, input_ids=None, labels=None, **kw):
        h = self.lin(self.emb(input_ids))
        logits = self.lm_head(h)
        loss = nn.functional.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return loss if kw.get("return_loss_only") else {"loss": loss, "logits": logits}

class _BaseTrainer:
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        out = model(**inputs)
        return (out["loss"], out) if return_outputs else out["loss"]

class _Trainer(ZipSRTrainerMixin, _BaseTrainer):
    zipsr_chunked_ce = True

def _worker(rank, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        torch.manual_seed(4201)
        m = _TinyLM()
        ddp = nn.parallel.DistributedDataParallel(m)
        assert resolve_base_and_lm_head(ddp) is None
        torch.manual_seed(4201 + rank)
        x = torch.randint(0, 32, (2, 8))
        loss = _Trainer().compute_loss(ddp, {"input_ids": x, "labels": x})
        loss.backward()
        g = m.lin.weight.grad.detach().clone()
        g_other = g.clone()
        dist.broadcast(g_other, src=0)
        maxdiff = float((g - g_other).abs().max().item())
        assert maxdiff == 0.0, f"rank={rank} maxdiff={maxdiff}"
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(_worker, args=(int(sys.argv[1]),), nprocs=2, join=True)
"""
    worker_py = tmp_path / "ddp_chunked_ce_worker.py"
    worker_py.write_text(script, encoding="utf-8")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["GLOO_SOCKET_IFNAME"] = "lo"
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}"
    cp = subprocess.run([sys.executable, "-B", str(worker_py), str(port)], env=env, capture_output=True, text=True, timeout=60)
    assert cp.returncode == 0, f"stdout={cp.stdout}\nstderr={cp.stderr}"
class _RecBridge:
    def __init__(self, fp16_groups: list[list[Any]]) -> None:
        self.attached = True
        self.allow_bf16_grads = False
        self.global_seed = _SEED_BASE
        self._active_sg: int | None = 0
        self.calls: list[tuple[int | None, float, tuple[float, float], float, float]] = []
        self._captured_param_grads: dict[int, list[torch.Tensor | None]] = {}
        self.captured_fp32_grads: dict[int, torch.Tensor] = {}
        self.states: dict[str, dict[str, Any]] = {}
        self._z3_optimizer = type("_Z3", (), {"fp16_groups": fp16_groups})()
    def step_active_subgroup(self, *, lr: float, b1: float, b2: float, eps: float, wd: float, use_cautious: bool, use_triton: bool) -> int:
        self.calls.append((self._active_sg, lr, (b1, b2), eps, wd))
        return len(self.calls)
    def get_or_init_4bit_state(self, param_name: str, valid_numel: int, p_ds: torch.Tensor) -> dict[str, Any]:
        return self.states.setdefault(
            param_name,
            {
                "step": 0, "kahan_i8": None, "weight_dtype": p_ds.dtype,
                "m_q": torch.zeros((valid_numel // 2,), dtype=torch.uint8),
                "m_scale": torch.zeros((valid_numel // 128,), dtype=torch.float32),
                "v_q": torch.zeros((valid_numel // 2,), dtype=torch.uint8),
                "v_scale": torch.zeros((valid_numel // 128,), dtype=torch.float32),
            },
        )
def test_integ10_zero3_dynamic_param_groups_and_lambda_lr() -> None:
    """Positive/negative: LambdaLR decay + lr=0 group + heterogeneous conflict fail-closed."""
    torch.manual_seed(_SEED_BASE)
    p0 = nn.Parameter(torch.randn(128))
    p1 = nn.Parameter(torch.randn(128))
    br = _RecBridge([[p0], [p1]])
    opt = ZipSRDeepSpeedOptimizer(
        [
            {"params": [p0], "lr": 1e-3, "weight_decay": 0.1},
            {"params": [p1], "lr": 0.0, "weight_decay": 0.0},
        ],
        bridge=br,  # type: ignore[arg-type]
        lr=1e-3,
        weight_decay=0.1,
        use_triton=False,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: max(0.0, 1.0 - 0.25 * s))
    p1_snap = p1.detach().clone()
    for _ in range(5):
        br._active_sg = 0
        opt.step()
        br._active_sg = 1
        br._captured_param_grads[1] = [torch.ones_like(p1)]
        opt.step()
        sched.step()
    # Step 1..4 decayed cleanly; step 5 had lr=0.0 so skipped; group 1 never called.
    assert [round(c[1], 6) for c in br.calls] == [0.001, 0.00075, 0.0005, 0.00025]
    assert all(c[0] == 0 and c[4] == 0.1 for c in br.calls)
    assert torch.equal(p1, p1_snap)
    # step_shard respects dynamic group hparams and add_param_group refresh.
    p2 = nn.Parameter(torch.ones(128, dtype=torch.bfloat16))
    p3 = nn.Parameter(torch.ones(128, dtype=torch.bfloat16))
    opt.add_param_group({"params": [p2], "lr": 0.0, "weight_decay": 0.0})
    opt.add_param_group({"params": [p3], "lr": 1e-2, "weight_decay": 0.0})
    p2_snap, p3_snap = p2.detach().clone(), p3.detach().clone()
    opt.step_shard(p2, torch.ones(128), param_name="p2", rank=0, partition_numel=128, valid_numel=128)
    opt.step_shard(p3, torch.ones(128), param_name="p3", rank=0, partition_numel=128, valid_numel=128)
    assert torch.equal(p2, p2_snap)
    assert not torch.equal(p3, p3_snap)
    # Heterogeneous param_groups within one ZeRO-3 subgroup fail closed.
    br._z3_optimizer.fp16_groups = [[p0, p3]]
    opt.param_groups[0]["lr"] = 1e-3
    br._active_sg = 0
    with pytest.raises(ValueError, match="Heterogeneous param_groups"):
        opt.step()
class _StatusEnum:
    NOT_AVAILABLE, INFLIGHT, AVAILABLE = 0, 1, 2
class _SMXParam:
    def __init__(self, ds_id: int, shape: tuple[int, ...], data: torch.Tensor) -> None:
        self.ds_id = ds_id
        self.ds_shape = shape
        self.ds_numel = int(torch.Size(shape).numel())
        self.shape = shape
        self.dtype = data.dtype
        self.device = data.device
        self.ds_tensor = data.clone()
        self.data = data.clone()
        self.ds_status = _StatusEnum.NOT_AVAILABLE
        self.all_gather_coalesced: Callable[..., Any] = lambda params, safe_mode=False, quantize=False: None
    def numel(self) -> int:
        return self.ds_numel
class _MultiHandle:
    def __init__(self, handles: Any) -> None:
        self.handles = list(handles)
    def wait(self, handle_dependency: bool = True) -> None:
        for h in self.handles:
            h.wait(handle_dependency=handle_dependency)
class _AgHandle:
    def wait(self) -> None:
        return None
class _SMXHarness:
    def __init__(self, groups: list[list[_SMXParam]]) -> None:
        self.fp16_groups = groups
        self.fp16_partitioned_groups_flat = [torch.cat([p.ds_tensor.reshape(-1) for p in g]) for g in groups]
        self.fp32_partitioned_groups_flat = list(self.fp16_partitioned_groups_flat)
        self.averaged_gradients: dict[int, list[torch.Tensor | None]] = {}
        self.aliased_fp32_sub_groups: set[int] = set()
        self.dp_world_size, self.dp_rank, self.deepspeed_version = 1, 0, "0.20.4"
        self.opt_callback: Callable[[], Any] | None = None
    def _prepare_sub_group(self, sg: int) -> None:
        return None
    def _reassign_or_swap_out_partitioned_parameters(self, sg: int) -> None:
        return None
    def _optimizer_step(self, sg: int) -> None:
        if self.opt_callback is not None:
            self.opt_callback()
