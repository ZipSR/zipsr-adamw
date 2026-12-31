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
"""CPU unit tests for `ZipSRTailSwitchCallback`."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

@dataclass
class _TrainerState:
    global_step: int
    max_steps: int

@dataclass
class _TrainerControl:
    should_training_stop: bool = False

from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.integrations import ZipSRTailSwitchCallback
from zipsr_adamw.runtime.ema import HostPolyakEMA

from tests.conftest import REPO_ROOT

class _OptWrapper:
    """Mimics Accelerate / FSDP optimizer wrappers exposing `.optimizer`."""

    def __init__(self, inner: Any) -> None:
        self.optimizer = inner

class _LRSchedulerProbe:
    def __init__(self, lr: float) -> None:
        self.lr = lr

    def get_last_lr(self) -> list[float]:
        return [self.lr]

def _make_model_and_opt(
    mode: str = "bf16_sr_noeco",
    lr: float = 1e-3,
) -> tuple[nn.Module, ZipSRAdamW]:
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 64, bias=False).to(dtype=torch.bfloat16))
    opt = ZipSRAdamW(
        m.parameters(),
        lr=lr,
        mode=mode,
        use_triton=False,
        warn_untagged_params=False,
    )
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    m(x).pow(2).mean().backward()
    opt.step()
    return m, opt

def test_tail_switch_validation_errors() -> None:
    with pytest.raises(ValueError, match="target_mode"):
        ZipSRTailSwitchCallback(target_mode="fp32")
    with pytest.raises(ValueError, match="switch_at_fraction"):
        ZipSRTailSwitchCallback(switch_at_fraction=0.0)
    with pytest.raises(TypeError, match="bool"):
        ZipSRTailSwitchCallback(switch_at_lr_ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="switch_at_lr_ratio"):
        ZipSRTailSwitchCallback(switch_at_lr_ratio=1.0)
    with pytest.raises(ValueError, match="ema_start_fraction"):
        ZipSRTailSwitchCallback(ema_start_fraction=1.5)

def test_tail_switch_fraction_trigger_and_nested_unwrap() -> None:
    _m, opt = _make_model_and_opt(mode="bf16_sr_noeco")
    wrapped = _OptWrapper(_OptWrapper(opt))
    ctrl = _TrainerControl(should_training_stop=False)
    cb = ZipSRTailSwitchCallback(target_mode="bf16_int8_kahan", switch_at_fraction=0.85)

    # 84/100 -> stays in bf16_sr_noeco.
    out = cb.on_step_end(None, _TrainerState(global_step=84, max_steps=100), ctrl, optimizer=wrapped)
    assert out is ctrl
    assert opt.mode == "bf16_sr_noeco"
    assert cb.last_switch_report is None

    # 85/100 -> switches once and allocates kahan_i8.
    cb.on_step_end(None, _TrainerState(global_step=85, max_steps=100), ctrl, optimizer=wrapped)
    assert opt.mode == "bf16_int8_kahan"
    assert cb.last_switch_report is not None
    assert cb.last_switch_report["from_mode"] == "bf16_sr_noeco"
    assert cb.last_switch_report["to_mode"] == "bf16_int8_kahan"
    assert cb.last_switch_report["kahan_allocated"] == 1

    # 90/100 -> idempotent no-op.
    prev = cb.last_switch_report
    cb.on_step_end(None, _TrainerState(global_step=90, max_steps=100), ctrl, optimizer=wrapped)
    assert cb.last_switch_report is prev

def test_tail_switch_lr_ratio_ignores_warmup_and_fires_on_decay() -> None:
    _m, opt = _make_model_and_opt(mode="bf16_sr_noeco", lr=1e-4)
    cb = ZipSRTailSwitchCallback(
        target_mode="bf16_int8_kahan",
        switch_at_fraction=None,
        switch_at_lr_ratio=0.25,
    )
    ctrl = _TrainerControl()
    # Warmup ramp must not trigger.
    for step, lr in [(1, 1e-5), (2, 5e-5), (3, 1e-4)]:
        cb.on_step_end(
            None,
            _TrainerState(global_step=step, max_steps=10),
            ctrl,
            optimizer=opt,
            lr_scheduler=_LRSchedulerProbe(lr),
        )
        assert opt.mode == "bf16_sr_noeco"

    # Above threshold during decay -> no switch yet.
    cb.on_step_end(
        None,
        _TrainerState(global_step=4, max_steps=10),
        ctrl,
        optimizer=opt,
        lr_scheduler=_LRSchedulerProbe(3e-5),
    )
    assert opt.mode == "bf16_sr_noeco"

    # At <= 0.25 * 1e-4 = 2.5e-5 -> triggers switch.
    cb.on_step_end(
        None,
        _TrainerState(global_step=5, max_steps=10),
        ctrl,
        optimizer=opt,
        lr_scheduler=_LRSchedulerProbe(2.5e-5),
    )
    assert opt.mode == "bf16_int8_kahan"

def test_tail_switch_resume_idempotent_does_not_reinit_kahan() -> None:
    m, opt = _make_model_and_opt(mode="bf16_int8_kahan")
    p = next(m.parameters())
    sentinel = torch.full_like(opt.state[p]["kahan_i8"], 17)
    opt.state[p]["kahan_i8"].copy_(sentinel)

    calls: list[str] = []
    orig_switch = opt.switch_mode

    def _spy(mode: str) -> dict[str, Any]:
        calls.append(mode)
        return orig_switch(mode)

    opt.switch_mode = _spy  # type: ignore[method-assign]
    cb = ZipSRTailSwitchCallback(target_mode="bf16_int8_kahan", switch_at_fraction=0.85)
    cb.on_step_end(
        None,
        _TrainerState(global_step=90, max_steps=100),
        _TrainerControl(),
        optimizer=_OptWrapper(opt),
    )
    assert calls == []
    assert torch.equal(opt.state[p]["kahan_i8"], sentinel)

def test_tail_switch_drives_host_polyak_ema_tail_uniform_and_inv_lr() -> None:
    # 1) tail_uniform: skips < 0.75, accumulates >= 0.75.
    m1, opt1 = _make_model_and_opt(mode="bf16_sr_noeco", lr=1e-3)
    ema_u = HostPolyakEMA(m1, mode="swa", swa_weight_mode="tail_uniform", update_every=1)
    cb_u = ZipSRTailSwitchCallback(
        target_mode="bf16_int8_kahan",
        switch_at_fraction=0.85,
        ema=ema_u,
    )
    for step in (5, 7, 8, 9):
        cb_u.on_step_end(
            None,
            _TrainerState(global_step=step, max_steps=10),
            _TrainerControl(),
            optimizer=opt1,
        )
    ema_u.wait()
    assert ema_u.num_updates == 2  # steps 8 (0.8) and 9 (0.9)
    assert opt1.mode == "bf16_int8_kahan"
    ema_u.close()

    # 2) inv_lr: skips step 1 when lr==0.0 and progress < 0.50, accumulates >= 0.50.
    m2, opt2 = _make_model_and_opt(mode="bf16_sr_noeco", lr=1e-3)
    ema_i = HostPolyakEMA(m2, mode="swa", swa_weight_mode="inv_lr", update_every=1)
    cb_i = ZipSRTailSwitchCallback(
        target_mode="bf16_int8_kahan",
        switch_at_fraction=0.85,
        ema=ema_i,
        ema_start_fraction=0.50,
    )
    for step, lr in [(1, 0.0), (2, 1e-3), (5, 8e-4), (8, 2e-4), (10, 5e-5)]:
        cb_i.on_step_end(
            None,
            _TrainerState(global_step=step, max_steps=10),
            _TrainerControl(),
            optimizer=opt2,
            lr_scheduler=_LRSchedulerProbe(lr),
        )
    ema_i.wait()
    assert ema_i.num_updates == 3  # steps 5, 8, 10
    assert opt2.mode == "bf16_int8_kahan"
    ema_i.close()

def test_tail_switch_import_safe_without_transformers() -> None:
    probe = r"""
import sys
sys.path[:0] = [sys.argv[1]]
sys.modules["transformers"] = None
import zipsr_adamw.integrations as integ
assert "transformers" not in [k for k, v in sys.modules.items() if v is not None]
cb_cls = integ.ZipSRTailSwitchCallback
assert cb_cls.__mro__[1].__name__ == "_BaseTrainerCallback"
cb = cb_cls()
assert cb.target_mode == "bf16_int8_kahan"
print("NO_HF_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "NO_HF_OK" in proc.stdout

def test_tail_switch_skips_tail_swa_update_when_max_steps_zero() -> None:
    for swa_mode in ("tail_uniform", "poly_suffix", "inv_lr"):
        m, opt = _make_model_and_opt(mode="bf16_sr_noeco", lr=1e-3)
        ema = HostPolyakEMA(m, mode="swa", swa_weight_mode=swa_mode, update_every=1)
        cb = ZipSRTailSwitchCallback(
            target_mode="bf16_int8_kahan",
            switch_at_fraction=0.85,
            ema=ema,
        )
        cb.on_step_end(
            None,
            _TrainerState(global_step=3, max_steps=0),
            _TrainerControl(),
            optimizer=opt,
            lr_scheduler=_LRSchedulerProbe(1e-3),
        )
        ema.wait()
        assert ema.num_updates == 0, swa_mode
        assert opt.mode == "bf16_sr_noeco"
        ema.close()

def test_tail_switch_handles_unstepped_scheduler_attribute_error() -> None:
    class _UnsteppedScheduler:
        def get_last_lr(self) -> list[float]:
            raise AttributeError("_last_lr not initialized before first step()")

    _m, opt = _make_model_and_opt(mode="bf16_sr_noeco", lr=1e-3)
    cb = ZipSRTailSwitchCallback(
        target_mode="bf16_int8_kahan",
        switch_at_fraction=None,
        switch_at_lr_ratio=0.5,
    )
    cb.on_step_end(
        None,
        _TrainerState(global_step=1, max_steps=10),
        _TrainerControl(),
        optimizer=opt,
        lr_scheduler=_UnsteppedScheduler(),
    )
    assert cb._peak_lr == pytest.approx(1e-3)
    assert opt.mode == "bf16_sr_noeco"

    opt.param_groups[0]["lr"] = 4e-4
    cb.on_step_end(
        None,
        _TrainerState(global_step=2, max_steps=10),
        _TrainerControl(),
        optimizer=opt,
        lr_scheduler=_UnsteppedScheduler(),
    )
    assert opt.mode == "bf16_int8_kahan"
def test_s4_attach_fullft_axolotl_and_llamafactory_hooks() -> None:
    from zipsr_adamw.integrations import ZipSRAxolotlPlugin, attach_zipsr_fullft, build_llamafactory_zipsr_optimizer, register_llamafactory_v1_plugin
    class _FakeTrainer:
        def __init__(self) -> None:
            self.model = nn.Sequential(nn.Embedding(32, 16), nn.Linear(16, 16))
            self.args = type("A", (), {"learning_rate": 2e-5, "weight_decay": 0.01, "gradient_accumulation_steps": 2})()
            self.optimizer = None
            self.callbacks: list[Any] = []
        def add_callback(self, cb: Any) -> None:
            self.callbacks.append(cb)
    tr = _FakeTrainer()
    b = attach_zipsr_fullft(tr, vram_budget_gb=16.0, use_liger=False, pin_memory=False)
    try:
        assert tr.optimizer is b.optimizer and len(tr.callbacks) == 1
        assert hasattr(tr, "zipsr_chunked_ce_loss_fn")
    finally:
        b.detach()
    reg = register_llamafactory_v1_plugin()
    assert "zipsr_adamw_4bit" in reg
    opt_lf = build_llamafactory_zipsr_optimizer(nn.Linear(8, 8), tr.args, use_triton=False)
    assert opt_lf.param_groups
    ax = ZipSRAxolotlPlugin(use_triton=False)
    opt_factory, kw = ax.get_optimizer_cls_and_kwargs(tr.args, nn.Linear(8, 8))
    assert callable(opt_factory) and not isinstance(opt_factory, torch.optim.Optimizer)
    opt_ax = opt_factory(None, **kw)
    assert opt_ax.param_groups and kw["grad_accum"] == 2
