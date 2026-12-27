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
"""Integration tests locking LeRobot PR #5829 ABI, pure-tensor safetensors, and v0.2.5 resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations import LeRobotHostEMA, ZipSRLeRobotOptimizer, tag_lerobot_policy_for_zipsr
from zipsr_adamw.integrations.lerobot import _build_lerobot_optimizer_from_params

class _MiniVLA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_tower = nn.Linear(128, 128, bias=False)
        self.language_model = nn.Linear(128, 128, bias=False)
        self.action_in_proj = nn.Linear(7, 128, bias=False)
        self.action_out_proj = nn.Linear(128, 7, bias=False)

def test_lerobot_safetensors_pure_tensor_state_dict_and_host_ema(tmp_path: Path) -> None:
    policy = _MiniVLA()
    tagged = tag_lerobot_policy_for_zipsr(policy)
    assert tagged == 4
    named_dict = dict(policy.named_parameters())
    opt = _build_lerobot_optimizer_from_params(
        named_dict, lr=1e-4, mode="bf16_int8_kahan", vlm_lr_scale=0.1, use_triton=False
    )
    assert isinstance(opt, ZipSRLeRobotOptimizer)
    for p in policy.parameters():
        p.grad = torch.randn_like(p)
    opt.step()

    sd = opt.state_dict()
    assert "zipsr_meta" not in sd
    assert "_zipsr_meta_json" in sd["param_groups"][0]
    # Every value inside state[pid] MUST be a pure torch.Tensor (safetensors safe!).
    assert sd["state"]
    for pid, st in sd["state"].items():
        for k, v in st.items():
            assert isinstance(v, torch.Tensor), f"state[{pid}][{k}] is {type(v).__name__}, not Tensor"

    # Full reload round-trip preserves Schema v2 validation and tensor state.
    opt_fresh = _build_lerobot_optimizer_from_params(
        dict(policy.named_parameters()),
        lr=1e-4,
        mode="bf16_int8_kahan",
        vlm_lr_scale=0.1,
        use_triton=False,
    )
    opt_fresh.load_state_dict(sd)
    assert "_zipsr_meta_json" not in opt_fresh.param_groups[0]
    assert len(opt_fresh.state) == len(opt.state)

    # LeRobotHostEMA save_pretrained / from_pretrained round-trip (weights_only=True).
    ema = LeRobotHostEMA(policy, mode="edm2_power", sigma_rel=0.10, update_every=1)
    ema.update(step=1)
    saved_dir = tmp_path / "lerobot_ema"
    ema.save_pretrained(saved_dir)
    ema2 = LeRobotHostEMA.from_pretrained(saved_dir, policy)
    assert ema2.report_memory_bytes()["gpu_persistent_bytes"] == 0
    assert ema2._ema.sigma_rel == pytest.approx(0.10)
    ema2.close()

def _assert_recursive_dict_keys_equal(target: Any, source: Any) -> None:
    """Mirror LeRobot's strict recursive key check in deserialize_json_into_object."""
    if isinstance(target, dict) and isinstance(source, dict):
        assert set(target.keys()) == set(source.keys()), (
            f"Dictionary keys do not match: {sorted(target.keys())} vs {sorted(source.keys())}"
        )
        for k in target:
            _assert_recursive_dict_keys_equal(target[k], source[k])

@pytest.mark.parametrize("mode", ["bf16_sr_noeco", "bf16_int8_kahan"])
def test_lerobot_strict_param_group_keys_and_legacy_v025_resume(mode: str) -> None:
    def _make_pair() -> tuple[_MiniVLA, ZipSRLeRobotOptimizer]:
        torch.manual_seed(17)
        m = _MiniVLA()
        tag_lerobot_policy_for_zipsr(m)
        o = _build_lerobot_optimizer_from_params(
            dict(m.named_parameters()),
            lr=1e-4,
            mode=mode,
            vlm_lr_scale=0.1,
            use_triton=False,
        )
        assert isinstance(o, ZipSRLeRobotOptimizer)
        return m, o

    policy, opt = _make_pair()
    fresh_policy, opt_fresh = _make_pair()
    fresh_sd = opt_fresh.state_dict()

    for p in policy.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    stepped_sd = opt.state_dict()

    # Dynamic key maps must stay folded inside `_zipsr_meta_json`, never added to param_groups[0].
    for g in stepped_sd["param_groups"]:
        assert "_zipsr_tuple_keys" not in g
        assert "_zipsr_scalar_keys" not in g
        assert "_zipsr_float_keys" not in g
    assert "_zipsr_meta_json" in fresh_sd["param_groups"][0]
    assert "_zipsr_meta_json" in stepped_sd["param_groups"][0]
    _assert_recursive_dict_keys_equal(
        {"param_groups": fresh_sd["param_groups"]},
        {"param_groups": stepped_sd["param_groups"]},
    )

    opt_fresh.load_state_dict(stepped_sd)
    with torch.no_grad():
        for p_dst, p_src in zip(fresh_policy.parameters(), policy.parameters(), strict=True):
            p_dst.copy_(p_src)
    # Identical next step after resume.
    grads = [torch.randn_like(p) for p in policy.parameters()]
    for p, fp, g in zip(policy.parameters(), fresh_policy.parameters(), grads, strict=True):
        p.grad = g.clone()
        fp.grad = g.clone()
    opt.step()
    opt_fresh.step()
    for p, fp in zip(policy.parameters(), fresh_policy.parameters(), strict=True):
        assert torch.equal(p, fp)

    # Backward compatibility: accept legacy v0.2.3-v0.2.5 top-level key maps on param_groups[0].
    import copy
    import json

    legacy_sd = copy.deepcopy(stepped_sd)
    env = json.loads(legacy_sd["param_groups"][0]["_zipsr_meta_json"])
    for key in ("_zipsr_tuple_keys", "_zipsr_scalar_keys", "_zipsr_float_keys"):
        if key in env:
            legacy_sd["param_groups"][0][key] = env.pop(key)
    legacy_sd["param_groups"][0]["_zipsr_meta_json"] = json.dumps(env, sort_keys=True)
    _, opt_legacy = _make_pair()
    opt_legacy.load_state_dict(legacy_sd)
    assert len(opt_legacy.state) == len(opt.state)
    assert "_zipsr_scalar_keys" not in opt_legacy.param_groups[0]
    assert "_zipsr_tuple_keys" not in opt_legacy.param_groups[0]
    assert "_zipsr_float_keys" not in opt_legacy.param_groups[0]
