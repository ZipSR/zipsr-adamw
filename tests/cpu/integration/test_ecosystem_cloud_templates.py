# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU static AST, schema, and negative-control tests (`NC-9..NC-12`) for Track A/B templates."""
from __future__ import annotations

import ast
import importlib.util
import json
from typing import Any

import pytest

from tests.conftest import REPO_ROOT
from zipsr_adamw.integrations.ecosystem import (
    LAMBDA_CANONICAL_LAUNCH_URL,
    STATUS_SILICON_VERIFIED,
    STATUS_UPSTREAM_DRAFTED,
    validate_cloud_template_truthfulness,
    validate_lambda_launch_contract,
    validate_modal_template_ast,
    validate_skypilot_yaml_contract,
)


def _optional_yaml_load(text: str) -> dict[str, Any] | None:
    if importlib.util.find_spec("yaml") is None:
        return None
    import yaml  # type: ignore[import-untyped]

    loaded = yaml.safe_load(text)
    return loaded if isinstance(loaded, dict) else None


def test_track_a_ecosystem_examples_parse_and_legacy_torchtune() -> None:
    eco_dir = REPO_ROOT / "examples" / "ecosystem"
    py_files = sorted(eco_dir.glob("*.py"))
    assert len(py_files) == 5
    for py_path in py_files:
        ast.parse(py_path.read_text(encoding="utf-8"), filename=py_path.name)

    tt_text = (eco_dir / "torchtune_zipsr_legacy.yaml").read_text(encoding="utf-8")
    assert "LEGACY_MAINTENANCE_STOPPED" in tt_text
    assert "_component_: zipsr_adamw.ZipSRAdamW" in tt_text

    ax_text = (REPO_ROOT / "examples" / "axolotl_zipsr_config.yaml").read_text(encoding="utf-8")
    assert "axolotl.plugins" in ax_text and "optimizer: zipsr_adamw_4bit" in ax_text


def test_tier1_silicon_verified_cloud_templates_pass_truthfulness() -> None:
    cloud_dir = REPO_ROOT / "examples" / "cloud"

    # Runpod 4-file bundle (`a40d7f88e89d2bdc`, SECURE cloud).
    rp_dir = cloud_dir / "runpod"
    rp_readme = (rp_dir / "README.md").read_text(encoding="utf-8")
    rp_sh = (rp_dir / "runpod_qwen25_7b_secure.sh").read_text(encoding="utf-8")
    rp_json_txt = (rp_dir / "runpod_template.example.json").read_text(encoding="utf-8")
    rp_docker = (rp_dir / "Dockerfile.snippet").read_text(encoding="utf-8")
    for text in (rp_readme, rp_sh, rp_json_txt, rp_docker):
        res = validate_cloud_template_truthfulness(
            text, expected_status=STATUS_SILICON_VERIFIED, required_sha16s=("a40d7f88e89d2bdc",)
        )
        assert res["status"] == STATUS_SILICON_VERIFIED
    rp_doc = json.loads(rp_json_txt)
    assert rp_doc["cloudType"] == "SECURE"

    # Hot Aisle ROCm MI300X 32B dual anchor (`ee2e1621522e4fc5`, `6c28c8da8df9e231`) + DS_BUILD_OPS=0.
    ha_text = (cloud_dir / "hotaisle_rocm_mi300x_32b.sh").read_text(encoding="utf-8")
    ha_res = validate_cloud_template_truthfulness(
        ha_text,
        expected_status=STATUS_SILICON_VERIFIED,
        required_sha16s=("ee2e1621522e4fc5", "6c28c8da8df9e231"),
    )
    assert ha_res["status"] == STATUS_SILICON_VERIFIED
    assert "DS_BUILD_OPS=0" in ha_text and "grad_accum_dtype" in ha_text

    # phoenixNAP Intel Max 1100 PVC 14B (`6a9e1fd316e72f02`, `28fd3eda1c4ba1ba`), zero executable empty_cache.
    pvc_text = (cloud_dir / "phoenixnap_xpu_pvc_14b.sh").read_text(encoding="utf-8")
    pvc_res = validate_cloud_template_truthfulness(
        pvc_text,
        expected_status=STATUS_SILICON_VERIFIED,
        required_sha16s=("6a9e1fd316e72f02", "28fd3eda1c4ba1ba"),
        require_no_xpu_empty_cache=True,
    )
    assert pvc_res["status"] == STATUS_SILICON_VERIFIED
    assert "ZIPSR_MUON_SYRK_MODE" in pvc_text and "3.9.1" in pvc_text

    # Vast / Colab Blackwell sm_120 (`7886d6ade5dcea9c`), default 3.0625 B/p, Split-MXFP8 experimental.
    bw_text = (cloud_dir / "vast_colab_blackwell.sh").read_text(encoding="utf-8")
    bw_res = validate_cloud_template_truthfulness(
        bw_text, expected_status=STATUS_SILICON_VERIFIED, required_sha16s=("7886d6ade5dcea9c",)
    )
    assert bw_res["status"] == STATUS_SILICON_VERIFIED
    assert "EXPERIMENTAL_SFT_RLVR_PREFERRED" in bw_text and "bf16_sr_noeco" in bw_text


def test_tier2_drafted_modal_lambda_skypilot_contracts() -> None:
    cloud_dir = REPO_ROOT / "examples" / "cloud"

    modal_src = (cloud_dir / "modal_zipsr_7b_full_ft.py").read_text(encoding="utf-8")
    modal_res = validate_modal_template_ast(modal_src)
    assert modal_res["status"] == STATUS_UPSTREAM_DRAFTED and modal_res["has_app"] is True
    assert modal_res["has_volume"] is True and modal_res["has_add_local_file"] is True and modal_res["has_py311"] is True

    lam_sh = (cloud_dir / "lambda_zipsr_full_ft.sh").read_text(encoding="utf-8")
    lam_payload = json.loads((cloud_dir / "lambda_launch_payload.example.json").read_text(encoding="utf-8"))
    lam_res = validate_lambda_launch_contract(lam_payload, script_text=lam_sh)
    assert lam_res["status"] == STATUS_UPSTREAM_DRAFTED and lam_res["ssh_key_count"] == 1
    assert LAMBDA_CANONICAL_LAUNCH_URL in lam_sh

    sky_text = (REPO_ROOT / "examples" / "skypilot" / "zipsr_elastic_train.yaml").read_text(encoding="utf-8")
    sky_doc = _optional_yaml_load(sky_text) or {
        "resources": {
            "accelerators": "H100:8",
            "use_spot": True,
            "job_recovery": {"strategy": "FAILOVER"},
        }
    }
    sky_res = validate_skypilot_yaml_contract(sky_text, sky_doc)
    assert sky_res["status"] == STATUS_UPSTREAM_DRAFTED and sky_res["elastic_env_ok"] is True
    assert "job_recovery:" in sky_text and "use_spot: true" in sky_text and "accelerators:" in sky_text


def test_nc9_modal_deprecated_api_rejected() -> None:
    """NC-9: Modal Stub, copy_local_file, and Python 3.10 all fail closed."""
    hdr = "# STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD\n# SDK_VERSION: modal==1.7.1\nimport modal\n"
    with pytest.raises(ValueError, match="MODAL_DEPRECATED_STUB_FORBIDDEN"):
        validate_modal_template_ast(hdr + 'app = modal.Stub("old")\n')
    with pytest.raises(ValueError, match="MODAL_DEPRECATED_COPY_FORBIDDEN"):
        validate_modal_template_ast(
            hdr + 'app = modal.App("x")\nimg = modal.Image.debian_slim(python_version="3.11").copy_local_file("a", "b")\n'
        )
    with pytest.raises(ValueError, match="MODAL_PYTHON_310_FORBIDDEN"):
        validate_modal_template_ast(
            hdr + 'app = modal.App("x")\nimg = modal.Image.debian_slim(python_version="3.10")\n'
        )


def test_nc10_lambda_deprecated_domain_quantity_and_multi_ssh_rejected() -> None:
    """NC-10: Deprecated Lambda domains, removed quantity field, and len(ssh_key_names) != 1 fail closed."""
    good_payload = {
        "region_name": "us-west-1",
        "instance_type_name": "gpu_8x_h100_sxm5",
        "ssh_key_names": ["my-key"],
    }
    with pytest.raises(ValueError, match="LAMBDA_FORBIDDEN_QUANTITY_FIELD"):
        validate_lambda_launch_contract({**good_payload, "quantity": 2})
    with pytest.raises(ValueError, match="LAMBDA_SSH_KEY_NAMES_MUST_HAVE_LEN_1"):
        validate_lambda_launch_contract({**good_payload, "ssh_key_names": ["k1", "k2"]})
    with pytest.raises(ValueError, match="LAMBDA_DEPRECATED_DOMAIN_FORBIDDEN"):
        validate_lambda_launch_contract(
            good_payload,
            script_text="# STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD\ncurl https://cloud.lambdalabs.com/api/v1/instance-operations/launch\n",
        )
    with pytest.raises(ValueError, match="LAMBDA_DEPRECATED_DOMAIN_FORBIDDEN"):
        validate_lambda_launch_contract(
            good_payload,
            script_text="# STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD\ncurl https://cloud.lambda.ai/api/v1/instance-operations/launch\n",
        )
    with pytest.raises(ValueError, match="LAMBDA_LITERAL_SECRET_FORBIDDEN"):
        validate_lambda_launch_contract({**good_payload, "name": "secret_AbCdEfGh12345678"})


def test_nc11_pvc_executable_xpu_empty_cache_rejected() -> None:
    """NC-11: Injecting executable torch.xpu.empty_cache() into PVC template fails closed."""
    bad_pvc = (
        "# STATUS: SILICON_VERIFIED\n"
        "# RECEIPT_SHA16: 6a9e1fd316e72f02, 28fd3eda1c4ba1ba\n"
        "python3 -c 'import torch; torch.xpu.empty_cache()'\n"
    )
    with pytest.raises(ValueError, match="PVC_EXECUTABLE_XPU_EMPTY_CACHE_FORBIDDEN"):
        validate_cloud_template_truthfulness(
            bad_pvc,
            expected_status=STATUS_SILICON_VERIFIED,
            required_sha16s=("6a9e1fd316e72f02", "28fd3eda1c4ba1ba"),
            require_no_xpu_empty_cache=True,
        )


def test_nc12_dual_track_truthfulness_violations_rejected() -> None:
    """NC-12: Missing STATUS header, Tier-1 missing sha16, and Tier-2 fabricated benchmarks all fail closed."""
    with pytest.raises(ValueError, match="MISSING_OR_INVALID_CLOUD_STATUS_HEADER"):
        validate_cloud_template_truthfulness("# no status header here\necho hi\n")
    with pytest.raises(ValueError, match="TIER1_MISSING_RECEIPT_SHA16"):
        validate_cloud_template_truthfulness("# STATUS: SILICON_VERIFIED\necho hi\n")
    with pytest.raises(ValueError, match="TIER1_MISSING_REQUIRED_SHA16"):
        validate_cloud_template_truthfulness(
            "# STATUS: SILICON_VERIFIED\n# RECEIPT_SHA16: 6c28c8da8df9e231\n",
            required_sha16s=("ee2e1621522e4fc5", "6c28c8da8df9e231"),
        )
    with pytest.raises(ValueError, match="TIER2_FABRICATED_BENCHMARK_FORBIDDEN"):
        validate_cloud_template_truthfulness(
            "# STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD\n# Achieves 2450.5 tok/s on Modal\n"
        )
    with pytest.raises(ValueError, match="TIER2_FABRICATED_BENCHMARK_FORBIDDEN"):
        validate_cloud_template_truthfulness(
            "# STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD\n# Verified 24.5 GiB peak VRAM\n"
        )
    with pytest.raises(ValueError, match="SKYPILOT_MISSING_ELASTIC_ENV"):
        validate_skypilot_yaml_contract("# STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD\nname: bad\n")
    with pytest.raises(ValueError, match="SKYPILOT_MISSING_RESOURCE_KEY"):
        validate_skypilot_yaml_contract(
            "# STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD\n"
            "run: echo $SKYPILOT_NUM_NODES $SKYPILOT_NODE_RANK $SKYPILOT_NODE_IPS\n",
            {"resources": {"accelerators": "H100:8", "use_spot": True}},
        )
