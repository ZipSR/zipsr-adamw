# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Dual-track truthfulness and static schema validators for Track B cloud recipes."""
from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from typing import Any

STATUS_SILICON_VERIFIED: str = "SILICON_VERIFIED"
STATUS_UPSTREAM_DRAFTED: str = "UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD"
VALID_CLOUD_STATUSES: frozenset[str] = frozenset({STATUS_SILICON_VERIFIED, STATUS_UPSTREAM_DRAFTED})
LAMBDA_CANONICAL_LAUNCH_URL: str = "https://cloud.lambda.com/api/v1/instance-operations/launch"
_HEADER_KEY_RE = re.compile(r"\b(STATUS|RECEIPT_SHA16|SDK_VERSION|PROVIDER)\s*:\s*([^\n|]+)")
_SHA16_RE = re.compile(r"\b[0-9a-f]{16}\b")
_TIER2_BENCH_RE = re.compile(
    r"(?i)(?:\b\d+(?:\.\d+)?\s*(?:tok/s|tokens/s|tflops|gib/s|gb/s|mb/s)\b"
    r"|\b(?:measured|achieved|verified|observed)\s+\d+(?:\.\d+)?\s*(?:gib|gb|ms|s)\b)"
)
_DEPRECATED_LAMBDA_DOMAINS: tuple[str, ...] = ("cloud.lambdalabs.com", "cloud.lambda.ai")
_SECRET_LITERAL_RE = re.compile(r"(?:secret_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9]{16,}|Bearer\s+[A-Za-z0-9._-]{20,})")
_XPU_EMPTY_CACHE_RE = re.compile(r"\btorch\.xpu\.empty_cache\s*\(")


def parse_cloud_template_header(text: str, *, max_header_lines: int = 25) -> dict[str, str]:
    """Parse structured truthfulness metadata (`STATUS`, `RECEIPT_SHA16`, `SDK_VERSION`) from top lines."""
    head = "\n".join(text.splitlines()[: int(max_header_lines)])
    parsed: dict[str, str] = {}
    for match in _HEADER_KEY_RE.finditer(head):
        key = match.group(1).strip()
        val = match.group(2).strip().rstrip('",}')
        if key not in parsed:
            parsed[key] = val
    return parsed


def _has_executable_xpu_empty_cache(text: str) -> bool:
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        code_part = stripped.split("#", 1)[0]
        if _XPU_EMPTY_CACHE_RE.search(code_part):
            return True
    return False


def validate_cloud_template_truthfulness(
    text: str,
    *,
    expected_status: str | None = None,
    required_sha16s: Sequence[str] = (),
    require_no_xpu_empty_cache: bool = False,
) -> dict[str, Any]:
    """Enforce Tier-1 silicon provenance (`RECEIPT_SHA16`) and Tier-2 zero-fabricated-benchmark rules."""
    header = parse_cloud_template_header(text)
    status = header.get("STATUS", "")
    if status not in VALID_CLOUD_STATUSES:
        raise ValueError(
            f"MISSING_OR_INVALID_CLOUD_STATUS_HEADER: expected STATUS in {sorted(VALID_CLOUD_STATUSES)}, got {status!r}."
        )
    if expected_status is not None and status != expected_status:
        raise ValueError(f"Expected STATUS={expected_status!r}, got {status!r}.")
    sha_tokens = _SHA16_RE.findall(header.get("RECEIPT_SHA16", ""))
    if status == STATUS_SILICON_VERIFIED:
        if not sha_tokens:
            raise ValueError("TIER1_MISSING_RECEIPT_SHA16: SILICON_VERIFIED templates require >=1 16-hex RECEIPT_SHA16.")
        missing = [req for req in required_sha16s if req not in sha_tokens]
        if missing:
            raise ValueError(f"TIER1_MISSING_REQUIRED_SHA16: missing {missing}; found {sha_tokens}.")
    elif _TIER2_BENCH_RE.search(text):
        raise ValueError(
            "TIER2_FABRICATED_BENCHMARK_FORBIDDEN: UPSTREAM_API_DRAFTED templates must contain zero throughput/VRAM claims."
        )
    if require_no_xpu_empty_cache and _has_executable_xpu_empty_cache(text):
        raise ValueError(
            "PVC_EXECUTABLE_XPU_EMPTY_CACHE_FORBIDDEN: executable torch.xpu.empty_cache() triggers Level-Zero USM retention."
        )
    return {"status": status, "receipt_sha16s": tuple(sha_tokens), "sdk_version": header.get("SDK_VERSION", "")}


def _inspect_modal_attr(attr: str, flags: dict[str, bool]) -> None:
    if attr == "Stub":
        raise ValueError("MODAL_DEPRECATED_STUB_FORBIDDEN: use modal.App instead of modal.Stub.")
    if attr in ("copy_local_file", "copy_local_dir"):
        raise ValueError(f"MODAL_DEPRECATED_COPY_FORBIDDEN: {attr} removed; use add_local_file/dir.")
    if attr == "App":
        flags["has_app"] = True
    elif attr == "Volume":
        flags["has_volume"] = True
    elif attr == "add_local_file":
        flags["has_add_local_file"] = True


def _inspect_modal_py_kw(node: ast.keyword, flags: dict[str, bool]) -> None:
    if node.arg != "python_version" or not isinstance(node.value, ast.Constant):
        return
    if not isinstance(node.value.value, str):
        return
    ver = node.value.value.strip()
    if ver.startswith("3.10"):
        raise ValueError("MODAL_PYTHON_310_FORBIDDEN: modal==1.7.1 requires Python >= 3.11.")
    if ver.startswith("3.11") or ver.startswith("3.12"):
        flags["has_py311"] = True


def _scan_modal_ast(tree: ast.AST) -> dict[str, bool]:
    flags = {
        "has_app": False,
        "has_volume": False,
        "has_add_local_file": False,
        "has_py311": False,
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            _inspect_modal_attr(node.attr, flags)
        elif isinstance(node, ast.keyword):
            _inspect_modal_py_kw(node, flags)
    return flags


def validate_modal_template_ast(source: str) -> dict[str, Any]:
    """Statically verify Modal `1.7.1` template syntax, modern APIs, and Tier-2 truthfulness."""
    truth = validate_cloud_template_truthfulness(source, expected_status=STATUS_UPSTREAM_DRAFTED)
    tree = ast.parse(source)
    flags = _scan_modal_ast(tree)
    missing = [k for k, ok in flags.items() if not ok]
    if missing:
        raise ValueError(f"MODAL_TEMPLATE_MISSING_REQUIRED_API: missing {missing}.")
    return {**truth, **flags}


def _check_lambda_domains_and_secrets(text: str) -> None:
    low = text.lower()
    for bad_dom in _DEPRECATED_LAMBDA_DOMAINS:
        if bad_dom in low:
            raise ValueError(
                f"LAMBDA_DEPRECATED_DOMAIN_FORBIDDEN: found {bad_dom!r}; use {LAMBDA_CANONICAL_LAUNCH_URL}."
            )
    if _SECRET_LITERAL_RE.search(text):
        raise ValueError("LAMBDA_LITERAL_SECRET_FORBIDDEN: placeholder env var required, never raw secrets.")


def validate_lambda_launch_contract(
    payload: Mapping[str, Any],
    *,
    script_text: str | None = None,
) -> dict[str, Any]:
    """Validate Lambda Cloud API v1 launch payload and optional shell launcher script."""
    if "quantity" in payload:
        raise ValueError("LAMBDA_FORBIDDEN_QUANTITY_FIELD: 'quantity' is absent in current OpenAPI v1 launch schema.")
    for req_key in ("region_name", "instance_type_name"):
        val = payload.get(req_key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"LAMBDA_MISSING_REQUIRED_FIELD: {req_key!r} must be a non-empty string.")
    ssh_keys = payload.get("ssh_key_names")
    if not isinstance(ssh_keys, (list, tuple)) or len(ssh_keys) != 1 or not isinstance(ssh_keys[0], str) or not ssh_keys[0].strip():
        raise ValueError("LAMBDA_SSH_KEY_NAMES_MUST_HAVE_LEN_1: ssh_key_names must contain exactly 1 key name.")
    _check_lambda_domains_and_secrets(str(dict(payload)))
    truth: dict[str, Any] = {"status": STATUS_UPSTREAM_DRAFTED}
    if script_text is not None:
        truth = validate_cloud_template_truthfulness(script_text, expected_status=STATUS_UPSTREAM_DRAFTED)
        _check_lambda_domains_and_secrets(script_text)
        if LAMBDA_CANONICAL_LAUNCH_URL not in script_text:
            raise ValueError(f"LAMBDA_MISSING_CANONICAL_ENDPOINT: expected {LAMBDA_CANONICAL_LAUNCH_URL}.")
    return {**truth, "ssh_key_count": len(ssh_keys), "region_name": payload["region_name"]}


def validate_skypilot_yaml_contract(
    text: str,
    parsed_doc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate SkyPilot `0.15.0` elastic Spot recovery template and env-var wiring."""
    truth = validate_cloud_template_truthfulness(text, expected_status=STATUS_UPSTREAM_DRAFTED)
    for env_var in ("SKYPILOT_NUM_NODES", "SKYPILOT_NODE_RANK", "SKYPILOT_NODE_IPS"):
        if env_var not in text:
            raise ValueError(f"SKYPILOT_MISSING_ELASTIC_ENV: template must consume {env_var}.")
    if parsed_doc is not None:
        res = parsed_doc.get("resources")
        if not isinstance(res, Mapping):
            raise ValueError("SKYPILOT_MISSING_RESOURCES: top-level 'resources' mapping is required.")
        for key in ("accelerators", "use_spot", "job_recovery"):
            if key not in res:
                raise ValueError(f"SKYPILOT_MISSING_RESOURCE_KEY: resources.{key} is required.")
        recovery = res.get("job_recovery")
        if not isinstance(recovery, Mapping) or "strategy" not in recovery:
            raise ValueError("SKYPILOT_INVALID_JOB_RECOVERY: resources.job_recovery.strategy is required.")
    return {**truth, "elastic_env_ok": True}


__all__ = [
    "LAMBDA_CANONICAL_LAUNCH_URL",
    "STATUS_SILICON_VERIFIED",
    "STATUS_UPSTREAM_DRAFTED",
    "VALID_CLOUD_STATUSES",
    "parse_cloud_template_header",
    "validate_cloud_template_truthfulness",
    "validate_lambda_launch_contract",
    "validate_modal_template_ast",
    "validate_skypilot_yaml_contract",
]
