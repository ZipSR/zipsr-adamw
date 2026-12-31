# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Contracts for `README.md` `ZipSRMuon` snippet (`INFRA-02`) and release/CI workflows (`INFRA-05`, `INFRA-08`, `GUARD-W1B-FIX-04`)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRMuon
from zipsr_adamw.integrations.muon import MuonWithZipSRAux

_REPO_ROOT = Path(__file__).resolve().parents[3]
_WORKFLOWS = _REPO_ROOT / ".github" / "workflows"


def _validate_release_workflow(text: str) -> list[str]:
    """Stdlib-only structural validator for `release.yml` checkout ref, version & tag commit guards."""
    errors: list[str] = []
    checkout_refs = re.findall(
        r"uses:\s*actions/checkout@[0-9a-f]{40}.*?\n\s*with:\s*\n((?:\s{10,}.*\n)*)",
        text,
    )
    if len(checkout_refs) < 2:
        errors.append(f"expected >=2 checkout blocks, found {len(checkout_refs)}")
    for idx, block in enumerate(checkout_refs):
        if "ref: ${{ inputs.tag_name || github.ref }}" not in block:
            errors.append(f"checkout[{idx}] missing ref binding to inputs.tag_name || github.ref")

    m_ver = re.search(
        r"- name: Verify tag matches pyproject\.toml version\n(.*?)(?:\n      - name:|\Z)",
        text,
        re.S,
    )
    if m_ver is None:
        errors.append("missing 'Verify tag matches pyproject.toml version' step")
    else:
        body = m_ver.group(1)
        if "github.event_name == 'workflow_dispatch'" not in body or "inputs.tag_name != ''" not in body:
            errors.append("version verification step must cover workflow_dispatch with inputs.tag_name != ''")
        if "inputs.tag_name || github.ref_name" not in body:
            errors.append("version verification step must resolve TAG_NAME from inputs.tag_name || github.ref_name")

    if 'git rev-parse --verify "refs/tags/${TAG_NAME}^{commit}"' not in text:
        errors.append("missing GUARD-W1B-FIX-04 refs/tags/<tag>^{commit} hash verification")
    if "inputs.dry_run == false && inputs.tag_name != ''" not in text:
        errors.append("missing workflow_dispatch non-dry-run guard condition")
    if 'test "${TAG_COMMIT}" = "${HEAD_COMMIT}"' not in text:
        errors.append("missing strict TAG_COMMIT == HEAD_COMMIT equality assertion")
    return errors


def test_readme_zipsr_muon_snippet_executes_and_rejects_lr_kwarg() -> None:
    """`INFRA-02`: regex-extracted `README.md` `ZipSRMuon` snippet succeeds; `lr=` raises `TypeError`."""
    readme = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"opt = (ZipSRMuon\([^)]+\));\s*(opt\.configure_asm\([^)]+\))", readme)
    assert m is not None, "Could not locate ZipSRMuon snippet in README.md"
    ctor_expr, asm_expr = m.group(1), m.group(2)
    assert "muon_lr=0.02" in ctor_expr

    torch.manual_seed(4201)
    model = nn.Sequential(nn.Linear(16, 16))
    ns: dict[str, object] = {"ZipSRMuon": ZipSRMuon, "model": model}
    exec(f"opt = {ctor_expr}\n{asm_expr}", {}, ns)
    assert isinstance(ns["opt"], MuonWithZipSRAux)

    with pytest.raises(TypeError):
        ZipSRMuon(model, lr=0.02)  # type: ignore[call-arg]


def test_release_workflow_ref_binding_and_tag_commit_guard() -> None:
    """`INFRA-05` + `GUARD-W1B-FIX-04`: positive pass and negative mutations fail loudly."""
    rel_text = (_WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    assert _validate_release_workflow(rel_text) == []

    # Negative 1: dropping `ref:` binding must fail.
    mut_no_ref = rel_text.replace("          ref: ${{ inputs.tag_name || github.ref }}\n", "")
    assert any("missing ref binding" in e for e in _validate_release_workflow(mut_no_ref))

    # Negative 2: restricting version check back to `push` only must fail.
    mut_push_only = rel_text.replace(
        "if: (github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')) || (github.event_name == 'workflow_dispatch' && inputs.tag_name != '')",
        "if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')",
    )
    assert any("workflow_dispatch" in e for e in _validate_release_workflow(mut_push_only))

    # Negative 3: removing GUARD-W1B-FIX-04 tag commit hash check must fail.
    mut_no_commit = rel_text.replace('git rev-parse --verify "refs/tags/${TAG_NAME}^{commit}"', "git rev-parse HEAD")
    assert any("GUARD-W1B-FIX-04" in e for e in _validate_release_workflow(mut_no_commit))


def test_ci_workflows_include_zero_numpy_gates() -> None:
    """`INFRA-08`: CI workflows explicitly run zero-numpy smoke verification."""
    for wf_name in ("ci-cpu.yml", "ci-pytorch-matrix.yml", "ci-package-and-triton.yml"):
        txt = (_WORKFLOWS / wf_name).read_text(encoding="utf-8")
        assert 'find_spec("numpy") is None' in txt, f"{wf_name} missing zero-numpy assertion"
