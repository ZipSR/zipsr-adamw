# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_agent_skill_and_packaging, test_skill_cli_and_sm75_hints)."""
from __future__ import annotations

# --- consolidated from test_agent_skill_and_packaging.py ---
import ast
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

from tests.conftest import REPO_ROOT, SRC_ROOT
from zipsr_adamw import __version__

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

_ALLOWED_FRONTMATTER_KEYS = frozenset(
    {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
)


def _parse_simple_frontmatter(text: str) -> dict[str, object]:
    lines = text.splitlines()
    assert lines and lines[0].strip() == "---", "SKILL.md must begin with YAML frontmatter '---'."
    end_idx = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), -1)
    assert end_idx > 1, "SKILL.md frontmatter closing '---' missing."
    out: dict[str, object] = {}
    cur_map: dict[str, str] | None = None
    for line in lines[1:end_idx]:
        if not line.strip():
            continue
        if line.startswith((" ", "\t")):
            assert cur_map is not None, f"Unexpected indented YAML line: {line!r}"
            k, v = line.strip().split(":", 1)
            cur_map[k.strip()] = v.strip().strip('"').strip("'")
            continue
        k, v = line.split(":", 1)
        key = k.strip()
        val = v.strip()
        if not val:
            cur_map = {}
            out[key] = cur_map
        else:
            cur_map = None
            out[key] = val.strip('"').strip("'")
    return out


def test_skill_frontmatter_references_and_copy_guard() -> None:
    skill_dir = REPO_ROOT / "skills" / "zipsr-adamw"
    skill_md = skill_dir / "SKILL.md"
    raw = skill_md.read_text(encoding="utf-8")
    assert len(raw.splitlines()) < 500
    fm = _parse_simple_frontmatter(raw)
    assert set(fm.keys()) <= _ALLOWED_FRONTMATTER_KEYS
    assert fm["name"] == "zipsr-adamw"
    assert fm["license"] == "Apache-2.0"
    assert len(str(fm["description"])) <= 1024
    assert len(str(fm["compatibility"])) <= 500
    meta = fm["metadata"]
    assert isinstance(meta, dict)
    assert meta["version"] == __version__

    # Referenced markdown files must exist and sit strictly one level under references/.
    ref_paths = re.findall(r"references/[A-Za-z0-9_.-]+\.md", raw)
    assert len(ref_paths) >= 3
    for rel in set(ref_paths):
        p = skill_dir / rel
        assert p.is_file(), f"Missing reference file: {rel}"
        assert len(Path(rel).parts) == 2

    # Enforce search F4 copy boundary across SKILL.md and llms.txt.
    llms_txt = (REPO_ROOT / "llms.txt").read_text(encoding="utf-8")
    for label, body in (("SKILL.md", raw), ("llms.txt", llms_txt)):
        assert "first sparse bf16 rl sync" not in body.lower(), label
        assert "2602.03839" in body, label
        assert "vime" in body.lower(), label


def test_pyproject_pep639_dependencies_and_sdist_only_skill(tmp_path: Path) -> None:
    cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    reqs = list(cfg["build-system"]["requires"])
    assert any(r.startswith("setuptools>=77") for r in reqs), reqs
    assert cfg["project"]["dependencies"] == ["torch>=2.4"]
    scripts = cfg["project"]["scripts"]
    for name in ("zipsr", "zipsr-doctor", "zipsr-bench", "zipsr-convert", "zipsr-export-delta", "zipsr-plan-memory"):
        assert name in scripts

    uv_bin = shutil.which("uv")
    if uv_bin is not None:
        out_dir = tmp_path / "dist"
        out_dir.mkdir()
        proc = subprocess.run(
            [uv_bin, "build", "--offline", "--wheel", "--sdist", "--out-dir", str(out_dir)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"uv build failed:\n{proc.stdout}\n{proc.stderr}"
        sdists = list(out_dir.glob("*.tar.gz"))
        wheels = list(out_dir.glob("*.whl"))
        assert len(sdists) == 1 and len(wheels) == 1
        with tarfile.open(sdists[0], "r:gz") as tf:
            names = tf.getnames()
            assert any(n.endswith("/skills/zipsr-adamw/SKILL.md") for n in names)
            assert any(n.endswith("/llms.txt") for n in names)
            assert not any("/tests/" in n for n in names)
            assert not any("/assets/" in n for n in names)
        with zipfile.ZipFile(wheels[0]) as zf:
            wnames = zf.namelist()
            assert not any("skills/" in n for n in wnames)
            assert "zipsr_adamw/data/skill/SKILL.md" in wnames
            assert "zipsr_adamw/data/skill/references/cli_json_schema.md" in wnames


def _is_unsafe_torch_load(node: ast.Call) -> bool:
    fn = node.func
    if not (isinstance(fn, ast.Attribute) and fn.attr == "load"):
        return False
    if not (isinstance(fn.value, ast.Name) and fn.value.id == "torch"):
        return False
    for kw in node.keywords:
        if kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
            return False
    return True


def _check_ast_security(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    findings: list[str] = []
    safe_opt_in_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "allow_unsafe_pickle":
            for child in ast.walk(node):
                if isinstance(child, ast.Call):
                    safe_opt_in_lines.add(getattr(child, "lineno", -1))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        lineno = getattr(node, "lineno", 0)
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in {"eval", "exec"}:
            findings.append(f"{path.name}:{lineno}: forbidden builtin {fn.id}()")
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            if fn.value.id == "pickle" and fn.attr in {"load", "loads"}:
                findings.append(f"{path.name}:{lineno}: forbidden pickle.{fn.attr}()")
            if fn.value.id == "os" and fn.attr == "system":
                findings.append(f"{path.name}:{lineno}: forbidden os.system()")
            if fn.value.id == "yaml" and fn.attr == "load":
                findings.append(f"{path.name}:{lineno}: forbidden yaml.load()")
        for kw in node.keywords:
            if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                findings.append(f"{path.name}:{lineno}: forbidden shell=True")
        if _is_unsafe_torch_load(node) and lineno not in safe_opt_in_lines:
            findings.append(f"{path.name}:{lineno}: torch.load missing weights_only=True")
    return findings


def test_stdlib_ast_security_gate_on_cli_integrations_and_checkpoint_io() -> None:
    targets = [
        *sorted((SRC_ROOT / "cli").glob("*.py")),
        *sorted(p for p in (SRC_ROOT / "integrations").rglob("*.py") if "__pycache__" not in p.parts),
        SRC_ROOT / "sync" / "checkpoint_io.py",
    ]
    violations: list[str] = []
    for path in targets:
        violations.extend(_check_ast_security(path))
    assert not violations, "Security AST violations:\n" + "\n".join(violations)

    # plan_memory CLI must route config path through _validate_safe_path.
    plan_txt = (SRC_ROOT / "cli" / "plan_memory.py").read_text(encoding="utf-8")
    assert "_validate_safe_path" in plan_txt

    # Verify external tools note cleanly without failing when absent.
    assert shutil.which("python3") is not None

# --- consolidated from test_skill_cli_and_sm75_hints.py ---
import importlib.util
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT
from zipsr_adamw import __version__
from zipsr_adamw.cli.doctor import _build_sm75_finding
from zipsr_adamw.cli.main import main as cli_main
from zipsr_adamw.cli.skill import export_skill_bundle, print_skill_markdown
from zipsr_adamw.integrations.auto_config import _sm75_throughput_notice


def test_zipsr_skill_print_and_export_safe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["skill", "--print"])
    assert rc == 0
    out = capsys.readouterr().out
    assert out == print_skill_markdown()
    assert "name: zipsr-adamw" in out
    assert f'version: "{__version__}"' in out

    dest = tmp_path / "exported_skill"
    written = export_skill_bundle(dest)
    assert len(written) >= 4
    assert (dest / "SKILL.md").read_bytes() == (REPO_ROOT / "skills" / "zipsr-adamw" / "SKILL.md").read_bytes()
    assert (dest / "references" / "cli_json_schema.md").is_file()

    rc_exp = cli_main(["skill", "--export", str(tmp_path / "exported_cli")])
    assert rc_exp == 0
    assert (tmp_path / "exported_cli" / "SKILL.md").is_file()


def test_zipsr_skill_export_rejects_traversal_nul_and_symlink(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty or whitespace"):
        export_skill_bundle("")
    with pytest.raises(ValueError, match="empty or whitespace"):
        export_skill_bundle("   \t ")
    with pytest.raises(ValueError, match="parent traversal"):
        export_skill_bundle(tmp_path / ".." / "escape")
    with pytest.raises(ValueError, match="NUL byte"):
        export_skill_bundle(str(tmp_path / "ok") + "\x00bad")

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "sym_link"
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        export_skill_bundle(link_dir)

    pre = tmp_path / "prefilled"
    pre.mkdir()
    target_file = tmp_path / "outside.md"
    target_file.write_text("do-not-overwrite", encoding="utf-8")
    (pre / "SKILL.md").symlink_to(target_file)
    with pytest.raises(ValueError, match="symlink"):
        export_skill_bundle(pre)
    assert target_file.read_text(encoding="utf-8") == "do-not-overwrite"


def test_sm75_throughput_hints_doctor_and_auto_config() -> None:
    assert _build_sm75_finding((8, 0)) == []
    findings = _build_sm75_finding((7, 5))
    assert len(findings) == 1
    assert findings[0]["code"] == "SM75_THROUGHPUT_NOTE"
    assert "2.3x-4.8x" in findings[0]["detail"]
    assert "2x decode" in findings[0]["detail"]

    assert _sm75_throughput_notice("cpu", capability=(7, 5)) == ""
    assert _sm75_throughput_notice("cuda", capability=(8, 9)) == ""
    with pytest.warns(UserWarning, match=r"2\.3x-4\.8x"):
        note = _sm75_throughput_notice("cuda", capability=(7, 5))
    assert "sm_75" in note
    assert "2x decode" in note


def test_summarize_pytest_skips_categories() -> None:
    spec = importlib.util.spec_from_file_location("summarize_pytest_skips", REPO_ROOT / "scripts" / "summarize_pytest_skips.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sample = "\n".join(
        [
            "SKIPPED [1] tests/gpu/a.py:10: CUDA device not available",
            "SKIPPED [2] tests/cpu/b.py:20: triton not installed",
            "SKIPPED [1] tests/cpu/c.py:30: unsupported platform darwin",
            "SKIPPED [1] tests/cpu/d.py:40: manual opt-in disabled",
        ]
    )
    summary = mod.summarize_skip_text(sample)
    assert summary["total_skipped"] == 5
    assert summary["categories"] == {"no_gpu": 1, "optional_dep": 2, "other": 1, "platform": 1}
