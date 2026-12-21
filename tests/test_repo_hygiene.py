"""Contract tests for repository hygiene, packaging, CI configuration, and CLI ergonomics."""

from __future__ import annotations

import argparse
import importlib.util
import io
import re
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_check_repository_module() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "check_repository.py"
    spec = importlib.util.spec_from_file_location("_check_repository_contract", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _populate_minimal_clean_repo(root: Path, required: tuple[str, ...]) -> None:
    for rel in required:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# Clean placeholder\n", encoding="utf-8")


def test_check_repository_passes_clean_and_rejects_violations(tmp_path: Path) -> None:
    module = _load_check_repository_module()
    _populate_minimal_clean_repo(tmp_path, module.REQUIRED)
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text("# Project instructions\n", encoding="utf-8")

    clean = module.inspect_repository(tmp_path)
    assert clean["status"] == "passed", clean["errors"]
    assert clean["errors"] == []

    # Inject every prohibited hygiene category.
    (tmp_path / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "raw" / "btc.zip").write_bytes(b"PK\x03\x04")
    (tmp_path / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "processed" / "features.parquet").write_bytes(b"PAR1")
    (tmp_path / "cpp" / "libl2_replay.so").write_bytes(b"\x7fELF")
    (tmp_path / "src" / "lob_forge").mkdir(parents=True, exist_ok=True)
    (tmp_path / "src" / "lob_forge" / "boundary_legacy.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_backup 2.py").write_text("x = 1\n", encoding="utf-8")

    # Workstation paths in both docs and code (constructed dynamically so this test stays clean).
    fake_mac_path = "/" + "Users" + "/alice/private/run.log"
    fake_linux_path = "/" + "home" + "/bob/workspace/file.py"
    (tmp_path / "docs" / "workstation.md").write_text(f"Log at {fake_mac_path}\n", encoding="utf-8")
    (tmp_path / "src" / "lob_forge" / "leak_path.py").write_text(f'PATH = "{fake_linux_path}"\n', encoding="utf-8")

    # Broken relative Markdown link and third-person agent prose.
    (tmp_path / "docs" / "broken.md").write_text("[missing](does_not_exist.md)\n", encoding="utf-8")
    agent_phrase = "As " + "the user" + " requested, we ran the study.\n"
    (tmp_path / "docs" / "agent_prose.md").write_text(agent_phrase, encoding="utf-8")

    # Secret token pattern (constructed dynamically).
    fake_secret = "AKIA" + "1234567890ABCDEF"
    instructions.write_text(f"Key {fake_secret}\n", encoding="utf-8")
    (tmp_path / "docs" / "AGENTS.md").write_text("# Local instructions\n", encoding="utf-8")
    (tmp_path / "src" / "lob_forge" / "secret_sample.py").write_text(f'KEY = "{fake_secret}"\n', encoding="utf-8")

    bad = module.inspect_repository(tmp_path)
    assert bad["status"] == "failed"
    reasons_by_path: dict[str, set[str]] = {}
    for entry in bad["errors"]:
        reasons_by_path.setdefault(entry["path"], set()).add(entry["reason"])

    assert "local/generated/private/legacy file in public inventory" in reasons_by_path["data/raw/btc.zip"]
    assert "local/generated/private/legacy file in public inventory" in reasons_by_path["data/processed/features.parquet"]
    assert "local/generated/private/legacy file in public inventory" in reasons_by_path["cpp/libl2_replay.so"]
    assert (
        "local/generated/private/legacy file in public inventory"
        in reasons_by_path["src/lob_forge/boundary_legacy.py"]
    )
    assert "local/generated/private/legacy file in public inventory" in reasons_by_path["tests/test_backup 2.py"]
    assert "workstation path in tracked file" in reasons_by_path["docs/workstation.md"]
    assert "workstation path in tracked file" in reasons_by_path["src/lob_forge/leak_path.py"]
    assert "invalid relative documentation target" in reasons_by_path["docs/broken.md"]
    assert "third-person agent prose in documentation" in reasons_by_path["docs/agent_prose.md"]
    assert "credential pattern (value withheld)" in reasons_by_path["src/lob_forge/secret_sample.py"]
    assert "credential pattern (value withheld)" in reasons_by_path["AGENTS.md"]
    assert "local/generated/private/legacy file in public inventory" in reasons_by_path["docs/AGENTS.md"]


def _toml_section(text: str, header: str) -> str:
    marker = f"[{header}]"
    assert marker in text, f"Missing TOML section {marker}"
    after = text.split(marker, maxsplit=1)[1]
    return after.split("\n[", maxsplit=1)[0]


def test_pyproject_packaging_and_strict_static_analysis_contracts() -> None:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    project = _toml_section(text, "project")
    assert 'name = "microstructure-alpha-lab"' in project
    assert 'requires-python = ">=3.10"' in project
    assert 'license = "MIT"' in project
    for dep in ("numpy", "polars", "pyarrow", "scikit-learn", "scipy", "matplotlib", "pyyaml"):
        assert f'"{dep}>=' in project, f"Missing core dependency: {dep}"

    opt_deps = _toml_section(text, "project.optional-dependencies")
    for dep in ("pytest", "ruff", "mypy", "build"):
        assert f'"{dep}>=' in opt_deps, f"Missing dev dependency: {dep}"

    scripts = _toml_section(text, "project.scripts")
    assert 'lob-forge = "lob_forge.cli:main"' in scripts
    assert 'microstructure-alpha-lab = "lob_forge.cli:main"' in scripts

    mypy_cfg = _toml_section(text, "tool.mypy")
    assert 'python_version = "3.11"' in mypy_cfg
    assert 'follow_imports = "normal"' in mypy_cfg
    assert "check_untyped_defs = true" in mypy_cfg
    assert "ignore_missing_imports = true" in mypy_cfg
    assert "warn_unused_ignores = true" in mypy_cfg

    ruff_lint = _toml_section(text, "tool.ruff.lint")
    for code in ("E", "F", "B", "I", "UP", "SIM"):
        assert f'"{code}"' in ruff_lint, f"Missing ruff lint rule set: {code}"
    assert '"E501"' in ruff_lint


def test_manifest_makefile_and_ci_contracts() -> None:
    manifest_lines = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    for line in manifest_lines:
        stripped = line.strip()
        if not stripped.startswith("include "):
            continue
        for token in stripped.split()[1:]:
            assert (REPO_ROOT / token).exists(), f"MANIFEST.in references missing file: {token}"
    manifest_text = "\n".join(manifest_lines)
    assert "IMPLEMENTATION_TRACEABILITY.md" not in manifest_text
    assert ".source-git-commit" not in manifest_text

    makefile_text = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    defined_targets = set(re.findall(r"^([a-zA-Z0-9_-]+):", makefile_text, flags=re.MULTILINE))
    expected_targets = {
        "install",
        "build-cpp",
        "test",
        "lint",
        "check",
        "reproduce-fast",
        "reproduce",
        "benchmark-cpp",
    }
    assert expected_targets <= defined_targets

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for token in (
        "ubuntu-latest",
        "macos-latest",
        "scripts/build_cpp_l2_replay.sh",
        "scripts/check_repository.py",
        "ruff check src tests scripts",
        "mypy src/lob_forge",
        "skipped == 0",
    ):
        assert token in ci_text, f"CI workflow missing required gate: {token}"


def test_cli_help_and_fail_closed_behavior() -> None:
    from lob_forge.cli import build_parser

    parser = build_parser()
    subparsers_action = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    subparsers = dict(subparsers_action.choices)
    assert len(subparsers) > 0

    out_buf, err_buf = io.StringIO(), io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        try:
            parser.parse_args(["--help"])
        except SystemExit as exc:
            assert exc.code == 0
        else:
            raise AssertionError("top-level --help did not exit")
    assert "usage:" in out_buf.getvalue().lower()
    assert err_buf.getvalue() == ""

    bare_err = io.StringIO()
    with redirect_stderr(bare_err):
        try:
            parser.parse_args([])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("CLI without subcommand did not fail closed")
    assert "required" in bare_err.getvalue().lower()

    unknown_err = io.StringIO()
    with redirect_stderr(unknown_err):
        try:
            parser.parse_args(["nonexistent-subcommand"])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("CLI with unknown subcommand did not fail closed")

    for name, subparser in sorted(subparsers.items()):
        sub_out, sub_err = io.StringIO(), io.StringIO()
        with redirect_stdout(sub_out), redirect_stderr(sub_err):
            try:
                parser.parse_args([name, "--help"])
            except SystemExit as exc:
                assert exc.code == 0, f"{name} --help failed with {exc.code}"
            else:
                raise AssertionError(f"{name} --help did not exit")
        assert name in sub_out.getvalue()
        assert sub_err.getvalue() == ""

        required_positionals = [
            action
            for action in subparser._actions
            if not action.option_strings and action.nargs not in ("?", "*", argparse.REMAINDER)
        ]
        required_options = [action for action in subparser._actions if action.option_strings and action.required]
        if required_positionals or required_options:
            req_err = io.StringIO()
            with redirect_stderr(req_err):
                try:
                    parser.parse_args([name])
                except SystemExit as exc:
                    assert exc.code == 2, f"{name} missing required args exited with {exc.code}"
                else:
                    raise AssertionError(f"{name} missing required args did not fail closed")
            assert "required" in req_err.getvalue().lower()


def test_redundant_statistics_module_removed_and_autocorrelation_in_econometrics() -> None:
    from lob_forge import autocorrelation as top_autocorr
    from lob_forge.econometrics import autocorrelation as econ_autocorr

    assert not (REPO_ROOT / "src" / "lob_forge" / "statistics.py").exists()
    assert not (REPO_ROOT / "tests" / "test_statistics.py").exists()
    assert top_autocorr is econ_autocorr
    assert econ_autocorr([1.0, 2.0, 3.0, 4.0]) > 0.0

