"""Contract tests for repository hygiene, packaging, and CLI ergonomics."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import check_repository
import pytest

import lob_forge
from lob_forge.cli import build_parser

REPO_ROOT = Path(__file__).resolve().parents[1]


def _populate_minimal_clean_repo(root: Path, required: tuple[str, ...]) -> None:
    for rel in required:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# Clean placeholder\n", encoding="utf-8")


def test_check_repository_passes_clean_and_rejects_violations(tmp_path: Path) -> None:
    _populate_minimal_clean_repo(tmp_path, check_repository.REQUIRED)
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text("# Project instructions\n", encoding="utf-8")

    assert check_repository.inspect_repository(tmp_path) == []

    # Inject every prohibited hygiene category.
    (tmp_path / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "raw" / "btc.zip").write_bytes(b"PK\x03\x04")
    (tmp_path / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "processed" / "features.parquet").write_bytes(b"PAR1")
    (tmp_path / "cpp" / "libl2_replay.so").write_bytes(b"\x7fELF")
    (tmp_path / "src" / "lob_forge").mkdir(parents=True, exist_ok=True)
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

    reasons_by_path: dict[str, set[str]] = {}
    for entry in check_repository.inspect_repository(tmp_path):
        reasons_by_path.setdefault(entry["path"], set()).add(entry["reason"])

    assert "local/generated/private/legacy file in public inventory" in reasons_by_path["data/raw/btc.zip"]
    assert "local/generated/private/legacy file in public inventory" in reasons_by_path["data/processed/features.parquet"]
    assert "local/generated/private/legacy file in public inventory" in reasons_by_path["cpp/libl2_replay.so"]
    assert "local/generated/private/legacy file in public inventory" in reasons_by_path["tests/test_backup 2.py"]
    assert "workstation path in tracked file" in reasons_by_path["docs/workstation.md"]
    assert "workstation path in tracked file" in reasons_by_path["src/lob_forge/leak_path.py"]
    assert "invalid relative documentation target" in reasons_by_path["docs/broken.md"]
    assert "third-person agent prose in documentation" in reasons_by_path["docs/agent_prose.md"]
    assert "credential pattern (value withheld)" in reasons_by_path["src/lob_forge/secret_sample.py"]
    assert "credential pattern (value withheld)" in reasons_by_path["AGENTS.md"]
    assert "local/generated/private/legacy file in public inventory" in reasons_by_path["docs/AGENTS.md"]


def test_manifest_and_makefile_contracts() -> None:
    manifest_lines = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    for line in manifest_lines:
        stripped = line.strip()
        if not stripped.startswith("include "):
            continue
        for token in stripped.split()[1:]:
            assert (REPO_ROOT / token).exists(), f"MANIFEST.in references missing file: {token}"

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


PARSER = build_parser()
SUBCOMMANDS = next(action.choices for action in PARSER._actions if isinstance(action, argparse._SubParsersAction))
NEED_ARGUMENTS = [name for name, sub in SUBCOMMANDS.items() if any(action.required for action in sub._actions)]


@pytest.mark.parametrize("args", [[], *([name] for name in SUBCOMMANDS)])
def test_cli_help(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="^0$"):
        PARSER.parse_args([*args, "--help"])
    out, err = capsys.readouterr()
    assert "usage:" in out.lower() and all(name in out for name in args)
    assert err == ""


@pytest.mark.parametrize(
    ("args", "message"),
    [([], "required"), (["nonexistent-subcommand"], "invalid choice"), *(([name], "required") for name in NEED_ARGUMENTS)],
)
def test_cli_rejects_bad_arguments(args: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="^2$"):
        PARSER.parse_args(args)
    assert message in capsys.readouterr().err.lower()


def test_exported_names_exist() -> None:
    assert [name for name in lob_forge.__all__ if not hasattr(lob_forge, name)] == []
