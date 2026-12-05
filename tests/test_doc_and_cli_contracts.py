"""Mechanical contract tests enforcing CLI, documentation, and hygiene invariants."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import re
from pathlib import Path
from types import ModuleType
from urllib.parse import unquote

from lob_forge.cli import build_parser
from lob_forge.experiments import FEATURE_SEMANTICS_VERSION as EXPERIMENTS_FEATURE_SEMANTICS_VERSION
from lob_forge.features import FEATURE_COLUMNS, FEATURE_SEMANTICS_VERSION
from lob_forge.protocol import VALID_SELECTION_METRICS, assert_valid_selection_metric


REPO_ROOT = Path(__file__).resolve().parents[1]

# Development/evaluation CLI commands that must require --holdout-manifest.
GATED_DEVELOPMENT_COMMANDS = {
    "baseline",
    "calendar-walk-forward",
    "conditional-walk-forward",
    "edge-shadow-decisions",
    "edge-walk-forward",
    "eval-rule",
    "fee-sweep",
    "logistic-walk-forward",
    "regime",
    "walk-forward",
}

# Post-development artifact freeze helpers aggregate fold rows from a walk-forward
# CSV (which already excludes the final holdout); all other --sort-by commands must
# strictly restrict choices to VALID_SELECTION_METRICS (no test_* options).
CANDIDATE_FREEZE_COMMANDS = {
    "freeze-threshold-candidate",
    "freeze-edge-candidate",
}

PRESERVED_PRE_REMEDIATION_EMPIRICAL_DOCS = (
    "docs/conditional_execution.md",
    "docs/cross_asset_validation.md",
    "docs/expected_edge.md",
    "docs/microstructure_case_study.md",
    "docs/multiday_validation.md",
    "docs/passive_fill_diagnostics.md",
    "docs/regime_analysis.md",
)

# Pre-existing legacy backup-file flags documented in the September 7 remediation log.
# Kept as an explicit subset allowlist so any other dead repo path in docs fails immediately,
# while removing those legacy lines during doc cleanup continues to pass.
LEGACY_REMEDIATION_IGNORED_BACKUP_PATHS = {
    ("docs/model_math_remediation.md", "tests/test_experiments 2.py"),
    ("docs/model_math_remediation.md", "tests/test_study_provenance 2.py"),
}

CLI_INVOCATION_RE = re.compile(r"(?:lob_forge\.cli|microstructure-alpha-lab|lob-forge)\s+([a-z][a-z0-9-]+)")
REPO_FILE_PATH_RE = re.compile(
    r"(?:^|[\s`'\"(])((?:src|tests|scripts|examples)/[A-Za-z0-9_./ -]+?\.(?:py|sh|csv|md|json|cpp|txt))(?=$|[\s`'\".,;:)])"
)
SHELL_FENCE_RE = re.compile(r"```(?:bash|sh|shell)\n(.*?)```", flags=re.DOTALL)
MAKE_CMD_RE = re.compile(r"(?:^|[;&|(\s])make\s+([a-z][a-z0-9-]+)")
INLINE_MAKE_RE = re.compile(r"`make\s+([a-z][a-z0-9-]+)(?:\s[^`]*)?`")


def _subparsers_map(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    raise AssertionError("CLI parser is missing subparsers")


def _option_action(parser: argparse.ArgumentParser, flag: str) -> argparse.Action | None:
    for action in parser._actions:
        if flag in action.option_strings:
            return action
    return None


def _non_research_markdown_docs(repo: Path) -> list[Path]:
    candidates = [
        repo / "README.md",
        repo / "CONTRIBUTING.md",
        repo / "IMPLEMENTATION_TRACEABILITY.md",
        repo / "data" / "README.md",
        repo / "examples" / "fixtures" / "README.md",
        *sorted((repo / "docs").glob("*.md")),
    ]
    return [path for path in candidates if path.is_file()]


def test_cli_model_selection_sort_by_forbids_test_metrics() -> None:
    parser = build_parser()
    subparsers = _subparsers_map(parser)
    checked_selection_commands: set[str] = set()

    for name, subparser in sorted(subparsers.items()):
        sort_action = _option_action(subparser, "--sort-by")
        if sort_action is None:
            continue
        default = str(sort_action.default)
        assert default.startswith("validation_"), f"{name}: --sort-by default must be a validation_* metric, got {default!r}"
        assert sort_action.choices is not None, f"{name}: --sort-by must define explicit choices"

        if name in CANDIDATE_FREEZE_COMMANDS:
            continue

        checked_selection_commands.add(name)
        choices = [str(choice) for choice in sort_action.choices]
        forbidden = [choice for choice in choices if choice.startswith("test_")]
        assert forbidden == [], f"{name}: --sort-by must not accept test_* metrics: {forbidden}"
        assert set(choices) <= VALID_SELECTION_METRICS, f"{name}: unexpected --sort-by choices {choices}"
        for choice in choices:
            assert_valid_selection_metric(choice)

    assert checked_selection_commands >= {
        "baseline",
        "fee-sweep",
        "walk-forward",
        "calendar-walk-forward",
        "conditional-walk-forward",
        "logistic-walk-forward",
        "edge-walk-forward",
        "edge-shadow-decisions",
    }

    for name, subparser in sorted(subparsers.items()):
        if not name.startswith("final-holdout-"):
            continue
        assert _option_action(subparser, "--sort-by") is None, f"{name}: final holdout must not expose --sort-by"
        holdout_action = _option_action(subparser, "--holdout-manifest")
        candidate_action = _option_action(subparser, "--candidate-json")
        explicit_action = _option_action(subparser, "--explicit-final-evaluation")
        assert holdout_action is not None and holdout_action.required, f"{name}: requires --holdout-manifest"
        assert candidate_action is not None and candidate_action.required, f"{name}: requires --candidate-json"
        assert explicit_action is not None and explicit_action.default is False, (
            f"{name}: requires opt-in --explicit-final-evaluation flag"
        )


def test_cli_gated_commands_require_holdout_manifest() -> None:
    subparsers = _subparsers_map(build_parser())
    required_holdout_commands = GATED_DEVELOPMENT_COMMANDS | {
        "freeze-edge-candidate",
        "final-holdout-rule",
        "final-holdout-edge",
        "final-holdout-sequence",
    }
    for command in sorted(required_holdout_commands):
        assert command in subparsers, f"expected CLI subcommand missing: {command}"
        action = _option_action(subparsers[command], "--holdout-manifest")
        assert action is not None and action.required, f"{command}: --holdout-manifest must be required"


def test_documented_cli_subcommands_exist_in_parser() -> None:
    subcommands = set(_subparsers_map(build_parser()))
    sources = [*_non_research_markdown_docs(REPO_ROOT), *sorted((REPO_ROOT / "scripts").glob("*.sh"))]
    missing: list[str] = []

    for path in sources:
        rel = path.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for match in CLI_INVOCATION_RE.finditer(line):
                subcmd = match.group(1)
                if subcmd not in subcommands:
                    missing.append(f"{rel}:{lineno}: unknown CLI subcommand {subcmd!r}")

    assert missing == []


def test_documented_make_targets_exist_in_makefile() -> None:
    makefile_text = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    defined_targets = set(re.findall(r"^([a-zA-Z0-9_-]+):", makefile_text, flags=re.MULTILINE))
    missing: list[str] = []

    for path in _non_research_markdown_docs(REPO_ROOT):
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for block in SHELL_FENCE_RE.findall(text):
            for match in MAKE_CMD_RE.finditer(block):
                target = match.group(1)
                if target not in defined_targets:
                    missing.append(f"{rel}: unknown make target {target!r}")
        for match in INLINE_MAKE_RE.finditer(text):
            target = match.group(1)
            if target not in defined_targets:
                missing.append(f"{rel}: unknown inline make target {target!r}")

    assert missing == []


def test_documented_repo_paths_exist_on_disk() -> None:
    missing: list[str] = []

    for path in _non_research_markdown_docs(REPO_ROOT):
        rel_doc = path.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for match in REPO_FILE_PATH_RE.finditer(line):
                cited = match.group(1).strip()
                if any(token in cited for token in ("*", "<", ">", "$", "...", "YOUR")):
                    continue
                if (rel_doc, cited) in LEGACY_REMEDIATION_IGNORED_BACKUP_PATHS:
                    continue
                if not (REPO_ROOT / cited).exists():
                    missing.append(f"{rel_doc}:{lineno}: missing path {cited!r}")

    assert missing == []


def test_preserved_pre_remediation_empirical_docs_have_historical_banner() -> None:
    missing_banners: list[str] = []
    for rel_path in PRESERVED_PRE_REMEDIATION_EMPIRICAL_DOCS:
        doc_path = REPO_ROOT / rel_path
        if not doc_path.is_file():
            continue
        header = "\n".join(doc_path.read_text(encoding="utf-8").splitlines()[:10])
        if "Historical results" not in header or "model_math_remediation.md" not in header:
            missing_banners.append(rel_path)

    assert missing_banners == []


def test_feature_semantics_and_pyproject_contracts() -> None:
    assert FEATURE_SEMANTICS_VERSION == "bucket_close_raw_ofi_exact_labels_v3"
    assert EXPERIMENTS_FEATURE_SEMANTICS_VERSION == FEATURE_SEMANTICS_VERSION
    assert FEATURE_COLUMNS[0] == "feature_semantics_version"

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'microstructure-alpha-lab = "lob_forge.cli:main"' in pyproject
    assert 'lob-forge = "lob_forge.cli:main"' in pyproject

    mypy_section = pyproject.split("[tool.mypy]", maxsplit=1)[1].split("\n[", maxsplit=1)[0]
    version_match = re.search(r'python_version\s*=\s*"(\d+)\.(\d+)"', mypy_section)
    assert version_match is not None, "pyproject.toml [tool.mypy] must specify python_version"
    major, minor = int(version_match.group(1)), int(version_match.group(2))
    assert (major, minor) >= (3, 10), f"[tool.mypy] python_version must be >= 3.10, got {major}.{minor}"


def _load_check_repository_module() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "check_repository.py"
    spec = importlib.util.spec_from_file_location("_check_repository_contract", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _relative_markdown_targets(doc_path: Path, link_re: re.Pattern[str]) -> list[Path]:
    prose = re.sub(r"```.*?```", "", doc_path.read_text(encoding="utf-8"), flags=re.DOTALL)
    targets: list[Path] = []
    for match in link_re.finditer(prose):
        raw_target = unquote(match.group(1).strip("<>").split("#")[0])
        if not raw_target or re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", raw_target):
            continue
        targets.append((doc_path.parent / raw_target).resolve())
    return targets


def test_check_repository_rejects_forbidden_files_and_broken_links(tmp_path: Path) -> None:
    module = _load_check_repository_module()

    for required in module.REQUIRED:
        target = tmp_path / required
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# placeholder\n", encoding="utf-8")

    clean_report = module.inspect_repository(tmp_path)
    assert clean_report["status"] == "passed", clean_report["errors"]

    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / "raw_dump.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "docs" / "broken.md").write_text("[missing](does_not_exist.md)\n", encoding="utf-8")
    (tmp_path / "docs" / "workstation.md").write_text("See /Users/example/private/run.log\n", encoding="utf-8")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_backup 2.py").write_text("x = 1\n", encoding="utf-8")

    bad_report = module.inspect_repository(tmp_path)
    assert bad_report["status"] == "failed"
    reasons = {entry["path"]: entry["reason"] for entry in bad_report["errors"]}
    assert reasons.get("data/raw_dump.csv") == "local/generated/private file in public inventory"
    assert reasons.get("docs/broken.md") == "invalid relative documentation target"
    assert reasons.get("docs/workstation.md") == "workstation path in public documentation"
    assert reasons.get("tests/test_backup 2.py") == "local/generated/private file in public inventory"


def test_repository_check_and_top_level_docs_are_indexed() -> None:
    repo_root = REPO_ROOT.resolve()
    module = _load_check_repository_module()
    report = module.inspect_repository(repo_root)
    assert report["status"] == "passed", report["errors"]
    assert report["errors"] == []
    assert report["relative_links_checked"] > 0

    entry_docs = [repo_root / "README.md", repo_root / "docs" / "README.md"]
    visited: set[Path] = {path.resolve() for path in entry_docs}
    queue: list[Path] = list(entry_docs)
    while queue:
        current = queue.pop(0)
        if current.suffix != ".md" or not current.is_file():
            continue
        for target in _relative_markdown_targets(current, module.LINK):
            if target.is_file() and target.is_relative_to(repo_root) and target not in visited:
                visited.add(target)
                if target.parent in {repo_root, repo_root / "docs"}:
                    queue.append(target)

    unindexed_root = [
        path.name
        for path in sorted(repo_root.glob("*.md"))
        if path.name != "AGENTS.md" and path.resolve() not in visited
    ]
    unindexed_docs = [
        path.relative_to(repo_root).as_posix()
        for path in sorted((repo_root / "docs").glob("*.md"))
        if path.resolve() not in visited
    ]
    assert unindexed_root == [], f"unindexed root markdown docs: {unindexed_root}"
    assert unindexed_docs == [], f"unindexed top-level docs/*.md: {unindexed_docs}"


def test_cli_subcommand_help_and_fail_closed_missing_required_args() -> None:
    parser = build_parser()
    subparsers_action = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    subparsers = dict(subparsers_action.choices)
    assert len(subparsers) > 0

    missing_summary_help = [
        choice_action.dest
        for choice_action in subparsers_action._choices_actions
        if not (choice_action.help and choice_action.help.strip())
    ]
    assert missing_summary_help == [], f"CLI subcommands missing summary help: {missing_summary_help}"

    top_out, top_err = io.StringIO(), io.StringIO()
    with redirect_stdout(top_out), redirect_stderr(top_err):
        try:
            parser.parse_args(["--help"])
        except SystemExit as exc:
            assert exc.code == 0
        else:
            raise AssertionError("top-level --help did not exit")
    assert "usage: lob-forge" in top_out.getvalue()
    assert top_err.getvalue() == ""

    no_cmd_err = io.StringIO()
    with redirect_stderr(no_cmd_err):
        try:
            parser.parse_args([])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("CLI without subcommand did not fail closed")
    assert "required" in no_cmd_err.getvalue().lower()

    checked_required_fail_closed = 0
    for name, subparser in sorted(subparsers.items()):
        help_out, help_err = io.StringIO(), io.StringIO()
        with redirect_stdout(help_out), redirect_stderr(help_err):
            try:
                parser.parse_args([name, "--help"])
            except SystemExit as exc:
                assert exc.code == 0, f"{name} --help exited with {exc.code}"
            else:
                raise AssertionError(f"{name} --help did not exit")
        assert f"usage: lob-forge {name}" in help_out.getvalue()
        assert help_err.getvalue() == ""

        required_positionals = [
            action
            for action in subparser._actions
            if not action.option_strings and action.nargs not in ("?", "*", argparse.REMAINDER)
        ]
        required_options = [action for action in subparser._actions if action.option_strings and action.required]
        if required_positionals or required_options:
            checked_required_fail_closed += 1
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                try:
                    parser.parse_args([name])
                except SystemExit as exc:
                    assert exc.code == 2, f"{name} with missing required args exited with {exc.code}"
                else:
                    raise AssertionError(f"{name} with missing required args did not fail closed")
            assert "required" in err_buf.getvalue().lower(), f"{name}: stderr missing 'required': {err_buf.getvalue()!r}"

        holdout_action = _option_action(subparser, "--holdout-manifest")
        if holdout_action is not None and holdout_action.required and required_positionals:
            err_buf = io.StringIO()
            dummy_positionals = ["dummy.csv"] * len(required_positionals)
            with redirect_stderr(err_buf):
                try:
                    parser.parse_args([name, *dummy_positionals])
                except SystemExit as exc:
                    assert exc.code == 2, f"{name} without --holdout-manifest exited with {exc.code}"
                else:
                    raise AssertionError(f"{name} without --holdout-manifest did not fail closed")
            assert "--holdout-manifest" in err_buf.getvalue(), (
                f"{name}: missing --holdout-manifest not reported in stderr: {err_buf.getvalue()!r}"
            )

    assert checked_required_fail_closed >= 45
