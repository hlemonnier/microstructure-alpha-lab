# Contributing

## Local Setup

Python 3.10+ is required (Python 3.11 or 3.12 recommended) along with a C++17 compiler (`clang++` or `g++`).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make install
make build-cpp
```

See [README.md](README.md) for project architecture and [data/README.md](data/README.md) for market data acquisition details.

## Verification Gates

Run the complete local verification suite before opening a pull request:

```bash
make check
```

`make check` compiles the C++17 L2 order-book shared library and runs all quality gates:

1. **Repository hygiene**: `.venv/bin/python scripts/check_repository.py`
2. **Linting (`ruff` with `E, F, B, I, UP, SIM`)**: `.venv/bin/python -m ruff check src tests scripts`
3. **Strict type checking (`mypy` with `follow_imports=normal`, `check_untyped_defs=true`)**: `.venv/bin/python -m mypy src/lob_forge`
4. **Full test suite (zero skipped tests)**: `.venv/bin/python -m pytest -q`

CI runs these gates on Linux. macOS is covered by running `make check` on a Mac. If you have none, run it on GitHub with `gh workflow run ci.yml --ref BRANCH`.

## Hygiene & Research Discipline

- **No tracked data or binaries**: never commit files under `data/raw/`, `data/processed/`, compiled `.so`/`.dylib`/`.dll` libraries, or generated `artifacts/`.
- **No workstation paths or secrets**: tracked source, configs, and Markdown files must not contain local home paths or credentials.
- **Causal & holdout integrity**: all features must be strictly causal (`t < decision_time`), model selection must use purged walk-forward validation splits, and terminal holdout dates must remain strictly untouched during development.
- **Zero silent test skips**: all unit and integration tests must run deterministically offline without optional-dependency skip shims.
