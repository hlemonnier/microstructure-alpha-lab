# Microstructure Alpha Lab

Crypto microstructure Python/C++ toolkit (`src/lob_forge/`, `cpp/l2_replay.cpp`).

## Commands
- Check repo: `.venv/bin/python scripts/check_repository.py`
- Lint & typecheck: `.venv/bin/python -m ruff check src tests scripts && .venv/bin/python -m mypy src/lob_forge`
- Test: `.venv/bin/python -m pytest -q`
- E2E: `make e2e PYTHON=.venv/bin/python`
