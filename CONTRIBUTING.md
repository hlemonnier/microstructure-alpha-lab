# Contributing

See [README.md](README.md) for setup. Run local checks before committing:

```bash
.venv/bin/python scripts/check_repository.py
.venv/bin/python -m ruff check src tests scripts
.venv/bin/python -m mypy src/lob_forge
.venv/bin/python -m pytest -q
```
