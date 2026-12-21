# Microstructure Alpha Lab

`src/lob_forge/` contains the Python toolkit, `cpp/l2_replay.cpp` the C++17 replay engine and `scripts/run_market_study.py` the study runner.

- Use observations strictly before decision time. Select on purged walk-forward development folds. Freeze choices before the terminal holdout. Keep each held-out date out of every other regime and keep fast runs within full development dates.
- Preserve the assumptions for spread, fees, latency, available depth, queue priority, inventory and adverse selection. Check Python and C++ replay parity when changing book mechanics.
- Run `make check` before a pull request. It builds the engine and runs the repository checks, Ruff, strict mypy and offline tests. Investigate every skip. The synthetic end-to-end study uses local fixtures.
- `make reproduce-fast` uses market archives and writes to `artifacts/fast/`. Reserve `make reproduce` for intentional full runs. It updates `docs/study_summary.json` and `docs/figures/`. Keep configuration and input hashes with the evidence. Exclude market data, build products and scratch outputs from Git.
