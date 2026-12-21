# Microstructure Alpha Lab

Use `src/lob_forge/` for the Python toolkit and `cpp/l2_replay.cpp` for C++17 replay.

Use only observations before the decision time. Reserve the terminal holdout before model selection and use purged walk-forward validation. Account for spread, fees, latency, available liquidity, inventory and adverse selection. Bind inputs, configuration, checkpoints and outputs to hashes.

Run `make check` from the repository root before opening a pull request. It builds the C++17 replay engine and checks repository hygiene, Ruff, strict mypy and the full offline test suite. Investigate every skip.

Keep raw and processed market data, compiled libraries and generated artifacts out of Git.
