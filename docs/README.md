# Documentation Index

This directory contains the research documentation and generated empirical summaries for **Microstructure Alpha Lab**.

## Core Guides

- [Project Overview & Quickstart](../README.md): research thesis, key empirical findings, architecture, and CLI commands.
- [Market Data Guide](../data/README.md): Binance Vision archive schemas, SHA-256 checksum verification, and local cache layout (`data/` is gitignored).
- [Contributing & Verification Guide](../CONTRIBUTING.md): local environment setup, C++17 build, static analysis, and repository hygiene checks.

## Research Artifacts

The reproducible study runner (`scripts/run_market_study.py`, configured by `configs/study.yaml`) writes verified empirical outputs to this directory:

- [Empirical Research Report](research_report.md): 10-day real-market Binance Vision study covering signal horizon and latency decay, taker execution economics, FIFO passive market-making adverse selection, cross-asset lead-lag attribution, and C++17 L2 replay benchmarks.
- [Study Summary JSON](study_summary.json): compact machine-readable summary of verified study metrics and 90 SHA-256 input archive checksums.
- Publication figures: [Horizon & Latency Decay](figures/horizon_latency_decay.png), [Passive Market-Making & Adverse Selection](figures/maker_adverse_selection.png), [Cross-Asset & Regime Attribution](figures/cross_asset_regime_attribution.png), and [C++17 L2 Replay Benchmark](figures/cpp_replay_benchmark.png).

## Archived Exploratory History

Earlier exploratory boundary experiments are preserved locally under git tag `archive/exploratory-boundary-2026` rather than carried in the active working tree.
