# Documentation Index

This directory contains the empirical research report, machine-readable study summaries, and publication figures for **Microstructure Alpha Lab**.

## Core Guides

- [Project Overview & Quickstart](../README.md): research thesis, Mermaid system architecture, headline empirical results, and 11-subcommand `lob-forge` CLI.
- [Market Data Guide](../data/README.md): Binance Vision L1 and Bybit/Tardis L2 archive schemas, SHA-256 verification, and local cache layout (`data/` is gitignored).
- [Contributing & Verification Guide](../CONTRIBUTING.md): local environment setup, C++17 build, static analysis, and repository hygiene checks.

## Research Artifacts

The reproducible study runner (`scripts/run_market_study.py`, configured by `configs/study.yaml`) writes verified empirical outputs to this directory:

- [Empirical Research Report](research_report.md): 20-day multi-regime Binance Vision study (`2024-03-21..30` volatile + `2023-08-03..12` calm) + real 500-level Bybit L2 C++17 study covering signal decay, delayed-release Online RLS vs Batch Ridge, FIFO passive MM & queue-preserving/rebate frontiers, cross-asset lead-lag, synchronized multi-asset beta-neutral portfolio MM, two-horizon dislocation alpha with its failed replication on 292 unused days, the SOL crash rebound and its cause, and C++17 replay benchmarks.
- [Study Summary JSON](study_summary.json): compact machine-readable summary of verified Phase-2 metrics and `180` Binance Vision + `4` Bybit L2 SHA-256 archive checksums.
- [Study F Replication JSON](study_f_replication.json): the 16 fee and mode cells on every archived day the study never used, with daily PnL.
- [Study G JSON](rebound_study.json): the SOL crash rebound of `scripts/run_rebound_study.py`, with the trigger grid, every test trade and the same rule on 12 other coins.
- [Study H JSON](rebound_mechanism.json): why sharp moves come back, from `scripts/run_rebound_mechanism.py`, with every sample, the forced-selling tests, both frozen rules and the fading test.
- Publication figures (`300 DPI`):
  - [Horizon & Latency Decay](figures/horizon_latency_decay.png)
  - [Multi-Regime Robustness & Causal Online RLS](figures/multi_regime_rls.png)
  - [Passive FIFO Market-Making & Adverse Selection](figures/maker_adverse_selection.png)
  - [Event-Driven Alpha, Queue Hysteresis & MM Pareto Frontier](figures/mm_latency_pareto.png)
  - [Cross-Asset Lead-Lag & Regime Attribution](figures/cross_asset_regime_attribution.png)
  - [Real 500-Level Exchange L2 Multi-Level OFI Study (C++17)](figures/real_l2_multilevel_ofi.png)
  - [Multi-Asset Beta-Neutral Portfolio MM & BTC Hedging](figures/portfolio_mm_hedging.png)
  - [Two-Horizon Dislocation Alpha, Hybrid FIFO Unwind & MM Queue Boundary](figures/dislocation_alpha_hybrid.png)
  - [Study F Replication on Unused Days](figures/study_f_replication.png)
  - [Study G: Buying Sharp SOL Falls](figures/rebound_study.png)
  - [Study H: Why Sharp Falls Come Back](figures/rebound_mechanism.png)
  - [C++17 Integer-Tick Atomic L2 Engine Benchmark](figures/cpp_replay_benchmark.png)

## Archived Exploratory History

Earlier exploratory boundary experiments are preserved locally under git tag `archive/exploratory-boundary-2026` rather than carried in the active working tree.
