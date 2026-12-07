# Microstructure Alpha Lab

[![CI](https://github.com/hlemonnier/microstructure-alpha-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/hlemonnier/microstructure-alpha-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Empirical crypto market microstructure research platform investigating a concrete quantitative trading question: **why short-horizon order-flow alpha fails as a liquidity-taking strategy, how much value it retains under realistic FIFO passive market-making physics, and where cross-asset lead-lag predictability lives.**

Built on a strictly causal Polars/NumPy feature pipeline, dependence-aware econometric testing (Newey-West HAC, Politis-Romano stationary bootstrap, Deflated Sharpe Ratio, White's Reality Check, Benjamini-Hochberg FDR), a continuous-time FIFO passive market-making simulator, and a **10.28M events/sec C++17 integer-tick atomic L2 order-book engine** (`100.6x` speedup over Python with zero parity drift).

---

## Key Verified Empirical Findings

All numbers below come directly from a pre-specified, SHA-256-verified **10-day real-market Binance Vision study** (`2024-03-21..2024-03-30`: 7 dev days + 3 untouched terminal holdout days; **401.10M raw market events** across `BTCUSDT`, `ETHUSDT`, `SOLUSDT` USD-M Perpetuals & Spot). Full methodology and tables: [docs/research_report.md](docs/research_report.md) | Raw metrics: [docs/study_summary.json](docs/study_summary.json).

| Study | Core Metric (Untouched 3-Day Holdout) | `BTCUSDT` | `ETHUSDT` | `SOLUSDT` | Key Takeaway |
|---|---|---:|---:|---:|---|
| **A. Signal Decay** | 1s OOS $R^2$ / Spearman IC (`L = 25ms`) | +6.33% / 0.423 | +5.65% / 0.371 | +3.59% / 0.266 | Strong sub-second signal; `250ms` latency cuts `100ms` $R^2$ by `77–82%` |
| **A. Vol vs Direction** | `100ms -> 60s` Conditional Direction AUC | 0.963 -> 0.547 | 0.946 -> 0.540 | 0.827 -> 0.508 | Direction reverts to coin-flip by `60s`; Movement AUC stays `0.57–0.70` |
| **A. Taker (`0.0 bps`)** | Ridge / HGB Net PnL (`H = 5s`, `L = 25ms`) | +14.9k / +15.2k bps | +12.9k / +14.0k bps | +13.0k / +14.0k bps | Real frictionless alpha (`HAC t = +26 to +52`, `DSR = 1.000`, `RC p = 0.001`) |
| **A. Taker (`>=0.5 bps`)** | Positive-Fee Survivors (BH-FDR `q = 0.05`) | **0 / 8** | **0 / 8** | **0 / 8** | **0 / 24** positive-fee cells survive; peak markout (`~0.60 bps`) < fee wall |
| **B. Passive FIFO MM** | `alpha_skew_mm` vs `naive_mm` PnL (`25ms`) | **+$38.3k** (`t=+9.7`) | **+$38.3k** (`t=+9.6`) | **+$76.3k** (`t=+17.1`) | Cuts losses `35–46%` (`t=+15.2 to +25.4` over 8 OOS days) & beats `inventory_mm` on all 3 assets |
| **B. Touch Breakeven** | `alpha_skew_mm` Net PnL at `-0.2 bps` Rebate | -0.305 bps | -0.673 bps | -0.653 bps | `12–29%` cancel-flight fills & `0.01–0.03 bps` half-spread require `<1ms` event quoting |
| **C. Cross-Asset** | 1s $\Delta R^2$ from Spot + BTC (`25ms` delay) | **+17.2 bps** (`t=+6.35`) | **+19.5 bps** (`t=+4.56`) | **+14.1 bps** (`t=+3.37`) | Significant on all 3 assets; lift peaks in high-vol tercile & Europe UTC |
| **C++17 L2 Engine** | Zero-Copy Batch (`100k` ev, `depth=20`) | **10.28M ev/s** (`97 ns/ev`) | **100.6x** vs Python | **156.3x** at `depth=100` | **0 mismatches** (`max_abs_diff = 0.0`) incl. atomic fault rollback |

---

## Empirical Highlights

![Study A: Microstructure Signal Decay & Volatility vs Direction Decomposition](docs/figures/horizon_latency_decay.png)

![Study B: FIFO Passive Market-Making & Adverse Selection](docs/figures/maker_adverse_selection.png)

![Study C: Cross-Asset Lead-Lag & Intraday Regime Attribution](docs/figures/cross_asset_regime_attribution.png)

![C++17 Integer-Tick Atomic L2 Order-Book Engine Benchmark](docs/figures/cpp_replay_benchmark.png)

---

## Quickstart

Requires Python 3.10+ (3.11/3.12 recommended) and a C++17 compiler (`clang++` or `g++`).

```bash
# 1. Install package + dev tools and verify C++17 build, lint, strict mypy, and full test suite
python3 -m venv .venv && source .venv/bin/activate
make install && make check

# 2. Run the C++17 vs Python atomic L2 parity benchmark
make benchmark-cpp

# 3. Reproduce the real-market Binance Vision study (3-day --fast dev subset or full 10-day study)
make reproduce-fast    # ~3 min, stays inside development window
make reproduce         # Full 10-day study (downloads 4.81 GB into gitignored data/raw/)
```

### Concise CLI (`lob-forge`)

The package installs `lob-forge` (and alias `microstructure-alpha-lab`) with 8 focused subcommands:

- `lob-forge fetch` — Download and SHA-256-verify Binance Vision daily archives.
- `lob-forge build-features` — Single-pass Polars/NumPy causal feature + cross-asset builder (`t < d`).
- `lob-forge horizon-decay` — Multi-horizon, multi-latency OOS decay & log-loss decomposition.
- `lob-forge backtest-taker` — Purged walk-forward expected-edge taker backtest (Ridge/HGB + HAC/DSR).
- `lob-forge backtest-mm` — Continuous-time FIFO passive market-making A/B simulator (`naive_mm`, `inventory_mm`, `alpha_skew_mm`).
- `lob-forge replay-l2` — Atomic L2 snapshot/delta replay via C++17 engine (or Python fallback).
- `lob-forge benchmark-cpp` — C++17 vs Python parity and depth-scaling throughput benchmark.
- `lob-forge run-study` — Execute the full config-driven market study ([configs/study.yaml](configs/study.yaml)).

---

## Architecture

```text
configs/
  study.yaml              Pinned dates, instruments, fee tiers, latencies, holdout split, seeds
cpp/
  l2_replay.{hpp,cpp}     Zero-dependency C++17 int64-tick atomic L2 book + C ABI batch engine
src/lob_forge/
  data_pipeline.py        Vectorized Polars/NumPy Binance Vision ingest, rolling-depth OFI, causal joins
  econometrics.py         Newey-West HAC, Politis-Romano bootstrap, DSR, White RC, BH-FDR, log-loss split
  models.py               PurgedWalkForwardCV, Ridge/HGB Expected-Edge, AlphaSignalModel, decay analyzer
  market_maker.py         Continuous-time FIFO queue-position & cancel-flight passive MM simulator
  execution_sim.py        Stateful order execution simulator with live signal cancel/replace & depth FIFO
  portfolio.py            Mark-to-market equity/margin, quadratic holding-time inventory cost, active Sharpe
  cpp_book.py             ctypes zero-copy CSR bridge + exact parity & depth-scaling benchmark
  l2_replay.py            Pure-Python AtomicOrderBookReplayer reference implementation
  holdout.py / protocol.py / label_math.py   Immutable holdout manifests, purging, exact decimal labels
  cli.py                  8-subcommand CLI entry point
scripts/
  run_market_study.py     One-command reproducible real-market study & publication figure generator
  build_cpp_l2_replay.sh  Cross-platform clang++/g++ C++17 shared library & binary build script
  check_repository.py     Repo hygiene, secret, link, workstation-path, and anti-slop verifier
docs/
  research_report.md      Full empirical quant research memo
  study_summary.json      Compact verified metrics & SHA-256 archive provenance
  figures/*.png           Publication-grade 300-DPI figures generated directly from real data
```

Additional guides: [Documentation Index](docs/README.md) · [Market Data Guide](data/README.md) · [Contributing Guide](CONTRIBUTING.md) · [Citation](CITATION.cff) · [MIT License](LICENSE).
