# Microstructure Alpha Lab

[![Checks](https://github.com/hlemonnier/microstructure-alpha-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hlemonnier/microstructure-alpha-lab/actions/workflows/ci.yml) · [MIT license](LICENSE)

Can a price signal survive the cost of trading it? This project replays crypto order books in Python and C++17 to separate price prediction from execution. The studies cover taker fees, passive fills, cross-asset signals, portfolio hedging and price reversals after sharp falls.

**The six-day result failed to replicate.** With a taker fee of 1 basis point and no maker fee, the strategy gained 126 basis points over six days and lost 2,774 over 292 other days. Three of 16 settings made money in the replication, all at the lowest taker fee of 0.5 basis points. None passed the statistical test after correction for multiple comparisons.

[Research report](docs/research_report.md) · [Study F replication](docs/study_f_replication.json) · [Rebound study](docs/rebound_study.json) · [Reversal mechanisms](docs/rebound_mechanism.json)

![Study F replication showing cumulative net returns on the additional 292 days](docs/figures/study_f_replication.png)

## Quickstart

Use Python 3.10+ (3.11 or 3.12 recommended), Make and a C++17 compiler such as Clang or GCC. The checks use local fixtures and require no exchange account.

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
make check
python -m lob_forge.cli benchmark-cpp --events 5000
```

The last command feeds the same order-book events to the Python and C++ engines. Look for zero mismatches before interpreting throughput. Use `make benchmark-cpp` for the larger benchmark.

[Market data guide](data/README.md) · [Contributing](CONTRIBUTING.md) · [Cite this software](CITATION.cff)

## Key Verified Empirical Findings

The main Binance study uses 14 development days and six held-out days across two volatility regimes. The Bybit depth study covers four days. The Study F replication uses a separate 292-day sample. Studies G and H use longer histories, detailed in the [research report](docs/research_report.md). See the [underlying metrics](docs/study_summary.json) for the original comparison.

| Study | Core Metric (Untouched Holdout / Purged OOS) | `BTCUSDT` | `ETHUSDT` | `SOLUSDT` | Key Takeaway |
|---|---|---:|---:|---:|---|
| **A. Multi-Regime Decay** | 1s OOS $R^2$ (`L = 25ms`): Volatile / Calm | +6.33% / +3.59% | +5.65% / +3.54% | +3.59% / +2.99% | Calm Aug 2023 is `2.28x` lower vol (`1.60%` vs `3.65%` daily 1m RV) |
| **A. Taker Fee Wall** | Positive-Fee Survivors (BH-FDR `q = 0.05`, Both Regimes) | **0 / 16** | **0 / 16** | **0 / 16** | **12/12** zero-fee cells pass vs **0/48** positive-fee cells (`>= 0.5 bps`) |
| **A. Online RLS vs Batch** | Volatile Holdout $\Delta$MSE (`Dev-Selected hl`, `HAC t`) | **+1.56%** (`+19.7`) | **+1.12%** (`+28.2`) | **+0.14%** (`+5.8`) | Lower MSE than daily Batch Ridge on **6/6** regime-asset holdouts (`+0.14–0.63%` calm, `t = +0.4 / +1.3 / +2.9`) |
| **B. Passive FIFO MM** | `alpha_skew_mm` vs `naive_mm` PnL: Volatile / Calm | **-39% / -54%** | **-35% / -56%** | **-35% / -53%** | Beats `naive` & `inventory` on all 6 holdouts, but still loses on all 6; calm BTC `-0.439 bps` w/ rebate |
| **B2. Event + Hysteresis** | `queue_preserve_mm` Cancel-Flight Drop (`25ms`) | `29.1% -> 19.8%` | `28.2% -> 19.8%` | `29.6% -> 25.9%` | Preserves `27.1k–36.0k` front-of-queue quotes; wider spreads cut loss `57–80%` |
| **C. Cross-Asset Lead** | 1s $\Delta R^2$ (`25ms` delay): Volatile / Calm (bps) | **+17.2 / +11.8** | **+19.5 / +59.2** | **+14.1 / +6.7** | ETH/SOL lift is significant in both regimes (`HAC t = +3.03 to +4.56`); calm BTC is not (`t = +1.26`) |
| **D. Real 500-Lvl L2** | Purged 1s $\Delta R^2$ (`L1+L2..L10` vs L1, Bybit C++17) | **+37.6 bps** (`+7.3`) | **+48.8 bps** (`+9.5`) | — | `281.9M` lvl updates @ `17.28M/s` (`0` diff); `book_slope_imbalance` drives lift |
| **E. Portfolio MM** | `portfolio_beta_skew_mm` vs `isolated_mm` (Vol / Calm) | Peak $\Delta$ **-64% / -60%** | MaxDD **-12.8% / -10.9%** | HrVar **-27.5% / -25.7%** | `$0` hedge cost beats `2 bps` BTC taker hedging (`+$10.0k`, `t = +6.75` vol) |
| **F. Dislocation Hybrid** | Published 6d Holdout (`timed_hybrid`, `0.0bp` Maker, `L=25ms`) | `1.0bp`: +125.9 bps (`t=+2.88`) | `1.7bp`: +106.8 bps (`t=+2.47`) | `2.0bp`: +98.6 bps (`t=+2.29`) | **13/16** pooled BH-FDR pass on `77` trades, but see the next row |
| **F. Replication** | Same Protocol on `292` Unused Days (`2023-05-24..2024-03-20`) | `1.0bp`: **-2,774 bps** (`t=-1.16`) | `1.7bp`: **-6,783 bps** (`t=-2.58`) | `2.0bp`: **-8,502 bps** (`t=-3.11`) | **0/16** cells pass; `16,145` trades: the 6-day result does not replicate |
| **G. SOL Crash Rebound** | Buy a 15-min Fall of `300 bps`, Sell 15 min Later, `5 bps` per Side (`2024-04..2026-12`) | BTC, bars: +65.0 bps (`t=+1.94`) | ETH, bars: +34.5 bps (`t=+2.49`) | **+65.5 bps** (`t=+3.05`) | Passes its single test on `139` SOL trades, but the gains are concentrated and exposed to deep drawdowns; see Study H for what to expect |
| **H. Why Falls Come Back** | Reversal 15 min after a Fall of `300 bps`, Before Fees, Top 100 Coins (`181,320` Falls, `2020-10..2026-11`) | Spot 2017-19: +19.2 bps (`t=+5.64`) | Perps to 2024-03: +23.4 bps (`t=+5.60`) | Perps from 2024-04: +8.6 bps (`t=+3.10`) | Forced selling is not shown to be the cause: **0/6** tests survive Holm, and the rebound predates leverage on Binance; no filter is validated |
| **B2. MM Queue Map** | Front-of-Queue (`q=0.00`) vs Back (`q=1.00`) Breakeven | Calm `-0.028` / `-0.741` | Calm `-0.160` / `-0.785` | Calm `-0.650` / `-0.891` | Front-of-queue flips net positive at `-0.2` VIP9 rebate on calm BTC (`+0.172`) & calm ETH (`+0.040`), not on volatile BTC (`-0.014`) |
| **C++17 L2 Engine** | Zero-Copy Batch (`100k` ev, `depth=20`, `0` mismatches) | **9.52M ev/s** (`105 ns`) | **94.5x** vs Python | **174.0x** at `depth=100` | Real Bybit 500-level parity `4/4` PASS on the first `2,000` events of each archive (`max_abs_diff = 0.0`) |

---

## Empirical Highlights

![Study G: net PnL of buying sharp SOL falls, and the same rule on other coins](docs/figures/rebound_study.png)

![Study H: reversal after 3% moves by sample, open interest and year](docs/figures/rebound_mechanism.png)

![Study F: Two-Horizon Dislocation Alpha, Hybrid FIFO Passive Unwind & Passive MM Breakeven Map](docs/figures/dislocation_alpha_hybrid.png)

![Multi-Regime Robustness & Causal Online RLS Adaptation](docs/figures/multi_regime_rls.png)

![Study B2: Event-Driven Alpha, Queue-Preserving Hysteresis & Passive MM Pareto Frontier](docs/figures/mm_latency_pareto.png)

![Study D: Real 500-Level Exchange L2 Order-Book Study via C++17 Engine](docs/figures/real_l2_multilevel_ofi.png)

![Study E: Synchronized Multi-Asset Beta-Neutral Portfolio MM & BTC-Perp Hedging](docs/figures/portfolio_mm_hedging.png)

Additional figures in [docs/figures/](docs/README.md): [Study A Signal Decay](docs/figures/horizon_latency_decay.png) · [Study B Passive MM](docs/figures/maker_adverse_selection.png) · [Study C Cross-Asset Attribution](docs/figures/cross_asset_regime_attribution.png) · [C++17 Replay Benchmark](docs/figures/cpp_replay_benchmark.png).

---

## System Architecture

The Polars and NumPy pipeline uses observations available before each decision. Labels enter the online regression after the prediction horizon. The simulator tracks inventory and FIFO queue position. The C++17 engine processes book updates at integer ticks. The report describes the dependence corrections, bootstrap intervals and multiple-testing controls.


```mermaid
flowchart LR
    subgraph Feeds["SHA-256 Verified Market Feeds (gitignored data/raw/)"]
        BV["Binance Vision L1 + Trades (20 Full 24h Days, 180 ZIPs, 612M Events)"]
        L2F["Bybit 500-Level L2 Snapshot+Delta (4 Full 24h Days, 282M Level Updates)"]
    end

    subgraph Engines["Strictly Causal Feature & Book Engines (t < d)"]
        DP["Polars/NumPy Pipeline (Rolling-Depth OFI, TFI, Cross-Feed Delay)"]
        CPP["C++17 int64 Atomic L2 Engine (libl2_replay CSR Batch + Undo Rollback)"]
    end

    subgraph Research["Empirical Research Modules (Purged + Embargoed OOS)"]
        MOD["Alpha Models (Ridge, HGB, Delayed-Release OnlineRLSAlpha)"]
        DIS["Study F Dislocation (1s+60s Dual Horizon + FIFO Passive Unwind)"]
        MM["FIFO Passive MM (Event-Driven Alpha, queue_preserve_mm, Pareto & Rebate Map)"]
        PMM["Portfolio MM (Causal Betas, Beta-Skew, Latency BTC Taker Hedge)"]
        L2S["Multi-Level L2 Study (L1 vs L2..L5 vs L6..L10 + Book Slope)"]
    end

    subgraph Inference["Inference & Reproducible Artifacts"]
        ECON["Econometrics (Newey-West HAC, Stationary Bootstrap, DSR, White RC, BH-FDR)"]
        OUT["docs/study_summary.json + 9 Publication Figures + Research Report"]
    end

    BV --> DP
    BV --> DIS
    BV --> MM
    BV --> PMM
    L2F --> CPP
    DP --> MOD
    DP --> DIS
    MOD --> MM
    MOD --> PMM
    CPP --> L2S
    MOD --> ECON
    DIS --> ECON
    MM --> ECON
    PMM --> ECON
    L2S --> ECON
    ECON --> OUT
```

---

## Reproduce the market studies

The commands below use the archives described in the [market data guide](data/README.md). Start with the development subset. The full run updates the published summary and figures, so run it in a clean working copy.

```bash
make reproduce-fast
make reproduce
```

Fast runs put the summary, figures and holdout manifest in `artifacts/fast/` by default. Use `--fast` again with `--figures-only` or `--update-study-f` to work on those outputs. Full runs retain the paths in `configs/study.yaml`. Explicit `--output-summary` and `--figures-dir` paths take precedence.

Declare each regime’s days once in increasing ISO date order. All fast dates must belong to that regime’s full development window. A terminal test day cannot appear in another regime. New summaries and holdout manifests record both the configuration digest (`config_sha256`) and the input archive digest (`input_manifest_sha256`). Partial updates check the mode, windows and configuration digest when present.

### Inspect a paper run

After a recording has started, run `python scripts/paper_trade_rebound.py report --folder artifacts/paper_rebound`. The report separates positions still exposed to the market from completed sales awaiting funding data. A retry keeps the original exit time and price. See [the recorder](scripts/paper_trade_rebound.py) for the assumptions behind the simulated fills.

### Concise CLI (`lob-forge`)

The package installs `lob-forge` (and alias `microstructure-alpha-lab`) with **11 focused subcommands**:

- `lob-forge fetch` — Download and SHA-256-verify Binance Vision daily archives.
- `lob-forge build-features` — Single-pass Polars/NumPy causal feature + cross-asset builder (`t < d`).
- `lob-forge horizon-decay` — Multi-horizon, multi-latency OOS decay & 3-class log-loss decomposition.
- `lob-forge backtest-taker` — Purged walk-forward expected-edge taker backtest (Ridge/HGB + HAC/DSR).
- `lob-forge backtest-mm` — Continuous-time FIFO passive MM (`naive_mm`, `inventory_mm`, `alpha_skew_mm`, `queue_preserve_mm`), `--event-driven` sub-second alpha, and `--pareto` latency/Pareto sweep.
- `lob-forge backtest-dislocation` — Two-horizon (`1s + 60s`) dislocation alpha with stateful hysteresis and back-of-queue FIFO passive-unwind execution.
- `lob-forge replay-l2` — Atomic L2 snapshot/delta CSV replay via C++17 engine (or Python fallback).
- `lob-forge l2-study` — Real multi-level exchange L2 C++17 replay and purged depth-band OOS study (Bybit/Tardis).
- `lob-forge backtest-portfolio-mm` — Synchronized multi-asset beta-neutral portfolio MM & BTC taker hedging comparison.
- `lob-forge benchmark-cpp` — C++17 vs Python parity and depth-scaling throughput benchmark.
- `lob-forge run-study` — Execute the full config-driven market study ([configs/study.yaml](configs/study.yaml)).

---

## Repository Structure

```text
configs/
  study.yaml              Pinned 20-day multi-regime dates, B2 Pareto/rebate grid, Study D L2, Study E portfolio MM, Study F dislocation
cpp/
  l2_replay.{hpp,cpp}     Zero-dependency C++17 int64-tick atomic L2 book + C ABI batch engine
src/lob_forge/
  data_pipeline.py        Vectorized Polars/NumPy Binance Vision ingest, rolling-depth OFI, causal joins
  econometrics.py         Newey-West HAC, Politis-Romano bootstrap, DSR, White RC, BH-FDR, autocorrelation, log-loss split
  models.py               PurgedWalkForwardCV, Ridge/HGB Expected-Edge, delayed-release OnlineRLSAlpha, decay analyzer
  dislocation_strategy.py Two-horizon (1s+60s) dislocation alpha, stateful hysteresis & back-of-queue FIFO passive unwind
  market_maker.py         Continuous-time FIFO MM, event-driven alpha, queue_preserve_mm hysteresis, Pareto & queue-rebate maps
  portfolio_mm.py         Synchronized multi-asset FIFO portfolio MM, causal OLS betas, beta-skew & latency BTC hedging
  l2_study.py             Real Bybit/Tardis multi-level L2 C++17 replay, depth-band OFI/book-slope features & OOS study
  l2_ingest.py / data_sources.py   L2 archive downloads, imports & canonical row normalizers
  execution_sim.py / portfolio.py  Stateful execution simulator & mark-to-market accounting
  cpp_book.py / l2_replay.py       Zero-copy ctypes CSR bridge & pure-Python reference replayer
  holdout.py / protocol.py / label_math.py   Immutable holdout manifests, purging, exact decimal labels
  cli.py                  11-subcommand CLI entry point
scripts/
  replicate_study_f.py    Pre-specified replication of Study F on every other archived day
  run_rebound_study.py    Study G: selection and single out-of-sample test of the SOL crash rebound
  run_rebound_mechanism.py  Study H: why sharp moves come back, tested on 100 coins, Spot and rises
  paper_trade_rebound.py  Study G on live prices, on paper: no order, no account
  modal_paper_trade.py    Runs the paper trader on Modal until a fixed end time
  run_market_study.py     One-command reproducible multi-regime + real L2 + portfolio MM + Study F runner & 9-figure generator
  build_cpp_l2_replay.sh  Cross-platform clang++/g++ C++17 shared library & binary build script
  check_repository.py     Repository hygiene, local links and reproducibility checks
docs/
  research_report.md      Full empirical quant research memo (Studies A, A-RLS, B, B2, C, D, E, F, G, H)
  study_summary.json      Compact verified metrics & SHA-256 archive provenance
  figures/*.png           Publication-grade 300-DPI figures generated directly from real data
```

Additional guides: [Documentation Index](docs/README.md) · [Market Data Guide](data/README.md) · [Contributing Guide](CONTRIBUTING.md) · [Citation](CITATION.cff) · [MIT License](LICENSE).
