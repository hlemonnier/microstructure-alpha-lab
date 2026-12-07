# Microstructure Signal Decay, Taker Economics, and FIFO Passive Adverse Selection in Crypto Perpetual Futures

**Study ID:** `binance_um_microstructure_2024q1`  
**Universe:** `BTCUSDT`, `ETHUSDT`, `SOLUSDT` (Binance USD-M Perpetuals + Binance Spot)  
**Data Window:** `2024-03-21` to `2024-03-30` (10 consecutive full 24h UTC days; 7-day development `2024-03-21..2024-03-27`, 3-day untouched terminal holdout `2024-03-28..2024-03-30`)  
**Empirical Volume:** 401.10M raw market events (328.36M BBO quote ticks, 42.91M perpetual trades, 29.83M spot trades) across 90 SHA-256-verified Binance Vision archives (`4.81 GB`; manifest SHA-256 `6baa77be8c680dff510e27b688755e2b06dd72fb4e7dbcf9efa1dd0db0d52190`)  
**Machine-Readable Results:** [study_summary.json](study_summary.json) | **Pinned Config:** [study.yaml](../configs/study.yaml)

---

## Executive Summary

Short-horizon order-book and trade-flow signals in liquid cryptocurrency perpetuals exhibit substantial, genuine statistical predictability, yet routinely fail to generate positive net returns when monetized through liquidity-taking execution. This study quantifies both sides of that economic boundary on **401.10 million raw Binance Vision ticks** across `BTCUSDT`, `ETHUSDT`, and `SOLUSDT` under strict causal time-stamping (`t < d`), immutable terminal holdout separation, dependence-aware inference (Newey-West HAC, Politis-Romano stationary bootstrap, Bailey–López de Prado Deflated Sharpe Ratio, White's Reality Check, and Benjamini-Hochberg FDR), and continuous-time FIFO queue-position market-making simulation.

Four empirical findings anchor the study:

1. **Strong sub-second predictability decays rapidly with horizon and latency — and collapses below realistic taker fees (Study A).** At `L = 25 ms`, out-of-sample 1-second Ridge predictability reaches $R^2 = +6.33\%$ (Spearman IC $= 0.423$) on `BTCUSDT`, $+5.65\%$ (`0.371`) on `ETHUSDT`, and $+3.59\%$ (`0.266`) on `SOLUSDT`. Yet top/bottom decile expected markouts peak at only `0.54–0.60 bps` (`5s–15s`), far below realistic round-trip taker fee walls (`1.0–8.0 bps`). In expected-edge taker backtests (`H = 5s`, `L = 25ms`), Ridge and HGB earn `+12,941` to `+15,174 bps` at `0.0 bps` fees (`HAC t = +25.6 to +52.4`, `DSR = 1.000`, White RC `p = 0.001`), confirming real frictionless signal. At any positive fee tier (`0.5–4.0 bps` one-way), **0 of 24** asset-model-fee configurations survive Benjamini-Hochberg FDR (`q = 0.05`).
2. **Exact 3-class log-loss decomposition exposes the volatility-vs-direction illusion (Study A).** On `100ms–1s` horizons, conditional direction AUC is genuinely high (`0.963 -> 0.860` on BTC) because the quoted spread is only `0.016–0.063 bps` (1 tick), making next-tick flicks predictable. By `5s–60s`—where cumulative price moves could theoretically clear fees—conditional direction AUC decays toward coin-flip (`0.547` BTC, `0.540` ETH, `0.508` SOL; conditional direction log-loss `0.6904–0.6936` vs `ln 2 = 0.6931`) while movement/volatility AUC remains elevated (`0.697 / 0.611 / 0.574`).
3. **Causal alpha skewing cuts passive market-making losses by 35–46% under realistic back-of-queue FIFO physics, while quantifying the physical gap to touch-quoting profitability (Study B).** On untouched 3-day holdout ticks (`order_latency = cancel_latency = 25 ms`, `queue_position_scale = 1.0`), `alpha_skew_mm` outperforms `naive_mm` by `+$38.3k` (`-46%`, `HAC t = +9.72`) on `BTCUSDT`, `+$38.3k` (`-35%`, `t = +9.60`) on `ETHUSDT`, and `+$76.3k` (`-35%`, `t = +17.06`) on `SOLUSDT`—and beats `inventory_mm` on every asset (`+$21.7k / +$13.2k / +$26.5k`, `t = +8.89 to +16.32`; across 8 OOS days, `t = +15.8 to +23.8`). On `BTCUSDT`, causal alpha lowers 5s–30s adverse selection by `0.087–0.102 bps` vs `inventory_mm`. However, unbuffered touch-quoting remains net negative (`-0.31` to `-0.67 bps/turnover` even at a `-0.2 bps` VIP9 maker rebate) due to three directly measured physical constraints: ultra-fine `0.008–0.031 bps` quoted half-spreads, `12%–29%` of fills occurring during `25ms` cancel flight (`19%–35%` at `100ms`), and the back-of-queue priority forfeiture created by frequent re-quoting.
4. **Causal Spot-to-Perp and BTC-to-Alt lead-lag features add statistically significant OOS explanatory power, concentrated in high-volatility regimes (Study C).** Under strict `25 ms` cross-feed publisher delay, adding Spot trades and BTC lead features improves 1s OOS $R^2$ by `+17.2 bps` on `BTCUSDT` (hourly MSE-reduction `HAC t = +6.35`, `p = 9.1e-9`), `+19.5 bps` on `ETHUSDT` (`t = +4.56`, `p = 1.1e-5`), and `+14.1 bps` on `SOLUSDT` (`t = +3.37`, `p = 6.2e-4`), decaying smoothly at `50 ms` delay. For `ETHUSDT` and `SOLUSDT`, BTC lead contributes `~3–7x` more $R^2$ lift than same-asset Spot flow, and cross-asset IC lift peaks in the high-volatility tercile (`+0.0021` to `+0.0040`) and the Europe UTC session (`08:00–16:00`).
5. **Production C++17 integer-tick L2 replay achieves 100.6x speedup with zero parity drift.** Replaying `100,000` multi-level L2 events (`depth = 20`, `243,984` level updates, `7` injected protocol faults) through the flat `int64_t`-tick C++17 batch engine achieves **`10.28M` events/sec (`97.25 ns/event`)** vs `102.2k` events/sec (`9,784 ns/event`) in Python with **`0` mismatches (`max_abs_diff = 0.0`)**, scaling to **`156.3x`** at `depth = 100`.

---

## 1. Data Provenance, Causal Pipeline & Validation Protocol

### 1.1 Pre-Specified Window & Archive Integrity

Binance Vision discontinued daily USD-M Futures `bookTicker` archives after `2024-03-30` (`2024-03-31` returns HTTP 404). To prevent date selection bias, the study pre-specified the **final 10 consecutive full 24-hour UTC days** with complete archive coverage across all 9 streams (`futures/um/bookTicker`, `futures/um/aggTrades`, and `spot/aggTrades` for `BTCUSDT`, `ETHUSDT`, `SOLUSDT`):

| Partition | UTC Dates | Calendar Coverage | Purpose |
|---|---|---|---|
| **Development** | `2024-03-21` to `2024-03-27` | 7 full 24h days (Thu–Wed weekly cycle) | Feature engineering, purged walk-forward CV, threshold & MM skew calibration |
| **Terminal Holdout** | `2024-03-28` to `2024-03-30` | 3 full 24h days (Thu–Sat) | Quarantined single-shot evaluation of frozen dev-selected procedures |
| **Fast Repro (`--fast`)** | `2024-03-25..26` dev / `2024-03-27` val | 3 days strictly inside development | Rapid local verification without touching terminal holdout |

Every one of the 90 ZIP archives (`4,812,271,184` bytes total) was verified against its official Binance Vision `.CHECKSUM` SHA-256 digest (`input_archive_sha256` recorded in [study_summary.json](study_summary.json)). Processed data volumes:

| Symbol | Tick / Lot | Raw Perp Quotes | Raw Perp Trades | Raw Spot Trades | 1s Decision Rows | Stale Rows (`>5s`) |
|---|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` | `0.1` / `0.001` | 142,261,945 | 16,871,011 | 15,402,484 | 863,992 | 2 |
| `ETHUSDT` | `0.01` / `0.001` | 105,650,658 | 14,014,294 | 9,506,431 | 863,992 | 3 |
| `SOLUSDT` | `0.001` / `1.0` | 80,445,042 | 12,027,091 | 4,924,127 | 863,991 | 2 |
| **Total** | — | **328,357,645** | **42,912,396** | **29,833,042** | **2,591,975** | **7 (0.0003%)** |

### 1.2 Strictly Causal Microstructure Features & Leakage Controls

All features are computed in a single vectorized Polars/NumPy pass (`src/lob_forge/data_pipeline.py`) on a regular 1-second UTC grid with strict prefix causality (`t < d` for local quotes/trades; `t < d - delay_ms` for cross-asset Spot and BTC feeds):

- **Top-of-book & quote dynamics (8 features):** `spread_bps`, `top_imbalance`, `microprice_dev_bps`, `log_top_notional`, `quote_age_ms`, `quote_updates_1s`, `bid_age_ms`, `ask_age_ms`.
- **Event-level Cont–Kukanov–Stoikov OFI (7 scales):** `ofi_{100ms, 200ms, 500ms, 1s, 5s, 15s, 60s}` computed across every raw BBO tick transition and normalized by the **60-second rolling average top-of-book depth** (avoiding end-of-bucket denominator explosions).
- **Aggressive signed trade flow (7 features):** `tfi_{200ms, 1s, 5s, 15s}` (signed via `is_buyer_maker`), `trade_intensity_1s`, `signed_trade_vol_ratio_1s`, `vwap_dev_bps_1s`.
- **Gap-guarded returns, realized volatility & interactions (8 features):** `ret_{1s, 5s, 15s, 60s}_bps`, `rv_{5s, 60s}_bps` (returning `NaN` across wall-clock gaps rather than spanning missing ticks), `ofi_x_imbalance`, `ofi_x_spread_bps`.
- **Causal cross-asset feeds (3 Spot + 3 BTC features at `25ms` and `50ms` delays):** `spot_perp_basis_bps`, `spot_ret_1s_bps`, `spot_tfi_1s`, and (for ETH/SOL) `btc_ret_1s_bps`, `btc_ofi_1s`, `btc_tfi_1s`.

Every chronological split enforces `purge_ms = 60,000` and `embargo_ms = 60,000` (`PurgedWalkForwardCV`), standardizers fit strictly inside training folds (`FoldStandardizer`), and HGB models disable internal shuffled early stopping (`early_stopping=False`).

---

## 2. Study A: Signal Horizon & Latency Decay + Taker Economics

![Study A: Horizon & Latency Decay and Volatility vs Direction AUC](figures/horizon_latency_decay.png)

### 2.1 Horizon and Latency Decay Surface (Untouched Holdout)

Models are fit with L2-regularized Ridge (`alpha = 100.0`) on purged development dates (`2024-03-21..2024-03-27`) using the 30 base perpetual features and evaluated strictly out-of-sample on `2024-03-28..2024-03-30` across 40 `(latency, horizon)` cells per asset:

| Symbol | Latency | Horizon | OOS $R^2$ | Spearman IC | Decile Markout (bps) | Executable Taker Gross (bps) | Mean Spread (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` | 0 ms | 100 ms | +4.40% | 0.3546 | +0.0875 | +0.0693 | 0.0156 |
| `BTCUSDT` | 0 ms | 1 s | +6.79% | 0.4358 | +0.3302 | +0.3131 | 0.0156 |
| `BTCUSDT` | 0 ms | 5 s | +5.22% | 0.3240 | +0.5892 | +0.5722 | 0.0156 |
| `BTCUSDT` | 25 ms | 100 ms | +3.16% | 0.3349 | +0.0754 | +0.0580 | 0.0158 |
| `BTCUSDT` | 25 ms | 1 s | +6.33% | 0.4233 | +0.3126 | +0.2958 | 0.0158 |
| `BTCUSDT` | 25 ms | 5 s | +4.97% | 0.3179 | +0.5684 | +0.5518 | 0.0158 |
| `BTCUSDT` | 25 ms | 15 s | +2.06% | 0.1887 | +0.5974 | +0.5808 | 0.0158 |
| `BTCUSDT` | 25 ms | 60 s | +0.03% | 0.0708 | +0.3070 | +0.2903 | 0.0158 |
| `BTCUSDT` | 250 ms | 100 ms | +0.94% | 0.2072 | +0.0327 | +0.0167 | 0.0153 |
| `BTCUSDT` | 250 ms | 5 s | +3.38% | 0.2742 | +0.4438 | +0.4281 | 0.0153 |
| `ETHUSDT` | 25 ms | 1 s | +5.65% | 0.3713 | +0.3542 | +0.3235 | 0.0300 |
| `ETHUSDT` | 25 ms | 5 s | +2.92% | 0.2255 | +0.5361 | +0.5053 | 0.0300 |
| `ETHUSDT` | 25 ms | 60 s | +0.12% | 0.0637 | +0.4591 | +0.4273 | 0.0300 |
| `SOLUSDT` | 25 ms | 500 ms | +4.13% | 0.3061 | +0.3099 | +0.2432 | 0.0627 |
| `SOLUSDT` | 25 ms | 1 s | +3.59% | 0.2658 | +0.4055 | +0.3387 | 0.0627 |
| `SOLUSDT` | 25 ms | 5 s | +1.25% | 0.1367 | +0.5430 | +0.4774 | 0.0627 |
| `SOLUSDT` | 25 ms | 60 s | -0.36% | 0.0170 | +0.3894 | +0.3220 | 0.0627 |

Two structural laws emerge directly from the surface:
- **Severe latency sensitivity at sub-second scales:** Moving from `0 ms` to `250 ms` execution latency destroys **79% of `100ms` $R^2$ on `BTCUSDT`** (`4.40% -> 0.94%`), **77% on `ETHUSDT`** (`3.23% -> 0.73%`), and **82% on `SOLUSDT`** (`3.84% -> 0.68%`, where executable taker gross return turns negative at `-0.019 bps`).
- **Peak expected markout never clears taker fee walls:** Across every asset, latency, and horizon, the top/bottom decile gross taker edge peaks at `0.48–0.60 bps` (`5s–15s`), leaving a structural deficit against even the lowest `1.0 bps` round-trip VIP taker hurdle (`0.5 bps` one-way), let alone Binance institutional (`4.0 bps` RT) or retail VIP0 (`8.0 bps` RT) fees.

### 2.2 Exact Log-Loss Decomposition: Volatility vs Conditional Direction

Using exact rational-decimal 3-class move labels (`label_math.py`, thresholded at half-spread) at `L = 25 ms`, total 3-class log-loss decomposes identically (verified to `< 1.1e-16`) as $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{move}} + r_{\text{move}} \cdot \mathcal{L}_{\text{dir} \mid \text{move}}$:

| Symbol | Horizon | Total LL (Null LL) | Move LL | Move Rate | Cond. Dir. LL | Movement AUC | Cond. Direction AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` | 100 ms | 0.2635 (0.3492) | 0.2429 | 8.5% | 0.2425 | 0.803 | **0.963** |
| `BTCUSDT` | 1 s | 0.7194 (0.8792) | 0.5559 | 34.2% | 0.4782 | 0.753 | 0.860 |
| `BTCUSDT` | 5 s | 0.9877 (1.0943) | 0.5403 | 71.0% | 0.6301 | 0.745 | 0.721 |
| `BTCUSDT` | 60 s | 0.7548 (0.7598) | 0.0746 | 98.5% | 0.6904 | **0.697** | **0.547** |
| `ETHUSDT` | 100 ms | 0.2852 (0.3570) | 0.2593 | 8.7% | 0.2962 | 0.768 | **0.946** |
| `ETHUSDT` | 5 s | 1.0149 (1.0786) | 0.5135 | 75.8% | 0.6613 | 0.707 | 0.651 |
| `ETHUSDT` | 60 s | 0.7429 (0.7453) | 0.0590 | 98.9% | 0.6914 | **0.611** | **0.540** |
| `SOLUSDT` | 100 ms | 0.5175 (0.5821) | 0.4278 | 17.4% | 0.5164 | 0.697 | **0.827** |
| `SOLUSDT` | 5 s | 0.9097 (0.9325) | 0.2878 | 91.0% | 0.6832 | 0.665 | 0.585 |
| `SOLUSDT` | 60 s | 0.7399 (0.7397) | 0.0528 | 99.1% | 0.6936 | **0.574** | **0.508** |

At `100ms–1s`, ultra-fine 1-tick spreads make the immediate tick flick highly predictable (`Dir AUC = 0.83–0.96`), yet the move size is tiny (`0.08–0.41 bps`). By `5s–60s`, directional entropy reverts rapidly to random walk ($\ln 2 \approx 0.6931$), whereas activity/volatility clustering remains strongly predictable (`Move AUC = 0.57–0.75`).

### 2.3 Expected-Edge Taker Backtest Across Fee Tiers (`H = 5s`, `L = 25ms`)

Using full causal features (Perp + Spot + BTC-lead at `25ms`), `RidgeExpectedEdge` and `HGBExpectedEdge` predict executable `long_gross_bps` and `short_gross_bps` and apply exact multiplicative fee algebra: $(1 - c) g_L - 2c$ and $(1 + c) g_S - 2c$. Action thresholds are selected strictly on development validation (`2024-03-27`) and frozen on untouched holdout (`2024-03-28..2024-03-30`). Deflated Sharpe Ratio accounts for all `150` tested configurations (`3 symbols × 2 models × 5 fees × 5 thresholds`):

| Symbol | Model | One-Way Fee | Holdout Trades | Win Rate | Total Net (bps) | Mean / Trade (bps) | Newey-West HAC `t` | DSR (`M=150`) | White RC `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` | Ridge | 0.0 bps | 36,132 | 55.2% | **+14,925.9** | +0.4131 | +50.94 | **1.000** | 0.001 |
| `BTCUSDT` | HGB | 0.0 bps | 34,345 | 56.8% | **+15,174.0** | +0.4418 | +52.42 | **1.000** | 0.001 |
| `BTCUSDT` | Ridge | 0.5 bps | 39 | 33.3% | -38.9 | -0.9971 | -1.71 | 0.000 | 1.000 |
| `BTCUSDT` | HGB | 0.5 bps | 1 | 0.0% | -0.1 | -0.0748 | -1.00 | 0.000 | 0.938 |
| `BTCUSDT` | Ridge / HGB | 1.0–4.0 bps | 0–1 | 0.0% | 0.0 to -1.1 | — | $\le 0.00$ | $\le 0.004$ | 1.000 |
| `ETHUSDT` | Ridge | 0.0 bps | 36,119 | 52.3% | **+12,941.4** | +0.3583 | +37.73 | **1.000** | 0.001 |
| `ETHUSDT` | HGB | 0.0 bps | 34,517 | 54.1% | **+13,959.5** | +0.4044 | +41.99 | **1.000** | 0.001 |
| `ETHUSDT` | Ridge | 0.5 bps | 132 | 38.6% | -115.8 | -0.8776 | -2.49 | 0.000 | 0.606 |
| `ETHUSDT` | HGB | 0.5 bps | 10 | 70.0% | +15.1 | +1.5101 | +0.89 | 0.027 | 0.569 |
| `ETHUSDT` | HGB | 1.0 / 2.0 bps | 3 / 1 | 66.7% / 100% | +4.1 / +5.8 | — | +0.27 / +1.00 | $\le 0.008$ | $\ge 0.234$ |
| `SOLUSDT` | Ridge | 0.0 bps | 32,854 | 55.4% | **+13,039.7** | +0.3969 | +25.58 | **1.000** | 0.001 |
| `SOLUSDT` | HGB | 0.0 bps | 31,970 | 56.3% | **+13,956.8** | +0.4366 | +27.74 | **1.000** | 0.001 |
| `SOLUSDT` | Ridge / HGB | 0.5–4.0 bps | 0 | 0.0% | 0.0 | 0.0000 | 0.00 | 0.004 | $\ge 0.176$ |

**Result:** Development walk-forward (4 OOS dev days `2024-03-24..2024-03-27`) exhibits identical behavior: `+15,373` to `+21,567 bps` at `0.0 bps` (`HAC t = +21.2 to +40.2`, `DSR = 1.000`), collapsing to flat/negative at `>= 0.5 bps`. Across all 30 holdout tests, Benjamini-Hochberg FDR (`q = 0.05`) rejects **exactly 6/30 cells—the 6 zero-fee cells—and 0/24 positive-fee cells**. Expected-edge gating prevents fee bleed by reverting cleanly to the always-flat control (`0.0 bps`), proving that crossing the spread cannot monetize L1/trade-flow alpha on Binance USD-M fee schedules.

---

## 3. Study B: Passive FIFO Market-Making & Adverse Selection

![Study B: FIFO Passive Market-Making Adverse Selection and Holdout Net PnL](figures/maker_adverse_selection.png)

### 3.1 Continuous-Time FIFO Queue & Cancel-Flight Simulator

To evaluate whether short-horizon microstructure alpha creates economic value on the passive side, `src/lob_forge/market_maker.py` replays raw `bookTicker` + `aggTrades` streams chronologically with:
- **Exact back-of-queue FIFO physics:** `queue_position_scale = 1.0` initializes `queue_ahead` to full displayed BBO depth upon order arrival (`t_submit + order_latency_ms`); non-trade book size reductions deplete `queue_ahead` conservatively (`cancel_ahead_fraction = 0.5`), trades at resting price deplete `queue_ahead` before filling our quote, and trade-throughs or opposite-touch crosses guarantee fill.
- **Strict arrival post-only & zero same-timestamp self-fill:** Crossing quotes at activation are rejected rather than granted synthetic maker fills.
- **Realistic cancel-flight pick-off:** Cancels sent at `t` take effect at `t + cancel_latency_ms` (`25 ms` primary, `100 ms` stress), explicitly measuring `fills_during_cancel_flight`.
- **Exact continuous-time coalesced replay:** Verified against uncoalesced raw tick replay on 500k real `BTCUSDT` ticks to `< 6e-10` USD PnL difference and `0` fill discrepancy.
- **Dev-only hyperparameter calibration:** For each asset, `(alpha_skew_weight, alpha_cancel_threshold_bps)` is selected strictly on `2024-03-27` (6 trials/asset = 18 total trials) from a pre-specified grid using a causal `1s` Ridge alpha model trained on `2024-03-21..2024-03-26`, then frozen for the untouched 3-day terminal holdout (`$10k` quote notional, `$50k` max inventory notional).

### 3.2 Untouched 3-Day Holdout A/B Attribution (`25 ms` Latency, `0.0 bps` Maker Fee)

| Symbol | Strategy | Fills | Turnover ($M) | Flight Fills | Half-Spread (bps) | AS 100ms / 1s / 5s / 30s (bps) | Spread PnL ($) | Inventory PnL ($) | Net Flattened PnL ($) | Net (bps) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `BTCUSDT` | `naive_mm` | 245,968 | 1,630.7 | 9,426 (3.8%) | 0.0007 | 0.274 / 0.427 / 0.518 / 0.513 | +106 | -83,705 | -83,609 | -0.513 |
| `BTCUSDT` | `inventory_mm` | 136,890 | 1,101.7 | 14,589 (10.7%) | 0.0626 | 0.411 / 0.578 / 0.674 / 0.669 | +6,897 | -73,861 | -66,968 | -0.608 |
| `BTCUSDT` | **`alpha_skew_mm`** | **105,510** | **895.7** | 12,338 (11.7%) | **0.0651** | **0.399 / 0.531 / 0.587 / 0.567** | **+5,835** | **-51,111** | **-45,277** | **-0.506** |
| `ETHUSDT` | `naive_mm` | 223,101 | 1,258.4 | 8,949 (4.0%) | -0.0025 | 0.514 / 0.756 / 0.859 / 0.858 | -314 | -108,518 | -108,849 | -0.865 |
| `ETHUSDT` | `inventory_mm` | 128,043 | 957.5 | 16,621 (13.0%) | 0.0919 | 0.631 / 0.867 / 0.973 / 0.968 | +8,801 | -92,605 | -83,811 | -0.875 |
| `ETHUSDT` | **`alpha_skew_mm`** | **100,030** | **808.5** | 15,525 (15.5%) | **0.0993** | 0.653 / 0.884 / 0.990 / 0.969 | **+8,029** | **-78,596** | **-70,572** | **-0.873** |
| `SOLUSDT` | `naive_mm` | 385,366 | 2,339.3 | 65,999 (17.1%) | -0.0258 | 0.591 / 0.794 / 0.865 / 0.886 | -6,032 | -210,135 | -216,197 | -0.924 |
| `SOLUSDT` | `inventory_mm` | 264,013 | 1,930.5 | 73,101 (27.7%) | 0.0633 | 0.664 / 0.846 / 0.908 / 0.919 | +12,219 | -178,595 | -166,386 | -0.862 |
| `SOLUSDT` | **`alpha_skew_mm`** | **216,371** | **1,640.5** | 63,672 (29.4%) | **0.0636** | 0.668 / 0.844 / 0.905 / 0.909 | **+10,436** | **-150,310** | **-139,876** | **-0.853** |

### 3.3 Paired Statistical Inference, Fee Tiers & Latency Stress

Paired hourly PnL deltas (`alpha_skew_mm` minus control) evaluated with Newey-West HAC and Politis-Romano stationary bootstrap 95% CIs across both untouched 3-day holdout (`72–73` hours) and full 8-day OOS (`5` dev walk-forward days + `3` holdout days, `193–194` hours):

| Symbol | Comparison | 3-Day Holdout Delta ($) | Holdout Hourly HAC `t` | Holdout 95% Boot CI ($/hr) | 8-Day OOS Delta ($) | 8-Day Hourly HAC `t` |
|---|---|---:|---:|---:|---:|---:|
| `BTCUSDT` | `alpha_skew` vs `naive` | **+$38,332** (-45.8%) | **+9.72** | [+$410, +$662] | **+$136,366** | **+16.23** |
| `BTCUSDT` | `alpha_skew` vs `inventory` | **+$21,691** (-32.4%) | **+11.39** | [+$242, +$365] | **+$73,876** | **+20.33** |
| `ETHUSDT` | `alpha_skew` vs `naive` | **+$38,277** (-35.2%) | **+9.60** | [+$416, +$663] | **+$146,014** | **+15.19** |
| `ETHUSDT` | `alpha_skew` vs `inventory` | **+$13,240** (-15.8%) | **+8.89** | [+$141, +$235] | **+$49,484** | **+15.76** |
| `SOLUSDT` | `alpha_skew` vs `naive` | **+$76,321** (-35.3%) | **+17.06** | [+$937, +$1,164] | **+$227,580** | **+25.39** |
| `SOLUSDT` | `alpha_skew` vs `inventory` | **+$26,510** (-15.9%) | **+16.32** | [+$320, +$416] | **+$81,956** | **+23.76** |

Maker fee sensitivity and latency stress (`alpha_skew_mm`, untouched 3-day holdout):

| Symbol | Latency | Flight Fill % | `-0.2 bps` (VIP9 Rebate) | `0.0 bps` (VIP Maker) | `+0.5 bps` | `+1.0 bps` |
|---|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` | 25 ms | 11.7% | -0.305 bps (-$27.4k) | -0.506 bps (-$45.3k) | -1.006 bps (-$90.1k) | -1.506 bps (-$134.8k) |
| `BTCUSDT` | 100 ms | 19.2% | -0.325 bps (-$25.7k) | -0.525 bps (-$41.5k) | -1.025 bps (-$81.1k) | -1.525 bps (-$120.6k) |
| `ETHUSDT` | 25 ms | 15.5% | -0.673 bps (-$54.4k) | -0.873 bps (-$70.6k) | -1.373 bps (-$111.0k) | -1.873 bps (-$151.4k) |
| `ETHUSDT` | 100 ms | 22.5% | -0.677 bps (-$50.1k) | -0.877 bps (-$64.8k) | -1.377 bps (-$101.8k) | -1.877 bps (-$138.8k) |
| `SOLUSDT` | 25 ms | 29.4% | -0.653 bps (-$107.1k) | -0.853 bps (-$139.9k) | -1.353 bps (-$221.9k) | -1.853 bps (-$303.9k) |
| `SOLUSDT` | 100 ms | 34.6% | -0.687 bps (-$94.3k) | -0.887 bps (-$121.7k) | -1.387 bps (-$190.3k) | -1.887 bps (-$259.0k) |

### 3.4 Microstructure Diagnosis: Why Touch-Quoting Remains Negative Under 1Hz Alpha

Honest diagnosis of Study B highlights two instructive real-market microstructure mechanics that naive backtests conceal:

1. **The Back-of-Queue Priority Paradox:** Comparing `naive_mm` (`AS_1s = 0.427 bps` on BTC, `222k` cancels) against `inventory_mm` (`0.578 bps`, `349k` cancels) and `alpha_skew_mm` (`0.531 bps`, `551k` cancels) reveals a subtle FIFO effect. `naive_mm` leaves orders resting at touch, accumulating queue priority and capturing benign mean-reverting fills alongside toxic sweeps. Frequent inventory/alpha re-quoting forfeits queue priority by sending orders back to the tail of the FIFO queue (`queue_position_scale = 1.0`), reducing benign fills faster than trade-through sweeps. Conditioning on the same skewing architecture (`alpha_skew_mm` vs `inventory_mm`), causal alpha cuts `BTCUSDT` adverse selection at every horizon (`-0.047 bps` at `1s`, `-0.087 bps` at `5s`, `-0.102 bps` at `30s`) and improves net bps/turnover by `+0.102 bps` while avoiding `44%–57%` of `naive_mm`'s toxic fill volume across all three assets.
2. **Quantifying the Physical Breakeven Gap (`0.31–0.67 bps`):** On Binance USD-M perpetuals, a 1-tick half-spread is only `0.008–0.031 bps`, while post-fill 1s adverse selection at touch is `0.43–0.88 bps` (`15–60x` the half-spread). Even with a `-0.20 bps` VIP9 maker rebate, unbuffered touch-quoting updated on a 1-second grid with `25 ms` cancel latency cannot overcome (a) `11.7%–29.4%` cancel-flight pick-off (which jumps to `19.2%–34.6%` at `100 ms` latency), and (b) intra-second toxic flow arriving between `1000 ms` signal updates. Achieving positive realized spread on sub-`0.05 bps` tick venues requires tick-by-tick sub-millisecond alpha updates, colocated cancel latency (`<1 ms`), and multi-level L2 passive quoting deeper than 1 tick when predicted toxicity exceeds `half_spread + rebate`.

---

## 4. Study C: Cross-Asset & Spot-Perp Lead-Lag Attribution

![Study C: Cross-Asset Lead-Lag and Regime Attribution](figures/cross_asset_regime_attribution.png)

### 4.1 Incremental OOS Feature Ablation (`H = 1s`, `L = 25ms`, Untouched Holdout)

| Symbol | Feature Set | OOS $R^2$ | $\Delta R^2$ vs Perp (bps) | Pearson IC | Spearman IC | Hourly MSE Reduction HAC `t` (`p_1`) |
|---|---|---:|---:|---:|---:|---:|
| `BTCUSDT` | `perp_only` | +6.329% | — | 0.2724 | 0.4233 | — |
| `BTCUSDT` | `+spot (25ms)` | **+6.501%** | **+17.2** | **0.2754** | 0.4233 | **+6.35** (`9.1e-9`) |
| `BTCUSDT` | `+spot (50ms)` | +6.467% | +13.8 | 0.2748 | 0.4235 | — |
| `ETHUSDT` | `perp_only` | +5.654% | — | 0.2594 | 0.3713 | — |
| `ETHUSDT` | `+spot (25ms)` | +5.678% | +2.4 | 0.2607 | 0.3709 | — |
| `ETHUSDT` | `+spot +btc (25ms)` | **+5.849%** | **+19.5** | **0.2630** | **0.3723** | **+4.56** (`1.1e-5`) |
| `ETHUSDT` | `+spot +btc (50ms)` | +5.803% | +14.9 | 0.2621 | 0.3722 | — |
| `SOLUSDT` | `perp_only` | +3.593% | — | 0.1914 | 0.2658 | — |
| `SOLUSDT` | `+spot (25ms)` | +3.628% | +3.5 | 0.1933 | 0.2668 | — |
| `SOLUSDT` | `+spot +btc (25ms)` | **+3.734%** | **+14.1** | **0.1958** | **0.2685** | **+3.37** (`6.2e-4`) |
| `SOLUSDT` | `+spot +btc (50ms)` | +3.709% | +11.6 | 0.1952 | 0.2679 | — |

Inside the Study B passive MM replay (`alpha_skew_mm` with full cross-asset alpha vs `perp_only` alpha on untouched holdout), Spot-Perp features deliver a statistically significant `+$542` net PnL improvement on `BTCUSDT` (`HAC t = +2.95`, 95% stationary bootstrap CI `[+$3.7, +$11.8]/hr`), with positive but noisier point estimates on `ETHUSDT` (`+$437`, `t = +1.42`) and `SOLUSDT` (`+$419`, `t = +0.78`).

### 4.2 Intraday UTC Session and Volatility Tercile Breakdown

| Regime Slice | `BTCUSDT` Base $\to$ Full ($\Delta$ IC) | `ETHUSDT` Base $\to$ Full ($\Delta$ IC) | `SOLUSDT` Base $\to$ Full ($\Delta$ IC) | 3-Asset Mean $\Delta$ IC |
|---|---|---|---|---:|
| **Asia (`00:00–08:00` UTC)** | 0.447 $\to$ 0.447 (-0.0002) | 0.375 $\to$ 0.375 (+0.0009) | 0.259 $\to$ 0.261 (+0.0028) | +0.0012 |
| **Europe (`08:00–16:00` UTC)** | 0.398 $\to$ 0.399 (+0.0010) | 0.366 $\to$ 0.368 (+0.0023) | 0.264 $\to$ 0.269 (+0.0045) | **+0.0026** |
| **US (`16:00–24:00` UTC)** | 0.430 $\to$ 0.429 (-0.0005) | 0.377 $\to$ 0.377 (+0.0006) | 0.275 $\to$ 0.276 (+0.0007) | +0.0003 |
| **Low-Vol Tercile** | 0.452 $\to$ 0.452 (-0.0004) | 0.386 $\to$ 0.386 (+0.0002) | 0.302 $\to$ 0.304 (+0.0019) | +0.0006 |
| **Mid-Vol Tercile** | 0.433 $\to$ 0.433 (-0.0000) | 0.384 $\to$ 0.385 (+0.0012) | 0.249 $\to$ 0.252 (+0.0035) | +0.0016 |
| **High-Vol Tercile** | 0.328 $\to$ 0.330 (**+0.0021**) | 0.313 $\to$ 0.316 (**+0.0034**) | 0.179 $\to$ 0.183 (**+0.0040**) | **+0.0032** |

Two clean microstructure regime dynamics stand out: (1) local L1 queue-imbalance predictability is strongest during low-volatility regimes (`0.30–0.45` Spearman IC) when books respect single-tick queue mechanics, and (2) cross-asset Spot and BTC lead-lag information concentrates overwhelmingly during high-volatility repricing shocks (`5.3x` larger $\Delta$ IC than low-vol) and the Europe UTC session.

---

## 5. Systems Architecture: C++17 Integer-Tick Atomic L2 Order-Book Benchmark

![C++17 Integer-Tick Atomic L2 Engine Benchmark](figures/cpp_replay_benchmark.png)

While Binance Vision provides L1 `bookTicker` + `aggTrades` archives, live and full-depth L2 market-making research requires exact atomic snapshot/delta replay with fail-closed sequence validation and multi-level OFI extraction. `cpp/l2_replay.{hpp,cpp}` implements a zero-dependency C++17 engine with flat cache-local `int64_t`-tick ladders, undo-log atomic rollback on crossed books or protocol faults, and a zero-copy CSR batch C ABI wrapped in `src/lob_forge/cpp_book.py`.

Deterministic benchmark (`100,000` events, `depth = 20`, `243,984` level updates, `ofi_levels = 5`, `99,993` applied + `7` injected protocol faults):

| Engine | Throughput (Events/sec) | Latency (ns/event) | Speedup vs Python | Exact Parity |
|---|---:|---:|---:|---|
| Pure Python `AtomicOrderBookReplayer` | 102,204 | 9,784.4 | 1.0x | Reference |
| C++17 Per-Event `ctypes` FFI | 230,346 | 4,341.3 | 2.25x | 0 mismatches (`max_abs_diff = 0.0`) |
| **C++17 Zero-Copy Batch Stream** | **10,282,776** | **97.25** | **100.6x** | **0 mismatches (`max_abs_diff = 0.0`)** |

Depth scaling (`25,000` events/depth): `depth = 5` (`11.47M/s`, `87.2 ns/ev`, **78.7x**), `depth = 20` (`10.64M/s`, `94.0 ns/ev`, **92.3x**), `depth = 50` (`8.55M/s`, `117.0 ns/ev`, **112.9x**), `depth = 100` (`7.25M/s`, `137.9 ns/ev`, **156.3x**).

---

## 6. Limitations & Production Research Roadmap

1. **L1-only historical depth on Binance Vision:** Binance Vision public archives provide L1 `bookTicker` + `aggTrades`, not full L2 snapshot/delta queues. Passive quoting in Study B therefore models top-of-book FIFO queues rather than multi-level resting queues behind touch.
2. **1 Hz signal cadence vs microsecond matching:** Features and alpha signals are computed on a 1-second wall-clock grid, whereas Binance's matching engine updates at sub-millisecond cadence. Migrating the alpha model onto event-driven tick triggers inside the C++17 engine is the direct path to reducing the `12%–29%` cancel-flight pick-off measured in Study B.
3. **Ten-day regime scope:** While `2024-03-21..2024-03-30` spans `401.10M` events across a full weekly cycle plus untouched holdout, longer multi-month L2 archives (e.g., OKX/Bybit incremental L2 supported by `src/lob_forge/l2_ingest.py`) are required before deploying live inventory-carrying strategies across structural market regime shifts.

---

## 7. Reproducibility

```bash
# Full verification gate (C++17 build, repo hygiene, ruff, strict mypy, 0-skip pytest)
make check

# Fast 3-day real-market reproduction (strictly inside development window)
make reproduce-fast

# Full 10-day real-market study (downloads & SHA-256 verifies 90 archives into gitignored data/)
make reproduce
```
