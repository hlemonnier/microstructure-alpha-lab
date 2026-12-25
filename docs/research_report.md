# Microstructure Signal Decay, Online Adaptation, Passive FIFO Frontiers, Real Multi-Level L2 Alpha, and Beta-Neutral Portfolio Market-Making in Crypto Perpetual Futures

**Study ID:** `binance_um_microstructure_2024_phase2`  
**Universe:** `BTCUSDT`, `ETHUSDT`, `SOLUSDT` (Binance USD-M Perpetuals + Binance Spot; Bybit Linear Perpetual 500-Level L2 for `BTCUSDT`, `ETHUSDT`)  
**Data Windows (20 Full 24h UTC Days + 4 Full 24h L2 Days):**
- **Volatile Bull Regime (Mar 2024):** `2024-03-21..2024-03-27` (7d dev) + `2024-03-28..2024-03-30` (3d untouched terminal holdout)
- **Calm Range-Bound Regime (Aug 2023):** `2023-08-03..2023-08-09` (7d dev) + `2023-08-10..2023-08-12` (3d untouched terminal holdout; exact Thu–Wed / Thu–Sat weekday mirror)
- **Real 500-Level L2 Window (Bybit Linear):** `2024-03-25` (train) $\to$ `2024-03-26` (purged cross-day OOS test, strictly inside March development dates)

**Empirical Volume:** **612.00M raw Binance Vision events** (`521.71M` BBO quote ticks, `54.30M` perpetual trades, `35.99M` spot trades across `180` SHA-256-verified ZIP archives, `7.41 GB`, manifest SHA-256 `03d8069703c16e41df238b703e03adbd2082531f28f914d3cb119663e66cc7d5`) plus **281.85M real Bybit 500-level L2 level updates** (`3.46M` atomic snapshot/delta events across `4` SHA-256-verified archives, `1.15 GB`) = **893.85M total raw market events and level updates**.  
**Machine-Readable Results:** [study_summary.json](study_summary.json) | **Pinned Config:** [study.yaml](../configs/study.yaml)

---

## Executive Summary

Short-horizon order-book and trade-flow signals in liquid cryptocurrency perpetuals exhibit substantial statistical predictability, yet routinely fail to generate positive net returns when monetized through naive fixed-horizon liquidity-taking execution. This study investigates both sides of that economic boundary across **seven empirical studies**, **two contrasting market regimes (20 full 24h UTC days: 14 development + 6 untouched holdout)**, and **real 500-level exchange L2 feeds replayed natively in C++17**, under strict prefix causality (`t < d`), purged/embargoed chronological splits, and dependence-aware inference (Newey-West HAC, Politis-Romano stationary bootstrap, Deflated Sharpe Ratio, White's Reality Check, and Benjamini-Hochberg FDR).

Ten empirical findings anchor the study:

1. **Taker profitability collapses below fees in both volatile and calm regimes (Study A).** On the volatile March 2024 holdout (`L = 25 ms`), 1s Ridge OOS $R^2$ reaches `+6.33%` (`BTCUSDT`), `+5.65%` (`ETHUSDT`), and `+3.59%` (`SOLUSDT`), dropping to `+3.59% / +3.54% / +2.99%` in the `2.28x`-calmer August 2023 holdout. At `0.0 bps` fees (`H = 5s`, `L = 25ms`), Ridge and HGB earn `+12.9k` to `+15.2k bps` in March 2024 (`HAC t = +25.6 to +52.4`, `DSR = 1.000`) and `+2.0k` to `+3.3k bps` in August 2023 (`HAC t = +7.5 to +30.5`). Across both regimes combined, Benjamini-Hochberg FDR (`q = 0.05`) rejects **12/12 zero-fee cells** and **0/48 positive-fee cells** (`>= 0.5 bps` one-way).
2. **Strictly causal delayed-release Online RLS beats daily-retrained Batch Ridge on all 6 regime-asset holdouts, with largest gains during high-volatility drift (Study A-RLS).** Releasing labels strictly after `exit_ts_ms <= decision_time_ms` and selecting forgetting half-lives strictly on development data, Online RLS improves volatile March 2024 holdout 1s OOS $R^2$ from `6.79% -> 8.24%` on `BTCUSDT` (`dMSE = +1.561%`, `HAC t = +19.68`), `6.15% -> 7.20%` on `ETHUSDT` (`+1.123%`, `t = +28.18`), and `3.78% -> 3.92%` on `SOLUSDT` (`+0.142%`, `t = +5.83`). In the stationary August 2023 regime, gains naturally compress (`+0.283%` BTC, `+0.629%` ETH, `+0.137%` SOL), demonstrating regime-appropriate adaptation without overfitting calm markets.
3. **Causal alpha skewing cuts passive FIFO MM losses by 35–56% in both regimes, but no back-of-queue market maker breaks even (Study B).** At `25 ms` latency (`queue_position_scale = 1.0`), `alpha_skew_mm` cuts holdout dollar losses vs `naive_mm` by `35%–39%` in March 2024 (`+$36.1k` BTC `t = +10.03`, `+$38.3k` ETH `t = +9.60`, `+$76.3k` SOL `t = +17.06`) and by `53%–56%` in August 2023 (`+$11.0k` BTC `t = +4.02`, `+$9.1k` ETH `t = +3.91`, `+$33.8k` SOL `t = +7.84`), beating `inventory_mm` on all 6 regime-asset holdouts. In calm August 2023, BTC 1s adverse selection is 32% lower than in March (`0.527` vs `0.774 bps`), but net PnL with the `-0.2 bps` VIP9 rebate is still `-0.439 bps/turnover` (`-$6,382` on `$145.4M` turnover).
4. **Event-driven sub-second alpha + queue-preserving hysteresis strictly reduces cancel-flight pick-off and quantifies the passive MM Pareto frontier (Study B2).** Replacing 1Hz signals with strictly causal `50ms`-burst event-driven alpha (`590k–714k` signals/asset over 3 holdout days) improves BTC `0ms` net realized spread (with `-0.2 bps` rebate) from `-0.532` to `-0.493 bps`. Adding `queue_preserve_mm` hysteresis preserves `27.1k–36.0k` front-of-queue quotes at `25ms`, cutting cancel-flight fills from `29.1% -> 19.8%` on BTC, `28.2% -> 19.8%` on ETH, and `29.6% -> 25.9%` on SOL while beating `alpha_skew_mm_event` on 1s realized spread at every tested latency from `1ms` to `100ms` except SOL at `5ms`. On all three assets, volatility-scaled spread widening (`vol_spread_mult = 0.50`) + queue preservation yields non-dominated Pareto improvements (`+0.085` to `+0.111 bps` realized spread, slashing dollar losses by `57%–80%`). The gain is smallest on ultra-tight-tick BTC (`0.014 bps` tick).
5. **Cross-asset Spot-Perp and BTC lead-lag add significant OOS lift in both regimes (Study C).** Under strict `25 ms` cross-feed delay, Spot + BTC features raise 1s OOS $R^2$ by `+17.2 / +19.5 / +14.1 bps` in March 2024 (`HAC t = +6.35 / +4.56 / +3.37`) and `+11.8 / +59.2 / +6.7 bps` in August 2023 (`t = +1.26 / +3.03 / +3.30`), peaking in high-volatility bursts.
6. **Real 500-level exchange L2 depth adds statistically significant OOS lift over L1-only, driven by price-distance-normalized book slope rather than raw L2..L5 level counts (Study D).** Replaying `3,455,112` real Bybit 500-level atomic events (`281,852,244` level updates) directly through our C++17 engine runs at **`17.28M` level updates/sec (`57.9 ns/level`)** with **`0` parity mismatches** vs Python on `2,000` sampled events per archive (`29.5x` real-exchange speedup), `0` sequence gaps, and `0` crossed books. On purged cross-day OOS (`2024-03-25 -> 2024-03-26`, `L = 25 ms`), adding multi-level `L2..L10` features improves 1s OOS $R^2$ by **`+37.59 bps` (`HAC t = +7.25`)** on `BTCUSDT` (`HGB +55.55 bps`, `t = +8.09`) and **`+48.83 bps` (`HAC t = +9.46`)** on `ETHUSDT` (`HGB +37.64 bps`, `t = +5.61`). On tight-tick BTC, unweighted `L2..L5` OFI alone adds noise (`-2.51 bps`), whereas `book_slope_imbalance` and `ofi_l6_l10_1s` deliver the full gain.
7. **Synchronized portfolio beta-aware skewing cuts correlated peak net delta by 60–64% and hourly PnL variance by 26–28% at zero taker cost, outperforming explicit `2 bps` BTC taker hedging (Study E).** Across synchronized `BTCUSDT + ETHUSDT + SOLUSDT` holdout replay with strictly causal dev-estimated betas, `portfolio_beta_skew_mm` cuts peak net BTC-equivalent delta by **`64.3%`** in March 2024 (`$159.0k -> $56.8k`) and **`60.4%`** in August 2023 (`$151.1k -> $59.9k`), reduces max drawdown by **`12.8%`** (`+$34.2k`, `HAC t = +9.17`) and **`10.9%`** (`+$5.1k`, `t = +4.23`), and cuts hourly PnL variance by **`27.5%`** and **`25.7%`** with `$0` hedge cost. Adding thresholded `2 bps`-fee BTC taker hedges (`portfolio_btc_hedge_mm`) reaches a similar `64.3%–64.8%` peak delta compression but incurs `$15,082` (volatile) and `$3,408` (calm) in explicit spread+fee drag, trailing passive beta-skewing (`-$10.0k`, `t = -6.75` volatile; `-$2.5k`, `t = -3.72` calm).
8. **The two-horizon dislocation alpha of Study F cleared the taker fee wall on 6 holdout days and does not hold on 292 days it had never seen.** On the published holdout, `timed_hybrid` earns `+125.86 bps` (`HAC t = +2.88`, `77` trades) at `1.0 bps` taker and `0.0 bps` maker fees, and `13/16` pooled cells survive BH-FDR. A replication whose test was fixed in advance then rolled the same protocol through every other archived day (`2023-05-24..2024-03-20`): the same cell returns **`-2,774 bps`** (`HAC t = -1.16`, `16,145` trades, `160/292` positive days) and `0/16` cells pass. Section 7.3 has the details. Complementarily, the passive MM queue-rebate frontier shows continuous `L = 25 ms` touch MM flips net positive at front-of-queue (`q = 0.00`) on calm BTC (`+0.172 bps` at `-0.2` rebate, BE `-0.028 bps`) and calm ETH (`+0.040 bps`), and just misses on volatile BTC (`-0.014 bps`). Back-of-queue (`q = 1.00`) calm BTC would need a `-0.741 bps` rebate, more than the `-0.5 bps` at the end of the sweep.
9. **Buying SOL after a sharp fall passes one out-of-sample test at retail taker fees (Study G).** The rule buys `SOLUSDT` when its 15-minute return is `-300 bps` or lower and sells 15 minutes later. It was fixed on data up to March 2024 and run once on `2024-04-01..2026-12-23`: `139` trades earn **`+65.5 bps`** each after `5 bps` per side (daily `t = +3.05`), and `+56.0 bps` with a 60-second delay. Three cautions apply: the gains sit on `78` days, one of which holds `21%` of them; the yearly average falls from `+93.6` to `+60.8` to `+39.0 bps`, which chance alone could explain (section 9.4); and the price went as low as `23.7%` below the entry during a trade. No live order has been sent. Section 8 has the details.
10. **Forced selling is not shown to cause that rebound, and no filter for it is validated (Study H).** Over `181,320` falls among the 100 most traded coins of each month, none of six tests written in advance survives Holm's correction: the rebound does not reliably grow with the open interest closed, the volume liquidated or the gap between perpetual and Spot. Binance Spot already returned `+19.2 bps` in 15 minutes (`t = +5.64`) in 2017 to 2019, before the exchange offered leverage. A rule that keeps the falls extending an earlier decline passes its test after March 2024 (`+12.3 bps`, `t = +2.63`), but the gap shrinks to `+3.0` (`t = +0.57`) once BTC's own fall is held fixed. SOL is the third best of the 275 coins with enough falls since April 2024, so its future gain is likely well below that of Study G. Section 9 has the details.

---

## 1. Data Provenance, Multi-Regime Design & Causal Validation Protocol

### 1.1 Multi-Regime Archive Coverage & Integrity

Binance Vision discontinued daily USD-M Futures `bookTicker` archives after `2024-03-30`. To avoid regime overfitting while preventing date-selection bias, the study pre-specified two full 10-day windows sharing the exact **Thu–Wed (7-day dev) + Thu–Sat (3-day untouched holdout)** weekly calendar structure, paired with real public Bybit 500-level L2 archives inside the March development window:

| Dataset / Regime | UTC Dates | Partition | Archives / Size | Raw Volume | Avg Daily 1m RV |
|---|---|---|---|---|---:|
| **Volatile Bull (Binance Vision)** | `2024-03-21..2024-03-30` | 7d dev (`03-21..27`) + 3d holdout (`03-28..30`) | 90 ZIPs (`4.81 GB`) | `401.10M` ticks (`328.36M` Q, `42.91M` PT, `29.83M` ST) | **3.65%** (`5.47 bps` 60s RV) |
| **Calm Range-Bound (Binance Vision)** | `2023-08-03..2023-08-12` | 7d dev (`08-03..09`) + 3d holdout (`08-10..12`) | 90 ZIPs (`2.60 GB`) | `210.90M` ticks (`193.35M` Q, `11.39M` PT, `6.16M` ST) | **1.60%** (`2.17 bps` 60s RV) |
| **Real 500-Level L2 (Bybit Linear)** | `2024-03-25..2024-03-26` | Cross-day purged (`03-25 -> 03-26`) | 4 ZIPs (`1.15 GB`) | `3.46M` atomic events (`281.85M` level updates) | 500/500 median depth |

Per-symbol volatility contrast across the two 10-day Binance Vision regimes confirms a genuine `1.7x–3.3x` regime shift:

| Symbol | Tick / Lot | Vol Mar 2024 1m Daily RV | Calm Aug 2023 1m Daily RV | Vol Ratio | Vol 60s RV / Spread | Calm 60s RV / Spread | 20-Day 1s Rows (Stale) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` | `0.1` / `0.001` | 2.90% | 0.98% | **2.95x** | 4.00 / 0.0162 bps | 1.08 / 0.0343 bps | 1,727,985 (8) |
| `ETHUSDT` | `0.01` / `0.001` | 3.31% | 1.00% | **3.33x** | 4.63 / 0.0302 bps | 1.08 / 0.0545 bps | 1,727,984 (5) |
| `SOLUSDT` | `0.001` / `1.0` | 4.74% | 2.82% | **1.68x** | 7.77 / 0.0604 bps | 4.35 / 0.4250 bps | 1,727,952 (12) |
| **Total / Avg** | — | **3.65%** | **1.60%** | **2.28x** | **5.47 bps** | **2.17 bps** | **5,183,921 (25, 0.0005%)** |

Every single one of the `180` Binance Vision ZIPs (`7,414,229,382` bytes) and `4` Bybit L2 ZIPs (`1,151,238,020` bytes) is SHA-256 verified (`input_archive_sha256` and `study_d_real_l2.pooled_summary.archives` in [study_summary.json](study_summary.json)).

### 1.2 Strictly Causal Pipeline & Leakage Guards

- **Strict Prefix Causality (`t < d`):** All 30 base features (top-of-book imbalance/microprice/ages, 7 rolling-depth-normalized Cont–Kukanov–Stoikov OFI windows `100ms..60s`, 7 signed trade-flow features, gap-guarded returns/RV, interactions) use strictly prior ticks (`t < d`). Cross-asset Spot and BTC feeds enforce an explicit publisher delay (`t < d - delay_ms`, `25ms` and `50ms`).
- **Purging, Embargo & Delayed Label Release:** Chronological walk-forward splits enforce `purge_ms = 60,000` and `embargo_ms = 60,000` (`PurgedWalkForwardCV`), train-only standardization (`FoldStandardizer`), `early_stopping=False` on every HGB model, and **delayed label release (`exit_ts_ms <= decision_time_ms`)** inside `OnlineRLSAlpha` so overlapping forward horizons never leak into online weights.
- **Quarantined Holdouts:** Both 3-day terminal holdouts (`2024-03-28..30` and `2023-08-10..12`) are never inspected during feature design, threshold selection, half-life selection, beta estimation, or MM skew calibration.

---

## 2. Study A: Multi-Regime Signal Decay, Taker Economics & Causal Online RLS

![Study A: Horizon & Latency Decay and Volatility vs Direction AUC](figures/horizon_latency_decay.png)

### 2.1 Horizon & Latency Decay Surface (Untouched Holdouts)

On the primary March 2024 holdout (`2024-03-28..2024-03-30`), L2-regularized Ridge (`alpha = 100.0`) trained on purged development dates (`2024-03-21..27`) across 40 `(latency, horizon)` cells reveals steep sub-second latency decay and an insurmountable taker fee wall:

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
| `ETHUSDT` | 25 ms | 1 s | +5.65% | 0.3713 | +0.3542 | +0.3235 | 0.0300 |
| `ETHUSDT` | 25 ms | 5 s | +2.92% | 0.2255 | +0.5361 | +0.5053 | 0.0300 |
| `SOLUSDT` | 25 ms | 1 s | +3.59% | 0.2658 | +0.4055 | +0.3387 | 0.0627 |
| `SOLUSDT` | 25 ms | 5 s | +1.25% | 0.1367 | +0.5430 | +0.4774 | 0.0627 |

- **Sub-second latency cliff:** Moving from `0 ms` to `250 ms` destroys **79% of `100ms` $R^2$ on BTC** (`4.40% -> 0.94%`), **77% on ETH**, and **82% on SOL**.
- **Exact log-loss decomposition (`L = 25ms`):** On `100ms -> 60s`, conditional direction AUC collapses toward coin-flip (`0.963 -> 0.547` BTC, `0.946 -> 0.540` ETH, `0.827 -> 0.508` SOL), while movement/volatility AUC stays elevated (`0.697 / 0.611 / 0.574`), proving that multi-second predictability is largely volatility clustering rather than directional alpha.

### 2.2 Multi-Regime Taker Backtests (`H = 5s`, `L = 25ms`, Untouched Holdouts)

Using exact multiplicative fee algebra $(1 - c) g_L - 2c$ and $(1 + c) g_S - 2c$ with dev-selected action thresholds and `M = 150` DSR trials per regime:

| Regime | Symbol | 1s $R^2$ / IC | 5s Decile Markout | Ridge `0.0 bps` Net (`HAC t`) | HGB `0.0 bps` Net (`HAC t`) | BH-FDR Positive-Fee Survivors (`>= 0.5 bps`) |
|---|---|---:|---:|---:|---:|---:|
| **Volatile (Mar 2024)** | `BTCUSDT` | +6.33% / 0.4233 | +0.568 bps | +14,925.9 bps (+50.9) | +15,174.0 bps (+52.4) | **0 / 8** |
| **Volatile (Mar 2024)** | `ETHUSDT` | +5.65% / 0.3713 | +0.536 bps | +12,941.4 bps (+37.7) | +13,959.5 bps (+42.0) | **0 / 8** |
| **Volatile (Mar 2024)** | `SOLUSDT` | +3.59% / 0.2658 | +0.543 bps | +13,039.7 bps (+25.6) | +13,956.8 bps (+27.7) | **0 / 8** |
| **Calm (Aug 2023)** | `BTCUSDT` | +3.59% / 0.3239 | +0.251 bps | +3,066.5 bps (+24.4) | +3,309.6 bps (+30.5) | **0 / 8** |
| **Calm (Aug 2023)** | `ETHUSDT` | +3.54% / 0.2794 | +0.253 bps | +2,089.8 bps (+18.0) | +2,802.3 bps (+27.8) | **0 / 8** |
| **Calm (Aug 2023)** | `SOLUSDT` | +2.99% / 0.2489 | +0.518 bps | +1,965.8 bps (+7.5) | +2,444.1 bps (+8.8) | **0 / 8** |

Across **60 total regime-asset-model-fee tests**, Benjamini-Hochberg FDR (`q = 0.05`) rejects **12/12 frictionless zero-fee cells** and **0/48 positive-fee cells**. Expected-edge gating prevents fee bleed by cleanly reverting to the always-flat control once fees exceed peak decile markout (`0.25–0.57 bps`).

### 2.3 Multi-Regime Causal Online RLS vs Daily-Retrained Batch Ridge (`H = 1s`, `L = 25ms`)

![Multi-Regime Robustness & Causal Online RLS Adaptation](figures/multi_regime_rls.png)

To test whether continuous intraday adaptation outperforms daily static refits, `OnlineRLSAlpha` (`src/lob_forge/models.py`) warm-starts on purged prior days and executes rank-1 Sherman-Morrison covariance updates with causal online standardization and a strict release cursor (`exit_ts_ms <= decision_time_ms`). Forgetting half-lives (`30m, 2h, 8h, 24h`) are selected strictly on each regime's development walk-forward MSE before evaluating on the 3-day untouched holdout:

| Regime | Symbol | Daily Batch Ridge $R^2$ / IC | Dev-Selected RLS Half-Life | Online RLS $R^2$ / IC | Holdout $\Delta$MSE (%) | Newey-West HAC `t` |
|---|---|---:|---:|---:|---:|---:|
| **Volatile (Mar 2024)** | `BTCUSDT` | +6.79% / 0.4247 | `8h` (28,800s) | **+8.24%** / 0.4211 | **+1.561%** | **+19.68** |
| **Volatile (Mar 2024)** | `ETHUSDT` | +6.15% / 0.3733 | `24h` (86,400s) | **+7.20%** / 0.3748 | **+1.123%** | **+28.18** |
| **Volatile (Mar 2024)** | `SOLUSDT` | +3.78% / 0.2689 | `24h` (86,400s) | **+3.92%** / 0.2703 | **+0.142%** | **+5.83** |
| **Calm (Aug 2023)** | `BTCUSDT` | +3.85% / 0.3200 | `30m` (1,800s) | **+4.12%** / 0.3032 | +0.283% | +0.36 |
| **Calm (Aug 2023)** | `ETHUSDT` | +4.34% / 0.2784 | `2h` (7,200s) | **+4.94%** / 0.2706 | +0.629% | +1.30 |
| **Calm (Aug 2023)** | `SOLUSDT` | +3.10% / 0.2501 | `24h` (86,400s) | **+3.23%** / 0.2495 | **+0.137%** | **+2.89** |

**Result:** Strictly causal Online RLS beats Daily Batch Ridge on **6/6 regime-asset holdouts**. Importantly, the adaptation edge is concentrated where non-stationarity lives: during volatile March 2024, intraday weight adaptation delivers `3-asset mean +0.99%` MSE reduction at `hl = 8h` (`t = +14.2` mean, peaking at `t = +28.18` on ETH), whereas in the stationary August 2023 regime gains narrow to `+0.30%–0.40%` (`t = +0.6 to +2.0`), confirming genuine regime tracking rather than variance inflation.

---

## 3. Study B & B2: Passive FIFO Market-Making, Event-Driven Alpha & Latency/Pareto Frontiers

![Study B: FIFO Passive Market-Making Adverse Selection and Holdout Net PnL](figures/maker_adverse_selection.png)

### 3.1 Multi-Regime 1Hz Passive FIFO Attribution (`25 ms` Latency, `queue_position_scale = 1.0`)

Replaying every raw `bookTicker` and `aggTrades` event under back-of-queue FIFO physics, arrival post-only enforcement, and `25 ms` cancel-flight pick-off (with hyperparameters calibrated strictly on each regime's final dev day):

| Regime | Symbol | Strategy | Fills | Turnover ($M) | Flight Fill % | AS 1s (bps) | Net PnL `0.0 bps` ($ / bps) | Net PnL `-0.2 bps` Rebate ($ / bps) | `alpha` vs `naive` (`HAC t`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Volatile (Mar 24)** | `BTCUSDT` | `naive_mm` | 206,349 | 1,251.2 | 4.7% | 0.609 | -$92,992 (-0.743) | -$67,969 (-0.543) | — |
| **Volatile (Mar 24)** | `BTCUSDT` | `inventory_mm` | 110,373 | 850.2 | 12.4% | 0.748 | -$68,215 (-0.802) | -$51,210 (-0.602) | — |
| **Volatile (Mar 24)** | `BTCUSDT` | **`alpha_skew_mm`** | 86,129 | 707.0 | 14.7% | 0.774 | **-$56,922 (-0.805)** | **-$42,781 (-0.605)** | **+$36.1k (-39%, t=+10.03)** |
| **Volatile (Mar 24)** | `ETHUSDT` | `naive_mm` | 223,109 | 1,258.4 | 4.0% | 0.756 | -$108,849 (-0.865) | -$83,681 (-0.665) | — |
| **Volatile (Mar 24)** | `ETHUSDT` | **`alpha_skew_mm`** | 100,003 | 808.3 | 15.5% | 0.883 | **-$70,535 (-0.873)** | **-$54,369 (-0.673)** | **+$38.3k (-35%, t=+9.60)** |
| **Volatile (Mar 24)** | `SOLUSDT` | `naive_mm` | 385,353 | 2,339.3 | 17.1% | 0.794 | -$216,219 (-0.924) | -$169,434 (-0.724) | — |
| **Volatile (Mar 24)** | `SOLUSDT` | **`alpha_skew_mm`** | 216,375 | 1,640.5 | 29.4% | 0.844 | **-$139,875 (-0.853)** | **-$107,065 (-0.653)** | **+$76.3k (-35%, t=+17.06)** |
| **Calm (Aug 23)** | `BTCUSDT` | `naive_mm` | 82,912 | 338.5 | 1.6% | 0.360 | -$20,247 (-0.598) | -$13,478 (-0.398) | — |
| **Calm (Aug 23)** | `BTCUSDT` | `inventory_mm` | 32,830 | 189.4 | 8.3% | 0.537 | -$12,616 (-0.666) | -$8,828 (-0.466) | — |
| **Calm (Aug 23)** | `BTCUSDT` | **`alpha_skew_mm`** | 25,238 | 145.4 | 8.7% | **0.527** | **-$9,291 (-0.639)** | **-$6,382 (-0.439)** | **+$11.0k (-54%, t=+4.02)** |
| **Calm (Aug 23)** | `ETHUSDT` | `naive_mm` | 111,270 | 261.8 | 1.4% | 0.390 | -$16,367 (-0.625) | -$11,132 (-0.425) | — |
| **Calm (Aug 23)** | `ETHUSDT` | **`alpha_skew_mm`** | 30,903 | 115.5 | 6.8% | **0.509** | **-$7,278 (-0.630)** | **-$4,968 (-0.430)** | **+$9.1k (-56%, t=+3.91)** |
| **Calm (Aug 23)** | `SOLUSDT` | `naive_mm` | 130,640 | 656.7 | 14.2% | 0.874 | -$63,521 (-0.967) | -$50,387 (-0.767) | — |
| **Calm (Aug 23)** | `SOLUSDT` | **`alpha_skew_mm`** | 52,254 | 343.9 | 27.3% | **0.913** | **-$29,732 (-0.864)** | **-$22,854 (-0.664)** | **+$33.8k (-53%, t=+7.84)** |

`alpha_skew_mm` also beats `inventory_mm` on **all 6 regime-asset holdouts** (`+$11.3k / +$13.3k / +$26.5k` in March 2024, `HAC t = +8.84 to +16.54`; `+$3.3k / +$3.8k / +$16.6k` in August 2023, `HAC t = +2.93 to +7.92`). Calm-regime `BTCUSDT` has 32% lower adverse selection than March (`0.527` vs `0.774 bps`), but it stays `0.439 bps` short of breakeven even with the `-0.2 bps` VIP9 rebate.

### 3.2 Study B2: Event-Driven Alpha, Queue-Preserving Hysteresis & Pareto Frontier

![Study B2: Event-Driven Alpha, Queue-Preserving Hysteresis & Passive MM Pareto Frontier](figures/mm_latency_pareto.png)

To directly attack the three bottlenecks diagnosed in Study B (1Hz clock lag, FIFO queue forfeiture from re-quoting, and `25ms` cancel-flight pick-off), Study B2 fits strictly OOS event-driven alpha weights (`fit_event_driven_alpha_weights`, `50ms` burst cadence, `669.8k` BTC / `590.0k` ETH / `714.2k` SOL holdout signals) on trailing development days (`purge_tail_ms = 60,000`) and evaluates the full `7`-latency curve (`0, 1, 2, 5, 10, 25, 100 ms`) and `27`-configuration `(passive_offset_ticks x vol_spread_mult x queue_preserve_fraction)` Pareto grid across the 3-day March 2024 untouched holdout:

| Symbol | Strategy (`25ms` / `0ms` Holdout) | Net 1s RS w/ `-0.2 bps` (`0ms`) | Net 1s RS w/ `-0.2 bps` (`5ms`) | Net 1s RS w/ `-0.2 bps` (`25ms`) | Net 1s RS w/ `-0.2 bps` (`100ms`) | Cancel-Flight Fill % (`25ms` / `100ms`) | Hysteresis Holds (`25ms`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` | `inventory_mm` | -0.526 bps | -0.527 bps | -0.487 bps | **-0.478 bps** | 9.7% / 10.7% | 0 |
| `BTCUSDT` | `alpha_skew_mm (1Hz)` | -0.532 bps | -0.543 bps | -0.513 bps | -0.514 bps | 16.2% / 24.2% | 0 |
| `BTCUSDT` | `alpha_skew_mm (Event)` | -0.493 bps | -0.527 bps | -0.512 bps | -0.522 bps | 29.1% / 42.6% | 0 |
| `BTCUSDT` | **`queue_preserve_mm` (Event+Hyst)** | **-0.471 bps** | **-0.502 bps** | **-0.486 bps** | -0.494 bps | **19.8% / 29.2%** | **27,150** |
| `ETHUSDT` | `alpha_skew_mm (1Hz)` | -0.643 bps | -0.643 bps | -0.618 bps | -0.626 bps | 16.9% / 24.6% | 0 |
| `ETHUSDT` | `alpha_skew_mm (Event)` | -0.611 bps | -0.632 bps | -0.619 bps | -0.630 bps | 28.2% / 39.1% | 0 |
| `ETHUSDT` | **`queue_preserve_mm` (Event+Hyst)** | **-0.601 bps** | **-0.619 bps** | **-0.606 bps** | **-0.613 bps** | **19.8% / 27.9%** | **27,110** |
| `SOLUSDT` | `alpha_skew_mm (1Hz)` | -0.691 bps | -0.638 bps | -0.615 bps | -0.647 bps | 26.8% / 31.0% | 0 |
| `SOLUSDT` | `alpha_skew_mm (Event)` | **-0.654 bps** | -0.621 bps | -0.614 bps | -0.648 bps | 29.6% / 34.1% | 0 |
| `SOLUSDT` | **`queue_preserve_mm` (Event+Hyst)** | -0.657 bps | **-0.621 bps** | **-0.612 bps** | **-0.645 bps** | **25.9% / 29.0%** | **35,982** |

Selected `25ms` Pareto frontier grid points illustrating queue-preservation dominance and volatility-spread trade-offs (`3-day holdout`):

| Symbol | `(offset, vol_mult, qpf)` | Pareto Opt | Fills | Turnover ($M) | Gross Spread (bps) | AS 1s (bps) | Net 1s RS w/ `-0.2` (bps) | Holdout PnL w/ `-0.2` ($) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` | `(0, 0.0, 0.00)` | No | 89,722 | 799.3 | +0.061 | 0.773 | -0.512 | -$50,434 |
| `BTCUSDT` | **`(0, 0.0, 0.70)`** | **Yes** | 114,957 | 894.3 | +0.048 | **0.720** | -0.472 | -$53,165 |
| `BTCUSDT` | **`(0, 0.5, 0.70)`** | **Yes** | 44,429 | 380.8 | **+0.217** | 0.844 | **-0.427** | **-$21,824** |
| `ETHUSDT` | `(0, 0.0, 0.00)` | No | 113,400 | 975.1 | +0.074 | 0.893 | -0.619 | -$71,159 |
| `ETHUSDT` | **`(0, 0.0, 0.70)`** | **Yes** | 135,722 | 1,034.3 | +0.060 | **0.860** | -0.599 | -$73,723 |
| `ETHUSDT` | **`(0, 0.5, 0.70)`** | **Yes** | 54,254 | 462.8 | **+0.266** | 0.989 | **-0.523** | **-$27,416** |
| `SOLUSDT` | `(0, 0.0, 0.00)` | No | 211,448 | 1,634.4 | +0.001 | 0.815 | -0.614 | -$115,676 |
| `SOLUSDT` | **`(0, 0.0, 0.35)`** | **Yes** | 228,351 | 1,678.4 | -0.001 | **0.811** | -0.612 | -$118,142 |
| `SOLUSDT` | **`(2, 0.5, 0.70)`** | **Yes** | 45,455 | 419.6 | **+0.397** | 1.100 | **-0.503** | **-$22,848** |

**Microstructure insight:** Two sharp empirical mechanics govern the frontier. First, **queue-preserving hysteresis strictly improves both realized spread and turnover at touch** (`qpf = 0.0 -> 0.35 -> 0.70` cuts cancel-flight fills by `5.1–12.5 pp` and drops BTC/ETH adverse selection at every non-zero latency). Second, **volatility-scaled spread widening is Pareto-optimal on all three assets:** on `BTCUSDT` (`3` frontier points), `ETHUSDT` (`4`) and `SOLUSDT` (`11`), `vol_spread_mult = 0.50` widens spreads enough (`+0.22` to `+0.40 bps` gross captured) to beat touch quoting in both realized spread (`+0.085` to `+0.111 bps`) and total dollar loss (`-57%` to `-80%`). The gain is smallest on `BTCUSDT` (`0.014 bps` tick), where quoting one or two ticks behind the touch lowers realized spread again (`-0.466` and `-0.463 bps` against `-0.427 bps`), because per-fill adverse selection rises faster (`0.844 -> 0.920 bps`) than captured spread (`+0.217 -> +0.257 bps`). Even at `L = 0 ms`, high-vol March 2024 L1-only quoting on BTC stops `0.46 bps` short of `-0.2 bps` rebate breakeven, motivating real multi-level L2 signals (Study D).

---

## 4. Study C: Cross-Asset & Spot-Perp Lead-Lag Attribution Across Regimes

![Study C: Cross-Asset Lead-Lag and Regime Attribution](figures/cross_asset_regime_attribution.png)

Under strict `25 ms` (and `50 ms` sensitivity) cross-feed publisher delays, adding Spot trade flow and BTC lead features improves 1s OOS $R^2$ across **both** regimes:

| Regime | Symbol | `perp_only` OOS $R^2$ | Full Cross-Asset (`25ms`) OOS $R^2$ | $\Delta R^2$ vs Perp (bps) | Hourly MSE Reduction HAC `t` (`p_1`) |
|---|---|---:|---:|---:|---:|
| **Volatile (Mar 2024)** | `BTCUSDT` | +6.329% | **+6.501%** (`+spot`) | **+17.2** | **+6.35** (`9.1e-9`) |
| **Volatile (Mar 2024)** | `ETHUSDT` | +5.654% | **+5.849%** (`+spot+btc`) | **+19.5** | **+4.56** (`1.1e-5`) |
| **Volatile (Mar 2024)** | `SOLUSDT` | +3.593% | **+3.734%** (`+spot+btc`) | **+14.1** | **+3.37** (`6.2e-4`) |
| **Calm (Aug 2023)** | `BTCUSDT` | +3.592% | +3.710% (`+spot`) | +11.8 | +1.26 (`1.1e-1`) |
| **Calm (Aug 2023)** | `ETHUSDT` | +3.544% | **+4.136%** (`+spot+btc`) | **+59.2** | **+3.03** (`1.7e-3`) |
| **Calm (Aug 2023)** | `SOLUSDT` | +2.988% | **+3.054%** (`+spot+btc`) | **+6.7** | **+3.30** (`7.5e-4`) |

In both regimes, BTC lead dominates cross-asset attribution for `ETHUSDT` and `SOLUSDT` (reaching `+59.2 bps` $\Delta R^2$ on calm `ETHUSDT` when ETH's own thin quote updates lag BTC repricing), and cross-asset lift concentrates in high-volatility terciles (`+0.0032` mean $\Delta$IC vs `+0.0006` in low-vol during March 2024).

---

## 5. Study D: Real 500-Level Exchange L2 Order-Book Study via C++17 Engine

![Study D: Real 500-Level Exchange L2 Order-Book Study via C++17 Engine](figures/real_l2_multilevel_ofi.png)

### 5.1 Real-Exchange C++17 Replay Telemetry & Exact Parity

Four full 24h deterministic zero-auth Bybit linear perpetual 500-level snapshot+delta archives (`BTCUSDT`, `ETHUSDT` $\times$ `2024-03-25..2024-03-26`, `1,151,238,020` bytes, native exchange `seq`/`u`/`cts`) were streamed directly through `CppOrderBook` (`cpp/libl2_replay`, zero-copy contiguous CSR NumPy batches) with bit-for-bit parity verified against Python `AtomicOrderBookReplayer` on `2,000` real events per archive:

| Metric | `BTCUSDT` (2 Full Days) | `ETHUSDT` (2 Full Days) | Pooled (4 Full Days) |
|---|---:|---:|---:|
| Atomic 500-Level Exchange Events Applied (`Rejected`) | 1,727,934 (`0`) | 1,727,178 (`0`) | **3,455,112 (`0`)** |
| Total Price-Level Updates Replayed | 163,310,506 | 118,541,738 | **281,852,244** |
| C++17 Native Throughput (`Events/s` / `Levels/s`) | 173,249 / 16.37M | 272,539 / 18.71M | **211,826 ev/s / 17.28M lvl/s** |
| C++17 Latency (`us/event` / `ns/level`) | 5.77 / 61.1 | 3.67 / 53.5 | **4.72 us/ev / 57.9 ns/lvl** |
| Real-Exchange C++17 vs Python Parity (`Speedup`) | **PASS, `0.0` diff (`23.5x`)** | **PASS, `0.0` diff (`35.4x`)** | **4/4 PASS, `0.0` diff (`29.5x`)** |
| Snapshot Resets / Seq Gaps / Crossed Books | 5 / 0 / 0 | 5 / 0 / 0 | **10 / 0 / 0** (500/500 median depth) |

### 5.2 Strictly Causal Multi-Level Depth-Band Attribution (`2024-03-25 -> 2024-03-26`, `L = 25 ms`)

Using strict `t < d` book snapshots, 60s purge + 60s embargo between days, train-only `FoldStandardizer`, inner-purged Ridge regularization selection, and `early_stopping=False` HGB verification:

| Symbol | Model | Horizon | `L1` OOS $R^2$ (bps) | `L1+L2..L5` $\Delta R^2$ (`HAC t`) | `L1+L2..L10` OOS $R^2$ (bps) | `L1+L2..L10` $\Delta R^2$ vs L1 (`HAC t`) | Spearman IC (`L1 -> Full`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` | Ridge | 100 ms | 278.73 | -1.57 (-0.92) | **291.20** | **+12.47 bps (+3.40)** | 0.2714 $\to$ 0.2716 |
| `BTCUSDT` | Ridge | 500 ms | 518.85 | -1.29 (-0.57) | **555.65** | **+36.79 bps (+7.30)** | 0.3568 $\to$ 0.3587 |
| `BTCUSDT` | Ridge | 1,000 ms | 555.87 | -2.51 (-1.10) | **593.46** | **+37.59 bps (+7.25)** | 0.3587 $\to$ 0.3622 |
| `BTCUSDT` | HGB | 1,000 ms | 543.10 | — | **598.64** | **+55.55 bps (+8.09)** | 0.3572 $\to$ 0.3654 |
| `BTCUSDT` | Ridge | 5,000 ms | 312.18 | -1.49 (-0.88) | **322.20** | **+10.02 bps (+2.23)** | 0.2389 $\to$ 0.2444 |
| `ETHUSDT` | Ridge | 100 ms | 269.02 | +1.36 (+0.94) | **284.71** | **+15.69 bps (+4.06)** | 0.2358 $\to$ 0.2334 |
| `ETHUSDT` | Ridge | 500 ms | 492.28 | +6.31 (+3.03) | **531.11** | **+38.83 bps (+8.18)** | 0.3092 $\to$ 0.3094 |
| `ETHUSDT` | Ridge | 1,000 ms | 518.02 | +10.61 (+4.51) | **566.85** | **+48.83 bps (+9.46)** | 0.3135 $\to$ 0.3165 |
| `ETHUSDT` | HGB | 1,000 ms | 556.28 | — | **593.93** | **+37.64 bps (+5.61)** | 0.3182 $\to$ 0.3205 |
| `ETHUSDT` | Ridge | 5,000 ms | 241.90 | +6.55 (+3.39) | **269.01** | **+27.11 bps (+5.43)** | 0.1954 $\to$ 0.2038 |

**Key depth-band discovery:** Where incremental L2 information actually lives depends critically on tick density. On `ETHUSDT`, both `L2..L5` (`+6.3` to `+10.6 bps`) and `L6..L10 + book_slope` contribute significant lift. On `BTCUSDT` (tight `$0.10` tick where `L2..L5` spans only `~0.07 bps`), unweighted level-index `L2..L5` OFI alone adds slight out-of-sample noise (`-1.3` to `-2.5 bps`), whereas price-distance-normalized **`book_slope_imbalance`** (standardized coefficient `+0.1301` on BTC, `+0.1667` on ETH — matching or exceeding L1 `top_imbalance`!) combined with `ofi_l6_l10_1s` drives the entire **`+37.59 bps` (`t = +7.25`)** Ridge lift and **`+55.55 bps` (`t = +8.09`)** HGB lift at `H = 1s`.

---

## 6. Study E: Synchronized Multi-Asset Beta-Neutral Portfolio MM & BTC Hedging

![Study E: Synchronized Multi-Asset Beta-Neutral Portfolio MM & BTC-Perp Hedging](figures/portfolio_mm_hedging.png)

When macro crypto impulses strike `BTCUSDT`, `ETHUSDT`, and `SOLUSDT` simultaneously, independent single-asset market makers accumulate correlated directional inventory on the wrong side of the move. Using `src/lob_forge/portfolio_mm.py`, all three assets replay chronologically on a unified `(timestamp_ms, asset_idx)` FIFO event loop under identical `25 ms` latency, `0.0 bps` maker fee, and dev-calibrated `alpha_skew_mm` per-asset configs, with market betas estimated strictly from prior dev days (`cutoff_ts_ms = holdout_start_ts`):

- **Volatile March 2024 causal 1m dev betas:** $\beta_{\text{BTC}} = 1.00$, $\beta_{\text{ETH}} = 1.00$ ($R^2 = 0.765$), $\beta_{\text{SOL}} = 1.19$ ($R^2 = 0.575$).
- **Calm August 2023 causal 1m dev betas:** $\beta_{\text{BTC}} = 1.00$, $\beta_{\text{ETH}} = 0.82$ ($R^2 = 0.665$), $\beta_{\text{SOL}} = 1.67$ ($R^2 = 0.384$).

Untouched 3-day holdout comparison (`max_portfolio_beta_delta = $35k`, BTC hedge band `trigger = $35k -> target = $15k`, `15s` cooldown, `2.0 bps` hedge taker fee + book-walking slippage):

| Regime | Portfolio Mode | Net Flattened PnL ($) | Max Drawdown ($ / Red%) | Peak Net Beta $\Delta$ ($ / Red%) | Mean Net Beta $\Delta$ ($ / Red%) | Hourly PnL Std ($ / VarRed%) | BTC Hedges / Cost ($) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Volatile (Mar 24)** | `isolated_mm` | -$267,332 (-0.847 bps) | $267,332 (base) | $159,047 (base) | $25,682 (base) | $1,696 (base) | 0 / $0 |
| **Volatile (Mar 24)** | **`portfolio_beta_skew_mm`** | **-$233,131 (-0.834 bps)** | **$233,131 (+12.8%)** | **$56,778 (+64.3%)** | $15,892 (+38.1%) | **$1,445 (+27.5%)** | **0 / $0** |
| **Volatile (Mar 24)** | `portfolio_btc_hedge_mm` | -$243,164 (-0.846 bps) | $243,164 (+9.0%) | $56,782 (+64.3%) | **$15,494 (+39.7%)** | $1,540 (+17.5%) | 2,995 / $15,082 |
| **Calm (Aug 23)** | `isolated_mm` | -$46,301 (-0.765 bps) | $46,301 (base) | $151,141 (base) | $23,054 (base) | $605 (base) | 0 / $0 |
| **Calm (Aug 23)** | **`portfolio_beta_skew_mm`** | **-$41,236 (-0.757 bps)** | **$41,236 (+10.9%)** | $59,888 (+60.4%) | $13,341 (+42.1%) | **$521 (+25.7%)** | **0 / $0** |
| **Calm (Aug 23)** | `portfolio_btc_hedge_mm` | -$43,737 (-0.779 bps) | $43,737 (+5.5%) | **$53,152 (+64.8%)** | **$13,241 (+42.6%)** | $567 (+12.2%) | 685 / $3,408 |

**Desk-level takeaway (paired hourly HAC inference):**
1. **`portfolio_beta_skew_mm` strongly dominates `isolated_mm` in BOTH regimes:** `+$34,201` (`HAC t = +9.17`, `p = 1.03e-13`) in March 2024 and `+$5,065` (`HAC t = +4.23`, `p = 6.72e-5`) in August 2023, slashing peak correlated beta delta by **`60.4%–64.3%`**, mean beta delta by **`38.1%–42.1%`**, max drawdown by **`10.9%–12.8%`**, and hourly PnL variance by **`25.7%–27.5%`**—purely through passive cross-asset skewing at **`$0` taker cost**.
2. **Explicit `2 bps` BTC taker hedging is cost-dominated by passive beta skewing:** `portfolio_btc_hedge_mm` still significantly beats `isolated_mm` (`+$24,168`, `t = +9.63` volatile; `+$2,564`, `t = +3.77` calm), but paying `$15,082` across `2,995` taker hedges (`$70.2M` hedge turnover) in March 2024 and `$3,408` across `685` hedges (`$15.9M` turnover) in August 2023 underperforms pure passive `portfolio_beta_skew_mm` (`-$10,033`, `t = -6.75` volatile; `-$2,501`, `t = -3.72` calm). Aggressive hedging should therefore be reserved for tail-risk hard limits (`>= 3x` passive skew caps) or ultra-low-fee VIP taker tiers.

---

## 7. Study F: Two-Horizon Dislocation Alpha, Hybrid FIFO Passive Unwind & Passive MM Profitability Boundary

> Section 7.3 tests this strategy on every other archived day. No cell passes there, so do not read the 6-day results of section 7.1 as an edge.

![Study F: Two-Horizon Dislocation Alpha, Hybrid FIFO Passive Unwind & Passive MM Breakeven Map](figures/dislocation_alpha_hybrid.png)

Study A proved that naive fixed-5s single-venue taker execution hits a hard fee wall (`0/48` positive-fee BH-FDR survivors because top-decile 5s gross markout of `0.25–0.57 bps` lies below `>= 1.0 bps` round-trip fees). Study F tests the direct structural resolution (`src/lob_forge/dislocation_strategy.py`) through a strict three-stage monotonic ablation evaluated at **exact `L = 25 ms` raw `bookTicker` executable prices**, realistic `$10,000` clip size, and full back-of-queue FIFO unwind physics (`queue_position_scale = 1.0`, post-only arrival enforcement, partial fills, `25 ms` cancel-flight handling, and `30s` taker timeout fallback):

1. **Stage 1 (`hysteresis_taker`):** Compact 16-feature `H = 60s` Ridge dislocation model combining strictly causal EWMA Spot-Perp basis deviations (`5m` & `30m` halflives; median spot trade age is `4–16 ms` during `>= 4 bps` spikes, confirming genuine perp leverage sweeps rather than stale quotes), short-horizon exhaustion (`ret_60s_bps`, `tfi_15s`), and strictly `>= 1000 ms`-delayed cross-asset relative-value (`rel_btc_15s`, `rel_btc_60s`), traded with stateful hold-until-reversion hysteresis (`max_hold = 300s`, `cooldown = 5s`).
2. **Stage 2 (`timed_taker`):** Adds Study A's high-$R^2$ `H = 1s` causal microstructure forecast as an anti-falling-knife timing gate (`sign(p_1s) == sign(p_60s)` on entry), preventing premature entry into active liquidation waterfalls.
3. **Stage 3 (`timed_hybrid`):** Retains immediate `L = 25 ms` taker crossing on entry (avoiding Glosten–Milgrom conditional passive-entry adverse selection), then unwinds via a resting back-of-queue post-only FIFO limit order (`0.0 bps` zero-rebate maker baseline and `-0.2 bps` VIP9 maker rebate), slashing round-trip fee drag by ~50%.

Thresholds (`candidate_thresholds = {2.5, 3.0, 3.5, 4.0, 4.5 bps}`) are selected strictly on each regime's purged development walk-forward portfolio HAC `t`-stat at `1.0 bps` taker fee (`dev_thr = 4.5 bps` for Volatile March 2024; `3.0 bps` for Calm August 2023), then frozen for a single evaluation on the **6 untouched holdout days** (`2024-03-28..30` + `2023-08-10..12`, charging `M = 60` DSR trials):

### 7.1 Pooled 6-Day Untouched Holdout Monotonic Ablation (Equal-Weight 3-Asset Portfolio, `L = 25 ms`)

| Strategy Stage | Taker / Maker Fee (bps) | Trades | Passive Exit % | Gross (bps) | **Net (bps)** | Max DD (bps) | Ann. Sharpe | DSR (`M=60`) | **HAC `t` (`p_1`)** | Boot `p_1` | BH-FDR `q` | Pos. Days |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hysteresis_taker` | `0.5 / 0.0` (2c RT) | 89 | 0.0% | +164.05 | **+134.39** | 19.3 | +20.31 | 0.609 | **+2.58** (0.0054) | 0.0095 | **0.0110 ✓** | 5 / 6 |
| `hysteresis_taker` | `1.0 / 0.0` (2c RT) | 89 | 0.0% | +164.05 | **+104.72** | 20.5 | +16.05 | 0.383 | **+2.06** (0.0205) | 0.0220 | **0.0273 ✓** | 5 / 6 |
| `hysteresis_taker` | `2.0 / 0.0` (2c RT) | 89 | 0.0% | +164.05 | +45.39 | 26.8 | +7.00 | 0.076 | +0.92 (0.1806) | 0.1779 | 0.1806 | 4 / 6 |
| `timed_taker` | `0.5 / 0.0` (2c RT) | 77 | 0.0% | +160.26 | **+134.60** | 19.7 | +23.05 | 0.768 | **+3.23** (0.0008) | 0.0015 | **0.0051 ✓** | 6 / 6 |
| `timed_taker` | `1.0 / 0.0` (2c RT) | 77 | 0.0% | +160.26 | **+108.94** | 22.7 | +19.04 | 0.542 | **+2.69** (0.0040) | 0.0040 | **0.0107 ✓** | 6 / 6 |
| `timed_taker` | `2.0 / 0.0` (2c RT) | 77 | 0.0% | +160.26 | +57.61 | 29.2 | +10.24 | 0.149 | +1.46 (0.0738) | 0.0680 | 0.0843 | 5 / 6 |
| `timed_hybrid` | `0.5 / 0.0` (Zero Reb.) | 77 | 93.9% | +153.10 | **+139.48** | 21.9 | +23.00 | 0.758 | **+3.16** (0.0010) | 0.0015 | **0.0051 ✓** | 6 / 6 |
| `timed_hybrid` | `0.5 / -0.2` (VIP9 Reb.) | 77 | 93.9% | +153.10 | **+144.30** | 21.4 | +23.67 | 0.791 | **+3.25** (0.0007) | 0.0010 | **0.0051 ✓** | 6 / 6 |
| `timed_hybrid` | `1.0 / 0.0` (Zero Reb.) | 77 | 93.9% | +153.10 | **+125.86** | 23.6 | +20.93 | 0.646 | **+2.88** (0.0023) | 0.0025 | **0.0072 ✓** | 6 / 6 |
| `timed_hybrid` | `1.0 / -0.2` (VIP9 Reb.) | 77 | 93.9% | +153.10 | **+130.67** | 23.1 | +21.62 | 0.684 | **+2.98** (0.0017) | 0.0020 | **0.0068 ✓** | 6 / 6 |
| `timed_hybrid` | `1.7 / 0.0` (VIP9 Tak.) | 77 | 93.9% | +153.10 | **+106.79** | 25.9 | +17.90 | 0.479 | **+2.47** (0.0073) | 0.0060 | **0.0129 ✓** | 6 / 6 |
| `timed_hybrid` | `2.0 / 0.0` (Full Tak.) | 77 | 93.9% | +153.10 | **+98.62** | 26.9 | +16.56 | 0.409 | **+2.29** (0.0117) | 0.0100 | **0.0171 ✓** | 5 / 6 |
| `timed_hybrid` | `2.0 / -0.2` (Full+Reb.) | 77 | 93.9% | +153.10 | **+103.43** | 26.4 | +17.30 | 0.447 | **+2.39** (0.0090) | 0.0070 | **0.0144 ✓** | 6 / 6 |

- **Per-regime holdouts (`timed_hybrid`, zero maker rebate):**
  - Volatile March 2024: `dev_thr = 4.5 bps`, `55` trades: **`+80.46 bps`** (`HAC t = +2.10`; `BTC +6.5`, `ETH +34.5`, `SOL +200.4`) at `1.0 bps` taker and `+61.13 bps` (`t = +1.58`) at `2.0 bps`.
  - Calm August 2023: `dev_thr = 3.5 bps`, `22` trades: **`+45.39 bps`** (`HAC t = +2.17`; `BTC +0.0`, `ETH +3.3`, `SOL +132.8`) at `1.0 bps` taker and `+37.48 bps` (`t = +1.97`) at `2.0 bps`.
- **Sample power:** `70/77` trades are on `SOLUSDT`, `18/32` single-regime cells survive BH-FDR, and the pooled deflated Sharpe ratio of `timed_hybrid` is at most `0.79`. Section 7.3 shows that six days were too few.

### 7.2 Passive MM Queue-Priority vs. Maker-Rebate Profitability Boundary (`L = 25 ms`, Holdout)

To quantify the exact desk economics required for continuous two-sided passive market-making (Study B/B2) to turn net positive, `run_mm_queue_rebate_frontier` sweeps `queue_position_scale` from `0.00` (colocated front-of-queue priority) to `1.00` (back-of-queue) across maker fees `0.0` to `-0.5 bps`:

| Regime | Symbol | `q = 0.00` BE Fee (Net `-0.2` / `-0.4`) | `q = 0.25` BE Fee (`-0.2` / `-0.4`) | `q = 0.50` BE Fee (`-0.2` / `-0.4`) | `q = 1.00` BE Fee (`-0.2` / `-0.4`) |
|---|---|---:|---:|---:|---:|
| **Calm (Aug 23)** | `BTCUSDT` | **-0.028 bps** (**+0.172** / **+0.372**) | -0.536 bps (-0.336 / -0.136) | -0.659 bps (-0.459 / -0.259) | -0.741 bps (-0.541 / -0.341) |
| **Calm (Aug 23)** | `ETHUSDT` | **-0.160 bps** (**+0.040** / **+0.240**) | -0.623 bps (-0.423 / -0.223) | -0.714 bps (-0.514 / -0.314) | -0.785 bps (-0.585 / -0.385) |
| **Calm (Aug 23)** | `SOLUSDT` | -0.650 bps (-0.450 / -0.250) | -0.790 bps (-0.590 / -0.390) | -0.847 bps (-0.647 / -0.447) | -0.891 bps (-0.691 / -0.491) |
| **Volatile (Mar 24)** | `BTCUSDT` | -0.214 bps (-0.014 / **+0.186**) | -0.675 bps (-0.475 / -0.275) | -0.774 bps (-0.574 / -0.374) | -0.839 bps (-0.639 / -0.439) |
| **Volatile (Mar 24)** | `ETHUSDT` | -0.484 bps (-0.284 / -0.084) | -0.809 bps (-0.609 / -0.409) | -0.880 bps (-0.680 / -0.480) | -0.937 bps (-0.737 / -0.537) |
| **Volatile (Mar 24)** | `SOLUSDT` | -0.775 bps (-0.575 / -0.375) | -0.862 bps (-0.662 / -0.462) | -0.891 bps (-0.691 / -0.491) | -0.915 bps (-0.715 / -0.515) |

**Continuous touch passive MM** therefore needs colocated queue priority and a maker rebate together. At the front of the queue (`q = 0.00`), `BTCUSDT` and `ETHUSDT` turn net positive with a rebate of `0.03` to `0.48 bps`. From `q = 0.25` on, no cell is positive, even with the largest rebate of the sweep (`-0.5 bps`). `SOLUSDT` stays negative in every cell.

### 7.3 Replication on 292 Unused Days

![Study F replication: cumulative net PnL on 292 unused days](figures/study_f_replication.png)

`scripts/replicate_study_f.py` rolls the Study F protocol through the whole Binance `bookTicker` archive: 7 development days, then 3 holdout days, in steps of 3 days (`104` windows). Models, purging, threshold selection, latency, queue and fees are those of section 7.1. The primary cell and test were written down before any new day was evaluated: `timed_hybrid` at `1.0 / 0.0 bps`, one-sided HAC `p < 0.05` on hourly net PnL. The 20 published days are left out of the sample.

| Mode | Taker / Maker Fee (bps) | Trades | Net (bps) | Net per Trade (bps) | HAC `t` | One-sided `p` | Pos. Days |
|---|---|---:|---:|---:|---:|---:|---:|
| `hysteresis_taker` | `0.5 / 0.0` | 18,627 | -375 | -0.06 | -0.16 | 0.564 | 176 / 292 |
| `hysteresis_taker` | `1.0 / 0.0` | 18,627 | -6,584 | -1.06 | -2.38 | 0.991 | 157 / 292 |
| `timed_taker` | `0.5 / 0.0` | 16,526 | +1,645 | +0.30 | +0.78 | 0.216 | 179 / 292 |
| `timed_taker` | `1.0 / 0.0` | 16,526 | -3,864 | -0.70 | -1.61 | 0.946 | 162 / 292 |
| `timed_hybrid` | `0.5 / 0.0` | 16,145 | +90 | +0.02 | +0.04 | 0.484 | 175 / 292 |
| `timed_hybrid` | `1.0 / 0.0` | 16,145 | -2,774 | -0.52 | -1.16 | 0.877 | 160 / 292 |
| `timed_hybrid` | `1.7 / 0.0` | 16,145 | -6,783 | -1.26 | -2.58 | 0.995 | 151 / 292 |
| `timed_hybrid` | `2.0 / 0.0` | 16,145 | -8,502 | -1.58 | -3.11 | 0.999 | 148 / 292 |

- **Result:** the primary test fails, and `0/16` cells pass BH-FDR. 3 of 16 cells have a positive net return, the best with `HAC t = +0.78`.
- **Gross edge:** without fees the primary cell would earn about `0.55 bps` per trade, less than the `1.06 bps` it pays. Net returns by symbol are BTC +985, ETH -1,117, SOL -8,189 bps on 2,093 BTC, 2,075 ETH, 11,977 SOL trades.
- **One crash is a large part of the loss:** `2023-06-10` alone costs `-2,174 bps`. The other `291` days sum to `-600 bps` (daily `t = -0.35`), so there is no significant edge without that day either.
- **By month (primary cell, bps):** `2023-05 -28`, `2023-06 -3,193`, `2023-07 +177`, `2023-08 -909`, `2023-09 -78`, `2023-10 +193`, `2023-11 +115`, `2023-12 -66`, `2024-01 +125`, `2024-02 +654`, `2024-03 +238`.
- **Entry size:** entries assume the full `$10,000` clip fills at the displayed touch. On `2024-03-28` the median SOL ask holds about `$7,700`, so real entries would do worse.

---

## 8. Study G: Buying Sharp SOL Falls

![Study G: cumulative net PnL on SOLUSDT and net bps per trade by coin](figures/rebound_study.png)

Studies A and F pay taker fees on moves of a few basis points. Study G looks at rare moves that are far larger than the fees. It needs only one-minute bars and trades, which Binance Vision still publishes, so it can be tested after the end of the `bookTicker` archives.

### 8.1 Rule and Test

- **Rule:** when a one-minute bar closes with a 15-minute log return of `-300 bps` or lower and no position is open, buy the `SOLUSDT` perpetual and sell it 15 minutes later.
- **Selection:** the highest daily `t` among 35 triggers with a 15-minute hold on `2020-10-01..2024-03-31` (5 look-backs, 4 fixed falls and 3 falls scaled by the volatility of the previous day). The chosen cell has `1,188` trades, `+29.5 bps` net and `t = +5.03`.
- **Test:** `2024-04-01..2026-12-23`, run once, with the rule and the pass criterion written down before any of its archives was downloaded for this study. Pass means a positive mean net return and a one-sided daily `t` above `1.645` over all calendar days.
- **Execution:** the entry starts 1 second after the bar closes and buys `$10,000` along the taker-buy trades that really followed. The exit does the same along taker-sell trades. Fees are `5 bps` per side, and funding is charged when a position spans a funding time (known until `2026-11-30`).

`scripts/run_rebound_study.py` reproduces the selection, the test, the table and the figure from public archives. Results are in [rebound_study.json](rebound_study.json).

| `SOLUSDT`, `2024-04-01..2026-12-23` | Trades | Net per Trade (bps) | Daily `t` |
|---|---:|---:|---:|
| **Main test: 1 s delay, `$10,000`, `5 bps` per side** | **139** | **+65.5** | **+3.05** |
| `$100,000` per trade | 139 | +66.3 | +3.10 |
| 5 s delay | 139 | +59.5 | +2.81 |
| 60 s delay | 139 | +56.0 | +2.76 |
| `1.7 bps` per side | 139 | +72.1 | +3.26 |
| Second trigger: 5-minute fall of `150 bps` | 418 | +16.9 | +2.58 |

- **Result:** the main test passes. `69%` of the trades win, the HAC `t` of daily PnL is `+2.90`, and a bootstrap over days puts the mean between `+30.8` and `+97.7 bps`.
- **Other coins, on bars:** the same rule is positive on BTC (`+65.0 bps`, `29` trades, `t = +1.94`) and ETH (`+34.5 bps`, `112` trades, `t = +2.49`). It is also positive on ten more coins to `2026-11-30`, a check added after the test (`+10.8` to `+37.0 bps`, `t` from `+0.36` to `+2.93`). Crashes hit all coins together, so these are not independent confirmations.

### 8.2 Reasons for Caution

1. **The gains are concentrated.** The `139` trades fall on `78` days. `2024-08-05` alone has `13` trades and `21%` of the total, which drops from `+9,109` to `+4,619 bps` without the five best days. The first trade of each day earns `+36.2 bps` on its own, which is not significant (`t = +1.47`). This check was added after the test.
2. **The gain per trade is shrinking.** It is `+93.6 bps` in 2024 (`38` trades), `+60.8` in 2025 (`74`) and `+39.0` in 2026 (`27`). 2026 is not significant on its own (`t = +0.90`).
3. **The risk inside a trade is large, and no live order was sent.** The lowest price during a trade is `1.1%` below the entry in the median and `23.7%` at worst, so a leveraged position can be liquidated before any rebound. The worst trade loses `1,088 bps` and the largest drawdown is `1,217 bps`. The fills assume that the exchange accepts orders normally during a crash.
4. **One crash can hold dozens of trades.** On `2022-11-09`, during the FTX collapse, the rule buys `43` times. With the same amount in each trade, the day ends down `30%` of that amount after being down `56%` at its lowest point (one-minute bars, `5 bps` per side). This day is in the selection period, so the test figures above do not show it.
5. **Older data does not confirm the rule.** The same rule was run once on the 10 most traded USDT pairs of Binance spot from `2017-09` to `2020-09`, before the SOL perpetual existed. It earns `+6.7 bps` net over `6,971` trades (one-minute bars, `5 bps` per side, daily `t = +1.08`), and `-3.3 bps` at `10 bps` per side.

Points 4 and 5, and the `t` of 2026, come from an audit made after the test and are not part of the script. A rebuild from the written rule, made without reading this code, found the same `139` trades and the same `+65.5 bps`.

Two further points limit what the test shows:

- **Fills are optimistic by a few bps.** On the `73` trades of August 2023 to March 2024, where quotes exist, buying the ask and selling the bid earns `81.5 bps` gross against `86.4 bps` along the trades (median absolute difference `1.1 bps`). That comparison uses a `25 ms` delay and `$1,000` per trade, not the `1 s` and `$10,000` of the main test, and is not part of the script.
- **Small falls do not pay.** On test-period bars, `25` of the 35 triggers are positive after fees, but only `9` have a daily `t` above `1.645`, all on rare, large falls. A 15-minute fall of `100 bps` loses `5.7 bps` per trade over `4,108` trades. This period is now used, so a rule tuned on it needs data after `2026-12-23`.

### 8.3 Paper Trading

`scripts/paper_trade_rebound.py` runs the frozen rule on live prices, on SOLUSDT and the 12 other coins. Every minute it reads the last bars and, on a signal, buys `10,000 USD` on paper by walking the live order book, then sells 15 minutes after the signal the same way. It sends no order and needs no account. Fees are `5 bps` per side and funding is charged.

It measures what the archives cannot show: the real delay, the depth of the book at the moment of the signal and the uptime. Its `report` command lists the signals that the archived bars contain and the live run missed. On the bars of 4 to 6 August 2024 and 10 to 11 October 2025, the program takes the same `129` signals as the study.

The rule is rare. SOLUSDT gave `25` signals from December 2025 to November 2026 and the 13 coins gave `340`, on `76` days. One month of paper trading checks the execution and cannot confirm or reject the gain.

`scripts/modal_paper_trade.py` runs it on Modal in Europe until a fixed end time, because Binance refuses servers in the United States.

---

## 9. Study H: Why Sharp Falls Come Back

![Study H: reversal after 3% moves by sample, by open interest closed and by year](figures/rebound_mechanism.png)

Study G buys a rebound without saying where it comes from. The usual story is forced selling: leveraged longs are liquidated at any price, the price overshoots, and it returns once they are gone. Study H tests that story on every 15-minute move of `300 bps` in the 100 most traded crypto perpetuals of the month before, delisted ones included. Stock, gold and index contracts are left out, as are five contracts with names in Chinese characters.

### 9.1 Design

- **Outcome:** the return from the open after the signal bar to the open 15 minutes later, in bps **before fees**, positive when the move reverses. Spot enters one minute later, which reduces the bid-ask bounce. About `3 bps` of it may remain in the Spot mean †.
- **Samples:** development `2020-10..2024-03`, later `2024-04..2026-11`, and two older ones that played no part in choosing the rules: perpetuals of `2020-02..2020-09` and Binance Spot of `2017-08..2019-06`, before Binance offered margin or perpetuals.
- **Six primary tests** were written down on 2026-12-25, before any outcome was split by the variables they use, with Holm's correction over the six. The later average, SOL's yearly means and the link with BTC's fall were already known. Errors are clustered by calendar day, because coins crash together. One-sided p-values come from a wild cluster bootstrap, except in test 4, which uses the normal approximation.
- **Two rules for which falls come back** were frozen on development falls and then run on the other samples. By then, side checks on liquidations and on single seconds had already split some outcomes after March 2024.

`scripts/run_rebound_mechanism.py` rebuilds the events from public archives and reproduces tests 1, 3, 5 and 6, both rules and the figure. Results are in [rebound_mechanism.json](rebound_mechanism.json). Tests 2 and 4 and the results marked † come from separate analyses that are not in this repository.

### 9.2 Forced Selling Is Not Shown to Be the Cause

| Primary test | Forced selling predicts | Sample | Slope (bps) | `t` |
|---|---|---|---:|---:|
| 1. Open interest closed during the fall, per 1% | Larger rebound | 2021-12 to 2024-03 | `+0.8` | `+0.35` |
| | | 2024-04 to 2026-11 | `+0.3` | `+0.12` |
| 2. Liquidated share of volume, per point, coin-margined † | Larger rebound | 2023-06 to 2024-10 | `0.0` | `0.00` |
| 3. Perpetual falling further than the Spot index, per `10 bps` | Larger rebound | 2020-10 to 2024-03 | `+4.6` | `+2.25` |
| | | 2024-04 to 2026-11 | `-0.5` | `-0.86` |
| 4. Spot rebound after the coin's perpetual is listed, against before † | Larger rebound | 2020 to 2025 | `+4.3` | `+2.31` |
| 5. Rises in which positions close, per 1% of open interest | Larger reversal | 2021-12 to 2024-03 | `-0.0` | `-0.07` |
| | | 2024-04 to 2026-11 | `+0.7` | `+1.10` |
| 6. Change per year in the same coin, at equal size, volatility and BTC move | Fading, if forced sales shrink | 2020-10 to 2026-11 | `-3.9` | `-1.29` |

- **None of the six survives Holm's correction.** Test 3 fails its bootstrap (`p = 0.34`). Test 4 comes closest (one-sided `p = 0.011`, or `0.063` after correction), but the rebound had already grown in the weeks before the listing and does not step up on the day.
- **Falls came back before Binance offered leverage.** Its Spot market of 2017 to 2019 returns `+19.2 bps` (`t = +5.64`, `10,125` falls). US stocks show the same pattern in published work ([Zawadowski et al.](https://arxiv.org/abs/cond-mat/0406696), [Rif and Utz](https://opus.bibliothek.uni-augsburg.de/opus4/files/94257/1-s2.0-S1062976921000922-main.pdf)). Other exchanges already offered leverage on BTC and a few large coins.
- **Falls without a coin-margined liquidation come back as much †.** They return `+44.9 bps`, against `+39.9` for the more liquidated half. The measure is noisy: Binance published only these liquidations, on contracts with about 7% of the volume of the USDT perpetuals, and 57% of such falls in four large coins still show signs of forced closures on the USDT perpetual.
- **One secondary result points the other way †.** Open interest is published every five minutes, so the last snapshot before the signal misses more than half of the closing. Measured at the next snapshot, with the entry after it, the later rebound grows by `+2.7 bps` per 1% closed (`t = +2.66`). It does not grow from one fifth of the falls to the next, and development gives `+1.6` (`t = +0.95`).
- **Coins with a Binance Spot market rebound there too †.** On the same falls the perpetual returns `+23.0 bps` and Spot `+19.7` in development, then `+14.0` and `+11.7` later. The other coins, more than half of the later falls, hardly rebound (`+4.1 bps`, `t = +1.89`), and the index of the exchanges that list them keeps falling by `13.2`. This is why the index over all coins, which is in the JSON, returns `+14.5` in development and `-4.4` later.
- **Forced selling is not ruled out.** The liquidation test cannot exclude an effect of `30 bps`, and open interest stays flat when new longs buy from liquidated ones. A plain shortage of buyers during a rush, with or without leverage, fits the results at least as well.

### 9.3 Which Falls Come Back

The path rule keeps a fall if the price was not already rising in the 45 minutes before it. The ridge rule uses five features: the size of the fall, BTC's 15-minute move, the 45 minutes and the 24 hours before the fall, and volatility. It is the best of 21 candidates in cross-validation. Both were chosen on the development sample, so that column only describes the fit.

| Falls kept minus falls dropped (bps, `t`) | Development | Later | Perps 2020 | Spot 2017-19 | SOL, later |
|---|---:|---:|---:|---:|---:|
| Path rule | `+24.6` (`+3.73`) | `+12.3` (`+2.63`) | `+16.0` (`+0.58`) | `+14.4` (`+2.64`) | `+35.7` (`+0.95`) |
| Path rule, BTC's last hour held fixed | `+13.3` (`+1.88`) | `+3.0` (`+0.57`) | `+27.0` (`+1.90`) | `+18.6` (`+2.63`) | `+39.0` (`+0.75`) |
| Ridge rule | `+30.8` (`+5.27`) | `+11.4` (`+1.96`) | `+18.7` (`+0.62`) | `+5.9` (`+0.93`) | `-14.2` (`-0.33`) |
| Ridge rule, BTC's last hour held fixed | `+21.7` (`+3.56`) | `-0.5` (`-0.07`) | `+42.1` (`+2.69`) | `+9.1` (`+1.45`) | `+4.9` (`+0.10`) |

- **Both rules pass their pre-stated test on the later period (one-sided `p = 0.008` and `0.044`), but neither holds up there.** An independent check found that nearly all of the later gap reflects BTC's own fall over the hour. In the older samples it does not, so something in the path may have mattered then. For the path rule, windows of 30 or 60 minutes instead of 45 give `+1.7` and `+5.4 bps` in the later period †.
- **BTC's fall over the hour does not generalise either †.** That idea came from the check, so it was tested on falls it had not been drawn from: 2020 (`t = -0.32`) and Spot (`t = -0.43`) show nothing.
- **No filter is validated.** Neither rule improves SOL measurably on its `136` later falls, so the rule of Study G is unchanged.

### 9.4 Fading, and What to Expect From SOL

- **The decline of Study G's yearly means can be chance.** Shuffling its trading days gives a slope as steep as that of `93.6`, `60.8`, `39.0` in 13% of cases †. Without `2024-08-05` the means are `66`, `61` and `39` †. At equal size, volatility and BTC move, SOL's rebound changes by `+2.9 bps` a year since October 2020 (`t = +0.61`).
- **Stability is not proven either.** Detecting a halving on SOL would take at least 133 new signal days, or `4.6` years, even if the old mean were known exactly †.
- **Over all coins the average did drop, from `+23.4` to `+8.6 bps` (`t = -2.95`), partly because other coins now fall.** The 111 coins with 30 falls in both periods go from `+27.2` to `+19.8` (`t = -0.98`), and the 13 coins of Study G from `+34.1` to `+38.1`. This comparison was added after the tests.
- **On all coins the later rebound does not cover fees:** `+8.6 bps` against `10 bps` for a round trip at `5 bps` per side.
- **SOL was partly lucky †.** Its later gross mean of `+72.8 bps` is the third highest of the 275 coins with at least 60 falls on 25 days, whose median is `+11`. Shrinking it towards the others gives about `36 bps` gross, or `26 bps` after fees, against `65.5` in Study G.

All these samples are now used, rises, Spot and early perpetuals included. Only data after `2026-12-25` can confirm a filter.

---

## 10. Systems Architecture: C++17 Integer-Tick Atomic L2 Order-Book Benchmark

![C++17 Integer-Tick Atomic L2 Engine Benchmark](figures/cpp_replay_benchmark.png)

`cpp/l2_replay.{hpp,cpp}` implements a zero-dependency C++17 engine using flat cache-local `int64_t`-tick ladders, undo-log atomic rollback on crossed books or sequence faults, and a zero-copy CSR batch C ABI wrapped in `src/lob_forge/cpp_book.py`.

Deterministic synthetic benchmark (`100,000` events, `depth = 20`, `ofi_levels = 5`, `7` injected protocol faults):

| Engine | Throughput (Events/sec) | Latency (ns/event) | Speedup vs Python | Exact Parity |
|---|---:|---:|---:|---|
| Pure Python `AtomicOrderBookReplayer` | 100,704 | 9,930.0 | 1.0x | Reference |
| C++17 Per-Event `ctypes` FFI | 233,442 | 4,283.7 | 2.32x | 0 mismatches (`max_abs_diff = 0.0`) |
| **C++17 Zero-Copy Batch Stream** | **9,519,541** | **105.05** | **94.5x** | **0 mismatches (`max_abs_diff = 0.0`)** |

Depth scaling (`25,000` events/depth): `depth = 5` (`11.63M/s`, `86.0 ns/ev`, **82.4x**), `depth = 20` (`10.74M/s`, `93.1 ns/ev`, **92.4x**), `depth = 50` (`8.39M/s`, `119.2 ns/ev`, **110.3x**), `depth = 100` (`7.95M/s`, `125.8 ns/ev`, **174.0x**). Paired with the real-exchange 500-level Bybit benchmark in Study D (`17.28M` level updates/sec, `0` parity drift), the same C++17 engine powers both microbenchmarks and live-format empirical L2 research.

---

## 11. Limitations & Reproducibility

1. **L1-only historical depth on Binance Vision:** Studies B, B2, E, and F's passive FIFO unwind use Binance Vision L1 `bookTicker` + `aggTrades` queues (top-of-book FIFO depth), whereas Study D establishes multi-level `L2..L10` predictive lift on Bybit 500-level L2 archives. Combining full 500-level L2 queue-position tracking with multi-asset passive MM and dislocation unwinds is a natural next production step.
2. **Study F does not replicate:** the published 6-day holdout clears BH-FDR on `13/16` cells, and the same protocol fails on the `292` other archived days (section 7.3). Studies A to E still rest on 6 or fewer holdout days and have not been replicated in this way.
3. **Sub-millisecond colocation vs `50ms` Python event-alpha cadence:** Study B2 and the Queue-Rebate Frontier show that while event-driven alpha and queue-preserving hysteresis materially reduce cancel-flight pick-off, continuous touch MM on `$0.10`-tick BTC requires colocated front-of-queue priority (`q = 0.00`, BE `-0.028` to `-0.214 bps`). From the back of the queue it would take a maker rebate of `0.74` to `0.84 bps`.
4. **Revision of 2026-12-24:** Results were regenerated from the same archives after three replay corrections: traded volume no longer also counts as queue cancellation in Study F's unwind, repriced fees are booked in the hours where they accrue, and queue position is taken from the first of several quotes sharing a millisecond. Studies A, C and D and calm-regime Study E are unchanged. Study B now selects a lower BTC cancel threshold in March 2024 (`0.2503` instead of `0.3754`), which Study E inherits. Of `494` HAC tests in the summary, one changed sign: in March 2024 BTC market making, adding Spot features to the alpha now underperforms the perp-only alpha (`t = -2.76`, previously `+2.95`). No BH-FDR decision in Study F changed. The `81` Study B hourly Sharpe values at non-zero maker fees (`holdout_fee_sweep`) were then corrected, because each fee change had been spread evenly over the hours instead of booked with the fills. Only Study B was rerun in full for this correction, under a configuration file that now states the calibration values already in use; Studies B2 and E were compared between old and new code on a few hours of real ticks, and the other studies were not rerun.
5. **Study F corrections:** the Study F numbers were regenerated from the same archives after four further fixes. A missing Spot price is no longer read as a basis of zero, the passive unwind no longer counts the trades of its arrival millisecond twice, open positions are marked at every hour, and half-lives are counted in seconds instead of rows. The published primary cell moves from `+125.03` to `+125.86 bps` and the trade count from `92` to `77`. Other studies are unchanged.
6. **Revision of 2026-12-25:** Many BTC bids in the market-making simulator had filled ahead of the queue. Order prices were built as ticks times `0.1`, which at 40% of the BTC prices of August 2023 and 27% of those of March 2024 is one float above the price in the archives, so a trade at our own bid counted as a trade through it. Asks kept their place in the queue. ETH and SOL were not affected, because their rounding error stays below the simulator's tolerance. Studies B, B2 (with the queue-rebate map of section 7.2) and E were rerun in full on the same archives. The ETH and SOL results of Studies B and B2 come out unchanged. The BTC and portfolio results above are new. The other studies do not use this code.
   - BTC market making loses more than published: with the `-0.2 bps` rebate, `alpha_skew_mm` nets `-0.605` instead of `-0.293 bps` in March 2024 and `-0.439` instead of `-0.120 bps` in August 2023. Its gain over `naive_mm` and `inventory_mm` stays significant in both regimes.
   - Three claims are withdrawn: that calm BTC approaches breakeven with the VIP9 rebate, that a maker rebate of `0.34` to `0.40 bps` pays for back-of-queue BTC quoting, and that front-of-queue BTC quoting is profitable at `-0.2 bps` in March 2024. Spread widening, which was not Pareto-optimal on BTC, now is. `naive_mm` now has the best BTC realized spread per fill at every latency, although it still loses more dollars than the alpha strategies.
   - The dev-day calibration of Study B now selects a BTC skew weight of `1.0` instead of `2.0` in both regimes, and in March 2024 a cancel threshold of `0.3754` instead of `0.2503`. Study E inherits both. The Spot features, which had lowered BTC market-making PnL in the revision of 2026-12-24 (`t = -2.76`), raise it again (`t = +2.96`).

```bash
# 1. Full verification gate (C++17 build, repo hygiene, ruff, strict mypy, 0-skip pytest)
make check

# 2. Fast bounded real-market reproduction (strictly inside development windows)
make reproduce-fast

# 3. Full 20-day multi-regime + real 500-level L2 + portfolio MM study
make reproduce
```
