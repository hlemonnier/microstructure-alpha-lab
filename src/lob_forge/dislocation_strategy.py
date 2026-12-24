"""Two-horizon microstructure dislocation alpha and hybrid taker/passive-FIFO execution (Study F).

Economic thesis:
    Single-venue fixed-5s taker strategies fail to clear >= 1.0 bps round-trip fees because
    top-decile 5s gross markout (0.25-0.57 bps) lies below the fee wall (Study A: 0/48).
    Monetizing microstructure alpha net of real positive taker fees requires three structural
    changes evaluated monotonically on identical L = 25 ms raw-tick streams:

    1. Multi-horizon dislocation alpha (H = 60s) + stateful hysteresis:
       Combines strictly causal Spot-Perp leverage dislocation (EWMA-demeaned basis),
       short-horizon liquidity-sweep exhaustion, and cross-asset relative-value (vs. BTC)
       with stateful hold-until-reversion execution that cuts round-trip turnover ~100x.
    2. Sub-second anti-falling-knife timing gate (H = 1s):
       Gates 60s reversion entry on the high-R^2 1s causal microstructure forecast
       (sign(p_1s) == sign(p_60s)), avoiding entry during active liquidation cascades.
    3. Hybrid taker-entry / back-of-queue FIFO passive-maker unwind:
       Guarantees immediate L = 25 ms crossing entry during extreme dislocations (avoiding
       Glosten-Milgrom conditional passive entry adverse selection), then unwinds via a
       resting post-only limit order under realistic back-of-queue FIFO physics ($10k clip,
       partial fills, cancel-in-flight handling, and taker timeout fallback), cutting
       round-trip fee drag by ~50%.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.linear_model import Ridge

from lob_forge.data_pipeline import QuoteTickStream, TradeTickStream
from lob_forge.econometrics import (
    HACResult,
    StationaryBootstrapResult,
    benjamini_hochberg,
    deflated_sharpe_ratio,
    newey_west_hac,
    stationary_bootstrap_ci,
)
from lob_forge.models import CVFold, FoldStandardizer, PurgedWalkForwardCV

ExecutionMode = Literal["hysteresis_taker", "timed_taker", "timed_hybrid"]

FAST_TIMING_FEATURE_COLS: tuple[str, ...] = (
    "spread_bps",
    "top_imbalance",
    "microprice_dev_bps",
    "ofi_100ms",
    "ofi_200ms",
    "ofi_500ms",
    "ofi_1s",
    "ofi_5s",
    "tfi_200ms",
    "tfi_1s",
    "tfi_5s",
    "signed_trade_vol_ratio_1s",
    "ret_1s_bps",
    "ret_5s_bps",
    "spot_ret_1s_bps",
    "spot_tfi_1s",
    "spot_perp_basis_bps",
    "ofi_x_imbalance",
)

SLOW_BASE_FEATURE_COLS: tuple[str, ...] = (
    "spot_perp_basis_bps",
    "ofi_15s",
    "ofi_60s",
    "tfi_5s",
    "tfi_15s",
    "ret_5s_bps",
    "ret_15s_bps",
    "ret_60s_bps",
    "rv_5s_bps",
    "rv_60s_bps",
)

DISLOCATION_DERIVED_COLS: tuple[str, ...] = (
    "basis_dev_5m",
    "basis_z_5m",
    "basis_dev_30m",
    "basis_z_30m",
    "rel_btc_15s",
    "rel_btc_60s",
)

DISLOCATION_FEATURE_COLS: tuple[str, ...] = SLOW_BASE_FEATURE_COLS + DISLOCATION_DERIVED_COLS


@dataclass(frozen=True)
class DislocationConfig:
    """Configuration for two-horizon dislocation forecasting and stateful execution."""

    mode: ExecutionMode = "timed_hybrid"
    enter_threshold_bps: float = 3.5
    exit_threshold_bps: float = 0.0
    timing_gate_bps: float = 0.0
    taker_fee_bps: float = 1.0
    maker_fee_bps: float = 0.0
    latency_ms: int = 25
    cancel_latency_ms: int = 25
    max_hold_s: int = 300
    cooldown_s: int = 5
    max_passive_wait_ms: int = 30_000
    order_notional: float = 10_000.0
    tick_size: float = 0.1
    lot_size: float = 0.001
    queue_position_scale: float = 1.0
    cancel_ahead_fraction: float = 0.5
    fast_ridge_alpha: float = 500.0
    slow_ridge_alpha: float = 10_000.0
    basis_fast_halflife_s: float = 300.0
    basis_slow_halflife_s: float = 1_800.0
    cross_asset_delay_ms: int = 1_000
    cross_asset_max_age_ms: int = 5_000
    # Fill a taker entry only up to this share of the displayed touch; None fills any size. Exits are not capped, and
    # bps metrics stay per unit of filled notional, so the lost capacity shows in the USD totals.
    max_entry_touch_fraction: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("hysteresis_taker", "timed_taker", "timed_hybrid"):
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if self.enter_threshold_bps <= 0.0:
            raise ValueError("enter_threshold_bps must be positive")
        if self.latency_ms < 0 or self.cancel_latency_ms < 0:
            raise ValueError("latency_ms and cancel_latency_ms must be non-negative")
        if self.max_hold_s <= 0 or self.cooldown_s < 0 or self.max_passive_wait_ms < 0:
            raise ValueError("max_hold_s must be positive; cooldown_s and max_passive_wait_ms >= 0")
        if self.order_notional <= 0.0 or self.tick_size <= 0.0 or self.lot_size <= 0.0:
            raise ValueError("order_notional, tick_size, and lot_size must be positive")
        if not (0.0 <= self.queue_position_scale <= 1.0):
            raise ValueError("queue_position_scale must be in [0, 1]")
        if not (0.0 <= self.cancel_ahead_fraction <= 1.0):
            raise ValueError("cancel_ahead_fraction must be in [0, 1]")
        if self.max_entry_touch_fraction is not None and not (0.0 < self.max_entry_touch_fraction <= 1.0):
            raise ValueError("max_entry_touch_fraction must be in (0, 1]")


@dataclass(frozen=True)
class ExecutableQuoteGrid:
    """Exact executable BBO quotes sampled at decision_time_ms + latency_ms."""

    decision_time_ms: NDArray[np.int64]
    bid: NDArray[np.float64]
    ask: NDArray[np.float64]
    bid_qty: NDArray[np.float64]
    ask_qty: NDArray[np.float64]
    valid: NDArray[np.bool_]


@dataclass(frozen=True)
class UnwindExecutionResult:
    """Exact FIFO passive unwind outcome with partial-fill & cancel-flight accounting."""

    passive_filled_qty: float
    taker_filled_qty: float
    passive_notional: float
    taker_notional: float
    flight_filled_qty: float
    exit_ts_ms: int
    vwap_exit_price: float
    passive_fill_fraction: float
    timed_out: bool


@dataclass(frozen=True)
class DislocationTradeRecord:
    """Single closed round-trip trade with exact entry/exit fee & FIFO accounting."""

    session_date: str
    side: int  # +1 long, -1 short
    entry_decision_ms: int
    entry_exec_ms: int
    exit_ts_ms: int
    hold_ms: int
    quantity: float
    entry_price: float
    vwap_exit_price: float
    passive_filled_qty: float
    taker_filled_qty: float
    flight_filled_qty: float
    passive_fill_fraction: float
    entry_notional: float
    exit_notional: float
    passive_exit_notional: float
    taker_exit_notional: float
    gross_pnl_usd: float
    entry_fee_usd: float
    exit_fee_usd: float
    net_pnl_usd: float
    gross_return_bps: float
    net_return_bps: float
    entry_p60_bps: float
    entry_p1_bps: float
    exit_reason: str


@dataclass(frozen=True)
class DislocationBacktestResult:
    """Complete backtest result for one symbol across one or more chronological sessions."""

    symbol: str
    mode: ExecutionMode
    enter_threshold_bps: float
    taker_fee_bps: float
    maker_fee_bps: float
    latency_ms: int
    n_trades: int
    win_rate: float
    profit_factor: float
    mean_hold_s: float
    passive_exit_fraction: float
    flight_fill_fraction: float
    total_gross_bps: float
    total_net_bps: float
    mean_gross_bps: float
    mean_net_bps: float
    total_gross_pnl_usd: float
    total_fees_usd: float
    total_net_pnl_usd: float
    max_drawdown_bps: float
    annualized_sharpe: float
    hourly_hac: HACResult
    hourly_bootstrap: StationaryBootstrapResult
    deflated_sharpe: float
    hourly_epochs: tuple[int, ...]
    hourly_pnl_bps: tuple[float, ...]
    daily_pnl_bps: dict[str, float]
    daily_trade_counts: dict[str, int]
    positive_days: int
    total_days: int
    trades: tuple[DislocationTradeRecord, ...]
    # Hourly change in fee-bearing notional per unit of entry notional, in bps. Net PnL is linear in the fee rates.
    hourly_taker_exposure_bps: tuple[float, ...] = ()
    hourly_maker_exposure_bps: tuple[float, ...] = ()

    def to_dict(self, *, include_trades: bool = False) -> dict[str, object]:
        payload: dict[str, object] = {
            "symbol": self.symbol,
            "mode": self.mode,
            "enter_threshold_bps": float(self.enter_threshold_bps),
            "taker_fee_bps": float(self.taker_fee_bps),
            "maker_fee_bps": float(self.maker_fee_bps),
            "latency_ms": int(self.latency_ms),
            "n_trades": int(self.n_trades),
            "win_rate": float(self.win_rate),
            "profit_factor": float(self.profit_factor),
            "mean_hold_s": float(self.mean_hold_s),
            "passive_exit_fraction": float(self.passive_exit_fraction),
            "flight_fill_fraction": float(self.flight_fill_fraction),
            "total_gross_bps": float(self.total_gross_bps),
            "total_net_bps": float(self.total_net_bps),
            "mean_gross_bps": float(self.mean_gross_bps),
            "mean_net_bps": float(self.mean_net_bps),
            "total_gross_pnl_usd": float(self.total_gross_pnl_usd),
            "total_fees_usd": float(self.total_fees_usd),
            "total_net_pnl_usd": float(self.total_net_pnl_usd),
            "max_drawdown_bps": float(self.max_drawdown_bps),
            "annualized_sharpe": float(self.annualized_sharpe),
            "hourly_hac": {
                "mean_bps": float(self.hourly_hac.mean),
                "se_bps": float(self.hourly_hac.se),
                "t_stat": float(self.hourly_hac.t_stat),
                "p_one_sided": float(self.hourly_hac.p_one_sided),
                "p_two_sided": float(self.hourly_hac.p_two_sided),
                "lags": int(self.hourly_hac.lags),
                "n_obs": int(self.hourly_hac.n_obs),
            },
            "hourly_bootstrap": {
                "mean_bps": float(self.hourly_bootstrap.mean),
                "ci_low_bps": float(self.hourly_bootstrap.mean_ci_low),
                "ci_high_bps": float(self.hourly_bootstrap.mean_ci_high),
                "p_one_sided": float(self.hourly_bootstrap.p_one_sided),
                "samples": int(self.hourly_bootstrap.samples),
            },
            "deflated_sharpe": float(self.deflated_sharpe),
            "daily_pnl_bps": {k: float(v) for k, v in self.daily_pnl_bps.items()},
            "daily_trade_counts": {k: int(v) for k, v in self.daily_trade_counts.items()},
            "positive_days": int(self.positive_days),
            "total_days": int(self.total_days),
        }
        if include_trades:
            payload["trades"] = [
                {
                    "session_date": tr.session_date,
                    "side": tr.side,
                    "entry_decision_ms": tr.entry_decision_ms,
                    "exit_ts_ms": tr.exit_ts_ms,
                    "hold_ms": tr.hold_ms,
                    "gross_return_bps": tr.gross_return_bps,
                    "net_return_bps": tr.net_return_bps,
                    "passive_fill_fraction": tr.passive_fill_fraction,
                    "exit_reason": tr.exit_reason,
                }
                for tr in self.trades
            ]
        return payload


@dataclass(frozen=True)
class DislocationPortfolioResult:
    """UTC-hour-aligned equal-weight multi-asset portfolio summary."""

    mode: ExecutionMode
    enter_threshold_bps: float
    taker_fee_bps: float
    maker_fee_bps: float
    latency_ms: int
    symbols: tuple[str, ...]
    total_trades: int
    mean_passive_exit_fraction: float
    portfolio_gross_bps: float
    portfolio_net_bps: float
    max_drawdown_bps: float
    annualized_sharpe: float
    hourly_hac: HACResult
    hourly_bootstrap: StationaryBootstrapResult
    deflated_sharpe: float
    hourly_epochs: tuple[int, ...]
    hourly_pnl_bps: tuple[float, ...]
    daily_pnl_bps: dict[str, float]
    positive_days: int
    total_days: int
    per_symbol: dict[str, DislocationBacktestResult]

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "enter_threshold_bps": float(self.enter_threshold_bps),
            "taker_fee_bps": float(self.taker_fee_bps),
            "maker_fee_bps": float(self.maker_fee_bps),
            "latency_ms": int(self.latency_ms),
            "symbols": list(self.symbols),
            "total_trades": int(self.total_trades),
            "mean_passive_exit_fraction": float(self.mean_passive_exit_fraction),
            "portfolio_gross_bps": float(self.portfolio_gross_bps),
            "portfolio_net_bps": float(self.portfolio_net_bps),
            "max_drawdown_bps": float(self.max_drawdown_bps),
            "annualized_sharpe": float(self.annualized_sharpe),
            "hourly_hac": {
                "mean_bps": float(self.hourly_hac.mean),
                "se_bps": float(self.hourly_hac.se),
                "t_stat": float(self.hourly_hac.t_stat),
                "p_one_sided": float(self.hourly_hac.p_one_sided),
                "p_two_sided": float(self.hourly_hac.p_two_sided),
                "lags": int(self.hourly_hac.lags),
                "n_obs": int(self.hourly_hac.n_obs),
            },
            "hourly_bootstrap": {
                "mean_bps": float(self.hourly_bootstrap.mean),
                "ci_low_bps": float(self.hourly_bootstrap.mean_ci_low),
                "ci_high_bps": float(self.hourly_bootstrap.mean_ci_high),
                "p_one_sided": float(self.hourly_bootstrap.p_one_sided),
                "samples": int(self.hourly_bootstrap.samples),
            },
            "deflated_sharpe": float(self.deflated_sharpe),
            "hourly_epochs": list(self.hourly_epochs),
            "hourly_pnl_bps": [float(v) for v in self.hourly_pnl_bps],
            "daily_pnl_bps": {k: float(v) for k, v in self.daily_pnl_bps.items()},
            "positive_days": int(self.positive_days),
            "total_days": int(self.total_days),
            "per_symbol": {sym: res.to_dict() for sym, res in self.per_symbol.items()},
        }


@dataclass(frozen=True)
class FittedDualHorizonModel:
    """Fitted strictly causal two-horizon Ridge forecaster (1s timing + 60s dislocation)."""

    fast_standardizer: FoldStandardizer
    fast_coef: NDArray[np.float64]
    fast_intercept: float
    slow_standardizer: FoldStandardizer
    slow_coef: NDArray[np.float64]
    slow_intercept: float
    fast_feature_names: tuple[str, ...]
    slow_feature_names: tuple[str, ...]
    n_train_fast: int
    n_train_slow: int

    def predict(
        self,
        x_fast: NDArray[np.float64],
        x_slow: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        zf = self.fast_standardizer.transform(x_fast)
        zs = self.slow_standardizer.transform(x_slow)
        p1 = np.asarray(zf @ self.fast_coef + self.fast_intercept, dtype=np.float64)
        p60 = np.asarray(zs @ self.slow_coef + self.slow_intercept, dtype=np.float64)
        return p1, p60


def causal_ewma_deviation_zscore(
    values: NDArray[np.float64],
    *,
    halflife_steps: float,
    min_std: float = 0.25,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute strictly causal EWMA deviation and z-score (uses only prior t' < t for mean/var)."""
    if halflife_steps <= 0.0:
        raise ValueError("halflife_steps must be positive")
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    dev = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    if n == 0:
        return dev, z

    alpha = 1.0 - math.exp(-math.log(2.0) / float(halflife_steps))
    mu = float(arr[0]) if math.isfinite(float(arr[0])) else 0.0
    var = 1.0
    initialized = math.isfinite(float(arr[0]))
    for i in range(n):
        v = float(arr[i])
        if math.isfinite(v):
            if not initialized:
                mu = v
                var = 1.0
                initialized = True
                dev[i] = 0.0
                z[i] = 0.0
            else:
                d = v - mu
                dev[i] = d
                z[i] = d / max(math.sqrt(var), min_std)
                mu = (1.0 - alpha) * mu + alpha * v
                var = (1.0 - alpha) * var + alpha * (d * d)
    return dev, z


def align_peer_feature_strictly_causal(
    target_ts_ms: NDArray[np.int64],
    peer_ts_ms: NDArray[np.int64],
    peer_values: NDArray[np.float64],
    *,
    delay_ms: int = 1_000,
    max_age_ms: int = 5_000,
) -> NDArray[np.float64]:
    """Align peer feature strictly causally: uses latest peer timestamp <= target_ts - delay_ms."""
    if delay_ms <= 0:
        raise ValueError("delay_ms must be strictly positive for cross-asset causality")
    t_arr = np.asarray(target_ts_ms, dtype=np.int64)
    p_ts = np.asarray(peer_ts_ms, dtype=np.int64)
    p_val = np.asarray(peer_values, dtype=np.float64)
    n = int(t_arr.shape[0])
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or p_ts.shape[0] == 0:
        return out

    cutoff = t_arr - int(delay_ms)
    idx = np.searchsorted(p_ts, cutoff, side="right") - 1
    has_obs = idx >= 0
    safe_idx = np.maximum(idx, 0)
    age = cutoff - p_ts[safe_idx]
    fresh = has_obs & (age <= int(max_age_ms)) & np.isfinite(p_val[safe_idx])
    out[fresh] = p_val[safe_idx[fresh]]
    return out


def build_dislocation_feature_matrices(
    df: pl.DataFrame,
    *,
    btc_reference_df: pl.DataFrame | None = None,
    basis_fast_halflife_s: float = 300.0,
    basis_slow_halflife_s: float = 1_800.0,
    cross_asset_delay_ms: int = 1_000,
    cross_asset_max_age_ms: int = 5_000,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build strictly causal (X_fast, X_slow) feature matrices aligned to df rows."""
    for col in (*FAST_TIMING_FEATURE_COLS, *SLOW_BASE_FEATURE_COLS, "decision_time_ms"):
        if col not in df.columns:
            raise ValueError(f"Required column {col!r} missing from DataFrame")

    ts = df["decision_time_ms"].to_numpy().astype(np.int64)
    basis = df["spot_perp_basis_bps"].to_numpy().astype(np.float64)
    step_s = max(float(np.median(np.diff(ts))) / 1_000.0, 1e-3) if ts.size > 1 else 1.0
    b_dev_5m, b_z_5m = causal_ewma_deviation_zscore(basis, halflife_steps=basis_fast_halflife_s / step_s)
    b_dev_30m, b_z_30m = causal_ewma_deviation_zscore(basis, halflife_steps=basis_slow_halflife_s / step_s)

    ret_15 = df["ret_15s_bps"].to_numpy().astype(np.float64)
    ret_60 = df["ret_60s_bps"].to_numpy().astype(np.float64)

    if btc_reference_df is not None:
        btc_ts = btc_reference_df["decision_time_ms"].to_numpy().astype(np.int64)
        btc_r15 = btc_reference_df["ret_15s_bps"].to_numpy().astype(np.float64)
        btc_r60 = btc_reference_df["ret_60s_bps"].to_numpy().astype(np.float64)
        aligned_btc_r15 = align_peer_feature_strictly_causal(
            ts, btc_ts, btc_r15, delay_ms=cross_asset_delay_ms, max_age_ms=cross_asset_max_age_ms
        )
        aligned_btc_r60 = align_peer_feature_strictly_causal(
            ts, btc_ts, btc_r60, delay_ms=cross_asset_delay_ms, max_age_ms=cross_asset_max_age_ms
        )
        rel_btc_15 = np.where(np.isfinite(ret_15), ret_15 - aligned_btc_r15, 0.0)
        rel_btc_60 = np.where(np.isfinite(ret_60), ret_60 - aligned_btc_r60, 0.0)
    else:
        rel_btc_15 = np.zeros_like(ret_15)
        rel_btc_60 = np.zeros_like(ret_60)

    x_fast = np.nan_to_num(
        np.column_stack([df[c].to_numpy().astype(np.float64) for c in FAST_TIMING_FEATURE_COLS]),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    x_slow = np.nan_to_num(
        np.column_stack(
            [df[c].to_numpy().astype(np.float64) for c in SLOW_BASE_FEATURE_COLS]
            + [b_dev_5m, b_z_5m, b_dev_30m, b_z_30m, rel_btc_15, rel_btc_60]
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    # Without a recent spot trade the basis is unknown, not zero: leave it to the scaler's training mean.
    no_basis = ~np.isfinite(basis)
    x_fast[no_basis, FAST_TIMING_FEATURE_COLS.index("spot_perp_basis_bps")] = np.nan
    x_slow[no_basis, DISLOCATION_FEATURE_COLS.index("spot_perp_basis_bps")] = np.nan
    return x_fast, x_slow


def fit_dual_horizon_model(
    x_fast_train: NDArray[np.float64],
    y_fast_train: NDArray[np.float64],
    x_slow_train: NDArray[np.float64],
    y_slow_train: NDArray[np.float64],
    *,
    fast_ridge_alpha: float = 500.0,
    slow_ridge_alpha: float = 10_000.0,
) -> FittedDualHorizonModel:
    """Fit separate train-only standardized Ridge models for 1s timing and 60s dislocation."""
    vf = np.isfinite(y_fast_train)
    vs = np.isfinite(y_slow_train)
    if int(np.sum(vf)) < 20 or int(np.sum(vs)) < 20:
        raise ValueError("Insufficient finite training observations for dual-horizon fit")

    std_f = FoldStandardizer.fit(x_fast_train[vf])
    reg_f = Ridge(alpha=float(fast_ridge_alpha), fit_intercept=True)
    reg_f.fit(std_f.transform(x_fast_train[vf]), y_fast_train[vf])

    std_s = FoldStandardizer.fit(x_slow_train[vs])
    reg_s = Ridge(alpha=float(slow_ridge_alpha), fit_intercept=True)
    reg_s.fit(std_s.transform(x_slow_train[vs]), y_slow_train[vs])

    return FittedDualHorizonModel(
        fast_standardizer=std_f,
        fast_coef=np.asarray(reg_f.coef_, dtype=np.float64).ravel(),
        fast_intercept=float(reg_f.intercept_),
        slow_standardizer=std_s,
        slow_coef=np.asarray(reg_s.coef_, dtype=np.float64).ravel(),
        slow_intercept=float(reg_s.intercept_),
        fast_feature_names=FAST_TIMING_FEATURE_COLS,
        slow_feature_names=DISLOCATION_FEATURE_COLS,
        n_train_fast=int(np.sum(vf)),
        n_train_slow=int(np.sum(vs)),
    )


def generate_walkforward_dual_predictions(
    x_fast: NDArray[np.float64],
    y_fast: NDArray[np.float64],
    x_slow: NDArray[np.float64],
    y_slow: NDArray[np.float64],
    folds: Sequence[CVFold],
    *,
    fast_ridge_alpha: float = 500.0,
    slow_ridge_alpha: float = 10_000.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Produce strictly out-of-fold dual-horizon predictions across purged chronological folds."""
    n = int(x_fast.shape[0])
    p1 = np.full(n, np.nan, dtype=np.float64)
    p60 = np.full(n, np.nan, dtype=np.float64)
    for fold in folds:
        tr = fold.train_idx
        te = fold.test_idx
        if len(tr) < 20 or len(te) == 0:
            continue
        model = fit_dual_horizon_model(
            x_fast[tr],
            y_fast[tr],
            x_slow[tr],
            y_slow[tr],
            fast_ridge_alpha=fast_ridge_alpha,
            slow_ridge_alpha=slow_ridge_alpha,
        )
        f_pred, s_pred = model.predict(x_fast[te], x_slow[te])
        p1[te] = f_pred
        p60[te] = s_pred
    return p1, p60


def extract_executable_quotes_at_latency(
    decision_time_ms: NDArray[np.int64],
    quotes: QuoteTickStream,
    *,
    latency_ms: int = 25,
    max_quote_age_ms: int = 5_000,
) -> ExecutableQuoteGrid:
    """Sample exact resting BBO at decision_time_ms + latency_ms (latest quote <= t + L)."""
    if latency_ms < 0:
        raise ValueError("latency_ms must be non-negative")
    d_ts = np.asarray(decision_time_ms, dtype=np.int64)
    exec_ts = d_ts + int(latency_ms)
    n = int(d_ts.shape[0])
    if n == 0 or len(quotes.ts_ms) == 0:
        empty_f = np.full(n, np.nan, dtype=np.float64)
        return ExecutableQuoteGrid(
            decision_time_ms=d_ts,
            bid=empty_f.copy(),
            ask=empty_f.copy(),
            bid_qty=empty_f.copy(),
            ask_qty=empty_f.copy(),
            valid=np.zeros(n, dtype=np.bool_),
        )

    idx = np.searchsorted(quotes.ts_ms, exec_ts, side="right") - 1
    has_q = idx >= 0
    safe_idx = np.maximum(idx, 0)
    age = exec_ts - quotes.ts_ms[safe_idx]
    b = quotes.bid[safe_idx]
    a = quotes.ask[safe_idx]
    bq = quotes.bid_qty[safe_idx]
    aq = quotes.ask_qty[safe_idx]
    valid = (
        has_q
        & (age <= int(max_quote_age_ms))
        & np.isfinite(b)
        & np.isfinite(a)
        & (b > 0.0)
        & (a > b)
    )
    return ExecutableQuoteGrid(
        decision_time_ms=d_ts,
        bid=np.where(valid, b, np.nan),
        ask=np.where(valid, a, np.nan),
        bid_qty=np.where(valid, bq, np.nan),
        ask_qty=np.where(valid, aq, np.nan),
        valid=valid,
    )


def execute_fifo_passive_unwind(
    quotes: QuoteTickStream,
    trades: TradeTickStream,
    *,
    start_ts_ms: int,
    max_end_ts_ms: int,
    side_to_close: int,
    quantity: float,
    order_latency_ms: int = 25,
    cancel_latency_ms: int = 25,
    queue_position_scale: float = 1.0,
    cancel_ahead_fraction: float = 0.5,
) -> UnwindExecutionResult:
    """Simulate a realistic back-of-queue post-only FIFO passive unwind with taker timeout.

    Physics:
    - Order submitted at start_ts_ms arrives at arrive_ts = start_ts_ms + order_latency_ms.
    - Post-only enforcement at arrival: resting limit price is placed strictly at the passive
      touch observed upon arrival (cur_ask for unwinding a LONG; cur_bid for unwinding a SHORT),
      never crossing the spread for an artificial passive fill.
    - Initial queue ahead equals `queue_position_scale * resting_touch_qty` at arrival.
    - Same-price trades deplete queue ahead first, then fill our order (partial fills tracked
      exactly); trade-through and price-through quote updates fill remaining quantity at our
      resting limit price; same-price top-depth decreases beyond the traded volume shrink queue
      ahead multiplicatively by `cancel_ahead_fraction * drop_fraction`.
    - If unfilled quantity remains at `max_end_ts_ms`, a cancel is dispatched and takes
      `cancel_latency_ms` to reach the exchange; fills during `[max_end_ts_ms, cancel_ack_ts]`
      are accounted as cancel-in-flight passive fills, and any remaining quantity flattens via
      taker crossing at `cancel_ack_ts`.
    """
    if side_to_close not in (1, -1):
        raise ValueError("side_to_close must be +1 (close long) or -1 (close short)")
    if quantity <= 0.0:
        raise ValueError("quantity must be positive")

    n_q = int(len(quotes.ts_ms))
    n_t = int(len(trades.ts_ms))
    if n_q == 0:
        raise ValueError("quotes stream must be non-empty")

    arrive_ts = int(start_ts_ms) + int(order_latency_ms)
    cancel_send_ts = max(int(max_end_ts_ms), arrive_ts)
    cancel_ack_ts = cancel_send_ts + int(cancel_latency_ms)

    qi = int(np.searchsorted(quotes.ts_ms, arrive_ts, side="right") - 1)
    if qi < 0:
        qi = 0
    cur_bid = float(quotes.bid[qi])
    cur_ask = float(quotes.ask[qi])
    cur_bq = float(quotes.bid_qty[qi])
    cur_aq = float(quotes.ask_qty[qi])

    # Strict post-only placement at passive touch observed at arrival
    if side_to_close == 1:
        limit_px = cur_ask
        q_ahead = cur_aq * float(queue_position_scale)
    else:
        limit_px = cur_bid
        q_ahead = cur_bq * float(queue_position_scale)

    rem_qty = float(quantity)
    passive_filled = 0.0
    passive_notional = 0.0
    flight_filled = 0.0
    last_fill_ts = arrive_ts
    traded_at_limit = 0.0  # Volume printed at our price since the last quote; not a cancellation.

    qi_next = qi + 1
    # Trades precede the quote of the same millisecond, so a queue read from that quote already reflects them.
    ti = int(np.searchsorted(trades.ts_ms, arrive_ts, side="right" if quotes.ts_ms[qi] == arrive_ts else "left"))
    inf_ts = 1 << 62

    while rem_qty > 1e-12:
        tq = int(quotes.ts_ms[qi_next]) if qi_next < n_q else inf_ts
        tt = int(trades.ts_ms[ti]) if ti < n_t else inf_ts
        ev_ts = tq if tq < tt else tt
        if ev_ts > cancel_ack_ts or ev_ts >= inf_ts:
            break

        in_cancel_flight = ev_ts > cancel_send_ts

        if tt <= tq:
            px = float(trades.price[ti])
            qty = float(trades.qty[ti])
            is_sell = bool(trades.is_sell[ti])
            ti += 1

            fill = 0.0
            if side_to_close == 1 and (not is_sell):
                if px > limit_px + 1e-12:
                    fill = rem_qty
                    q_ahead = 0.0
                elif abs(px - limit_px) <= 1e-9:
                    traded_at_limit += qty
                    if qty > q_ahead:
                        fill = min(rem_qty, qty - q_ahead)
                        q_ahead = 0.0
                    else:
                        q_ahead -= qty
            elif side_to_close == -1 and is_sell:
                if px < limit_px - 1e-12:
                    fill = rem_qty
                    q_ahead = 0.0
                elif abs(px - limit_px) <= 1e-9:
                    traded_at_limit += qty
                    if qty > q_ahead:
                        fill = min(rem_qty, qty - q_ahead)
                        q_ahead = 0.0
                    else:
                        q_ahead -= qty

            if fill > 0.0:
                passive_filled += fill
                passive_notional += fill * limit_px
                if in_cancel_flight:
                    flight_filled += fill
                rem_qty -= fill
                last_fill_ts = ev_ts
        else:
            nb = float(quotes.bid[qi_next])
            na = float(quotes.ask[qi_next])
            nbq = float(quotes.bid_qty[qi_next])
            naq = float(quotes.ask_qty[qi_next])
            qi_next += 1

            if side_to_close == 1:
                if nb >= limit_px - 1e-12:
                    fill = rem_qty
                    passive_filled += fill
                    passive_notional += fill * limit_px
                    if in_cancel_flight:
                        flight_filled += fill
                    rem_qty = 0.0
                    last_fill_ts = ev_ts
                elif (
                    abs(na - cur_ask) <= 1e-9
                    and abs(limit_px - na) <= 1e-9
                    and naq < cur_aq
                    and cur_aq > 0.0
                ):
                    drop_ratio = max(0.0, cur_aq - naq - traded_at_limit) / cur_aq
                    q_ahead *= max(0.0, 1.0 - float(cancel_ahead_fraction) * drop_ratio)
            else:
                if na <= limit_px + 1e-12:
                    fill = rem_qty
                    passive_filled += fill
                    passive_notional += fill * limit_px
                    if in_cancel_flight:
                        flight_filled += fill
                    rem_qty = 0.0
                    last_fill_ts = ev_ts
                elif (
                    abs(nb - cur_bid) <= 1e-9
                    and abs(limit_px - nb) <= 1e-9
                    and nbq < cur_bq
                    and cur_bq > 0.0
                ):
                    drop_ratio = max(0.0, cur_bq - nbq - traded_at_limit) / cur_bq
                    q_ahead *= max(0.0, 1.0 - float(cancel_ahead_fraction) * drop_ratio)

            cur_bid, cur_ask, cur_bq, cur_aq = nb, na, nbq, naq
            traded_at_limit = 0.0

    taker_filled = 0.0
    taker_notional = 0.0
    timed_out = False
    if rem_qty > 1e-12:
        timed_out = True
        qf = int(np.searchsorted(quotes.ts_ms, cancel_ack_ts, side="right") - 1)
        qf = max(0, min(qf, n_q - 1))
        fb_px = float(quotes.bid[qf]) if side_to_close == 1 else float(quotes.ask[qf])
        taker_filled = rem_qty
        taker_notional = rem_qty * fb_px
        exit_ts_ms = cancel_ack_ts
    else:
        exit_ts_ms = last_fill_ts

    total_qty = passive_filled + taker_filled
    vwap_px = (passive_notional + taker_notional) / total_qty if total_qty > 0.0 else limit_px
    passive_frac = passive_filled / total_qty if total_qty > 0.0 else 0.0
    return UnwindExecutionResult(
        passive_filled_qty=passive_filled,
        taker_filled_qty=taker_filled,
        passive_notional=passive_notional,
        taker_notional=taker_notional,
        flight_filled_qty=flight_filled,
        exit_ts_ms=exit_ts_ms,
        vwap_exit_price=vwap_px,
        passive_fill_fraction=passive_frac,
        timed_out=timed_out,
    )


def _round_down_lot(qty: float, lot_size: float) -> float:
    if lot_size <= 0.0:
        return qty
    return max(lot_size, math.floor(qty / lot_size + 1e-12) * lot_size)


def _taker_entry_qty(price: float, touch_qty: float, config: DislocationConfig) -> float:
    """Order size in whole lots, cut to the allowed share of the displayed touch; 0.0 when no lot fits."""
    qty = _round_down_lot(config.order_notional / price, config.lot_size)
    if config.max_entry_touch_fraction is None:
        return qty
    lots_shown = touch_qty * config.max_entry_touch_fraction / config.lot_size
    return min(qty, math.floor(lots_shown + 1e-12) * config.lot_size) if lots_shown > 0.0 else 0.0


def _compute_max_drawdown_bps(hourly_pnl_bps: NDArray[np.float64]) -> float:
    if len(hourly_pnl_bps) == 0:
        return 0.0
    eq = np.cumsum(hourly_pnl_bps)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = peak - eq
    return float(np.max(dd)) if len(dd) > 0 else 0.0


def _compute_annualized_hourly_sharpe(hourly_pnl_bps: NDArray[np.float64]) -> float:
    if len(hourly_pnl_bps) < 2:
        return 0.0
    std = float(np.std(hourly_pnl_bps, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(hourly_pnl_bps) / std * math.sqrt(8_760.0))


def _sample_moments_skew_kurt(arr: NDArray[np.float64]) -> tuple[float, float]:
    n = int(arr.size)
    if n < 4:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    centered = arr - mu
    var = float(np.mean(centered * centered))
    if var <= 1e-24:
        return 0.0, 0.0
    std = math.sqrt(var)
    skew = float(np.mean((centered / std) ** 3))
    ex_kurt = float(np.mean((centered / std) ** 4) - 3.0)
    return skew, ex_kurt


def _compute_dsr_for_hourly(hourly_pnl_bps: NDArray[np.float64], n_trials: int) -> float:
    n = int(hourly_pnl_bps.size)
    if n < 4:
        return 0.0
    std = float(np.std(hourly_pnl_bps, ddof=1))
    if std <= 1e-12:
        return 0.0
    sr_obs = float(np.mean(hourly_pnl_bps) / std)
    skew, ex_kurt = _sample_moments_skew_kurt(hourly_pnl_bps)
    res = deflated_sharpe_ratio(
        observed_sharpe=sr_obs,
        n_obs=n,
        n_trials=max(1, int(n_trials)),
        skewness=skew,
        excess_kurtosis=ex_kurt,
    )
    return float(res.dsr)


def _summarize_trades_and_hours(
    *,
    symbol: str,
    mode: ExecutionMode,
    enter_threshold_bps: float,
    taker_fee_bps: float,
    maker_fee_bps: float,
    latency_ms: int,
    trades: list[DislocationTradeRecord],
    hourly_epochs: list[int],
    hourly_pnl_bps: list[float],
    daily_pnl_bps: dict[str, float],
    daily_trade_counts: dict[str, int],
    hourly_taker_exposure_bps: list[float],
    hourly_maker_exposure_bps: list[float],
    n_trials_dsr: int = 1,
    bootstrap_n_boot: int = 1_000,
    bootstrap_seed: int = 42,
) -> DislocationBacktestResult:
    hr_arr = np.asarray(hourly_pnl_bps, dtype=np.float64)
    hac = newey_west_hac(hr_arr) if len(hr_arr) >= 4 else HACResult(0.0, 0.0, 0.0, 1.0, 1.0, 0, len(hr_arr), 0.0)
    boot = (
        stationary_bootstrap_ci(
            hr_arr,
            expected_block_size=6.0,
            samples=bootstrap_n_boot,
            seed=bootstrap_seed,
            annualization_factor=8_760.0,
        )
        if len(hr_arr) >= 4
        else StationaryBootstrapResult(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 6.0, 0, 0.95)
    )
    ann_sr = _compute_annualized_hourly_sharpe(hr_arr)
    dsr_val = _compute_dsr_for_hourly(hr_arr, n_trials_dsr)

    n_trades = len(trades)
    if n_trades > 0:
        net_bps_arr = np.asarray([t.net_return_bps for t in trades], dtype=np.float64)
        gross_bps_arr = np.asarray([t.gross_return_bps for t in trades], dtype=np.float64)
        win_rate = float(np.mean(net_bps_arr > 0.0))
        gains = float(np.sum(net_bps_arr[net_bps_arr > 0.0]))
        losses = float(-np.sum(net_bps_arr[net_bps_arr < 0.0]))
        profit_factor = gains / losses if losses > 1e-12 else (float("inf") if gains > 0.0 else 0.0)
        mean_hold_s = float(np.mean([t.hold_ms / 1000.0 for t in trades]))
        total_qty = float(np.sum([t.quantity for t in trades]))
        passive_exit_frac = (
            float(np.sum([t.passive_filled_qty for t in trades])) / total_qty if total_qty > 0.0 else 0.0
        )
        flight_fill_frac = (
            float(np.sum([t.flight_filled_qty for t in trades])) / total_qty if total_qty > 0.0 else 0.0
        )
        total_gross_bps = float(np.sum(gross_bps_arr))
        total_net_bps = float(np.sum(net_bps_arr))
        mean_gross_bps = float(np.mean(gross_bps_arr))
        mean_net_bps = float(np.mean(net_bps_arr))
        total_gross_usd = float(np.sum([t.gross_pnl_usd for t in trades]))
        total_fees_usd = float(np.sum([t.entry_fee_usd + t.exit_fee_usd for t in trades]))
        total_net_usd = float(np.sum([t.net_pnl_usd for t in trades]))
    else:
        win_rate = 0.0
        profit_factor = 0.0
        mean_hold_s = 0.0
        passive_exit_frac = 0.0
        flight_fill_frac = 0.0
        total_gross_bps = 0.0
        total_net_bps = 0.0
        mean_gross_bps = 0.0
        mean_net_bps = 0.0
        total_gross_usd = 0.0
        total_fees_usd = 0.0
        total_net_usd = 0.0

    pos_days = sum(1 for v in daily_pnl_bps.values() if v > 0.0)
    return DislocationBacktestResult(
        symbol=symbol,
        mode=mode,
        enter_threshold_bps=enter_threshold_bps,
        taker_fee_bps=taker_fee_bps,
        maker_fee_bps=maker_fee_bps,
        latency_ms=latency_ms,
        n_trades=n_trades,
        win_rate=win_rate,
        profit_factor=profit_factor if math.isfinite(profit_factor) else 999.0,
        mean_hold_s=mean_hold_s,
        passive_exit_fraction=passive_exit_frac,
        flight_fill_fraction=flight_fill_frac,
        total_gross_bps=total_gross_bps,
        total_net_bps=total_net_bps,
        mean_gross_bps=mean_gross_bps,
        mean_net_bps=mean_net_bps,
        total_gross_pnl_usd=total_gross_usd,
        total_fees_usd=total_fees_usd,
        total_net_pnl_usd=total_net_usd,
        max_drawdown_bps=_compute_max_drawdown_bps(hr_arr),
        annualized_sharpe=ann_sr,
        hourly_hac=hac,
        hourly_bootstrap=boot,
        deflated_sharpe=dsr_val,
        hourly_epochs=tuple(hourly_epochs),
        hourly_pnl_bps=tuple(float(v) for v in hourly_pnl_bps),
        daily_pnl_bps=dict(daily_pnl_bps),
        daily_trade_counts=dict(daily_trade_counts),
        positive_days=pos_days,
        total_days=len(daily_pnl_bps),
        trades=tuple(trades),
        hourly_taker_exposure_bps=tuple(hourly_taker_exposure_bps),
        hourly_maker_exposure_bps=tuple(hourly_maker_exposure_bps),
    )


def _simulate_dislocation_session(
    *,
    day_str: str,
    idxs: NDArray[np.int64],
    decision_time_ms: NDArray[np.int64],
    p1_bps: NDArray[np.float64],
    p60_bps: NDArray[np.float64],
    exec_quotes: ExecutableQuoteGrid,
    config: DislocationConfig,
    day_raw: tuple[QuoteTickStream, TradeTickStream] | None,
    trades_out: list[DislocationTradeRecord],
    hourly_epochs: list[int],
    hourly_pnl_bps: list[float],
    hourly_taker_exposure_bps: list[float],
    hourly_maker_exposure_bps: list[float],
) -> tuple[float, int]:
    """Run stateful dislocation execution over a single daily UTC session."""
    n_day = int(len(idxs))
    if n_day == 0:
        return 0.0, 0

    taker_rate = config.taker_fee_bps * 1e-4
    maker_rate = config.maker_fee_bps * 1e-4

    pos = 0
    entry_px = 0.0
    entry_qty = 0.0
    entry_notional = 0.0
    entry_fee_usd = 0.0
    entry_decision_ms = 0
    entry_exec_ms = 0
    entry_p60 = 0.0
    entry_p1 = 0.0
    last_exit_ms: int | None = None

    realized_day_bps = 0.0
    realized_taker_bps = 0.0
    realized_maker_bps = 0.0
    day_trades = 0
    prev_hr = (0.0, 0.0, 0.0)
    cur_hr = int(decision_time_ms[idxs[0]] // 3_600_000)

    def _mtm_bps_now(k_idx: int) -> float:
        if pos == 0:
            return realized_day_bps
        bk_m = float(exec_quotes.bid[k_idx])
        ak_m = float(exec_quotes.ask[k_idx])
        if pos == 1 and math.isfinite(bk_m):
            gross_u = (bk_m - entry_px) * entry_qty
            fee_u = entry_fee_usd + bk_m * entry_qty * taker_rate
            return realized_day_bps + (gross_u - fee_u) / entry_notional * 1e4
        if pos == -1 and math.isfinite(ak_m):
            gross_u = (entry_px - ak_m) * entry_qty
            fee_u = entry_fee_usd + ak_m * entry_qty * taker_rate
            return realized_day_bps + (gross_u - fee_u) / entry_notional * 1e4
        return realized_day_bps

    def _close_hour(k_idx: int | None) -> None:
        """Book the hour's change in marked PnL and in the notional that carries each fee."""
        nonlocal prev_hr
        now = (realized_day_bps, realized_taker_bps, realized_maker_bps)
        if k_idx is not None and pos != 0:
            while k_idx > int(idxs[0]) and not bool(exec_quotes.valid[k_idx]):
                k_idx -= 1  # No quote at the boundary: keep the last mark instead of dropping the open PnL.
            mark = float(exec_quotes.bid[k_idx] if pos == 1 else exec_quotes.ask[k_idx])
            if math.isfinite(mark):
                open_taker = (entry_notional + mark * entry_qty) / entry_notional * 1e4
                now = (_mtm_bps_now(k_idx), realized_taker_bps + open_taker, realized_maker_bps)
        hourly_epochs.append(cur_hr)
        hourly_pnl_bps.append(now[0] - prev_hr[0])
        hourly_taker_exposure_bps.append(now[1] - prev_hr[1])
        hourly_maker_exposure_bps.append(now[2] - prev_hr[2])
        prev_hr = now

    def _record_closed_trade(
        *,
        exit_ts_ms: int,
        passive_qty: float,
        taker_qty: float,
        passive_notional: float,
        taker_notional: float,
        flight_qty: float,
        exit_reason: str,
    ) -> float:
        nonlocal realized_day_bps, realized_taker_bps, realized_maker_bps, day_trades
        exit_notional = passive_notional + taker_notional
        vwap_exit = exit_notional / entry_qty
        gross_usd = (
            exit_notional - entry_notional if pos == 1 else entry_notional - exit_notional
        )
        exit_fee_usd = passive_notional * maker_rate + taker_notional * taker_rate
        net_usd = gross_usd - entry_fee_usd - exit_fee_usd
        gross_bps = gross_usd / entry_notional * 1e4
        net_bps = net_usd / entry_notional * 1e4
        trades_out.append(
            DislocationTradeRecord(
                session_date=day_str,
                side=pos,
                entry_decision_ms=entry_decision_ms,
                entry_exec_ms=entry_exec_ms,
                exit_ts_ms=exit_ts_ms,
                hold_ms=max(0, exit_ts_ms - entry_exec_ms),
                quantity=entry_qty,
                entry_price=entry_px,
                vwap_exit_price=vwap_exit,
                passive_filled_qty=passive_qty,
                taker_filled_qty=taker_qty,
                flight_filled_qty=flight_qty,
                passive_fill_fraction=passive_qty / entry_qty if entry_qty > 0.0 else 0.0,
                entry_notional=entry_notional,
                exit_notional=exit_notional,
                passive_exit_notional=passive_notional,
                taker_exit_notional=taker_notional,
                gross_pnl_usd=gross_usd,
                entry_fee_usd=entry_fee_usd,
                exit_fee_usd=exit_fee_usd,
                net_pnl_usd=net_usd,
                gross_return_bps=gross_bps,
                net_return_bps=net_bps,
                entry_p60_bps=entry_p60,
                entry_p1_bps=entry_p1,
                exit_reason=exit_reason,
            )
        )
        realized_day_bps += net_bps
        realized_taker_bps += (entry_notional + taker_notional) / entry_notional * 1e4
        realized_maker_bps += passive_notional / entry_notional * 1e4
        day_trades += 1
        return net_bps

    # While flat, only an entry-sized forecast or a new hour can change anything, so jump between those rows.
    day_hours = decision_time_ms[idxs] // 3_600_000
    wake_rows = np.flatnonzero(
        (np.abs(p60_bps[idxs]) >= config.enter_threshold_bps) | (np.diff(day_hours, prepend=day_hours[0]) != 0)
    )

    local_i = 0
    while local_i < n_day:
        if pos == 0:
            wake = int(np.searchsorted(wake_rows, local_i))
            if wake == wake_rows.size:
                break
            local_i = int(wake_rows[wake])
        k = int(idxs[local_i])
        ts_k = int(decision_time_ms[k])
        hr = ts_k // 3_600_000
        if hr != cur_hr:
            _close_hour(k)
            cur_hr = hr

        pr60 = float(p60_bps[k])
        pr1 = float(p1_bps[k])
        valid_q = bool(exec_quotes.valid[k])
        bk = float(exec_quotes.bid[k])
        ak = float(exec_quotes.ask[k])
        if not (valid_q and math.isfinite(pr60) and math.isfinite(pr1)):
            local_i += 1
            continue

        if pos == 0:
            if last_exit_ms is None or ts_k - last_exit_ms >= config.cooldown_s * 1_000:
                timing_ok_long = (
                    config.mode == "hysteresis_taker" or pr1 >= config.timing_gate_bps
                )
                timing_ok_short = (
                    config.mode == "hysteresis_taker" or pr1 <= -config.timing_gate_bps
                )
                side = 0
                if pr60 >= config.enter_threshold_bps and timing_ok_long:
                    side = 1
                elif pr60 <= -config.enter_threshold_bps and timing_ok_short:
                    side = -1
                fill_px = ak if side == 1 else bk
                touch_qty = float(exec_quotes.ask_qty[k] if side == 1 else exec_quotes.bid_qty[k])
                fill_qty = _taker_entry_qty(fill_px, touch_qty, config) if side != 0 else 0.0
                if fill_qty > 0.0:
                    pos = side
                    entry_px = fill_px
                    entry_qty = fill_qty
                    entry_notional = entry_qty * entry_px
                    entry_fee_usd = entry_notional * taker_rate
                    entry_decision_ms = ts_k
                    entry_exec_ms = ts_k + config.latency_ms
                    entry_p60 = pr60
                    entry_p1 = pr1
        else:
            reverted = (pos == 1 and pr60 <= -config.exit_threshold_bps) or (
                pos == -1 and pr60 >= config.exit_threshold_bps
            )
            timed_out_hold = ts_k - entry_decision_ms >= config.max_hold_s * 1_000
            if reverted or timed_out_hold:
                reason = "signal_reversion" if reverted else "max_hold_timeout"
                if config.mode == "timed_hybrid":
                    assert day_raw is not None
                    q_day, tr_day = day_raw
                    day_end_ts = int(decision_time_ms[idxs[-1]])
                    max_end = min(ts_k + config.max_passive_wait_ms, day_end_ts)
                    unwind = execute_fifo_passive_unwind(
                        q_day,
                        tr_day,
                        start_ts_ms=ts_k,
                        max_end_ts_ms=max_end,
                        side_to_close=pos,
                        quantity=entry_qty,
                        order_latency_ms=config.latency_ms,
                        cancel_latency_ms=config.cancel_latency_ms,
                        queue_position_scale=config.queue_position_scale,
                        cancel_ahead_fraction=config.cancel_ahead_fraction,
                    )
                    _record_closed_trade(
                        exit_ts_ms=unwind.exit_ts_ms,
                        passive_qty=unwind.passive_filled_qty,
                        taker_qty=unwind.taker_filled_qty,
                        passive_notional=unwind.passive_notional,
                        taker_notional=unwind.taker_notional,
                        flight_qty=unwind.flight_filled_qty,
                        exit_reason=f"{reason}_passive" if not unwind.timed_out else f"{reason}_timeout",
                    )
                    pos = 0
                    while local_i + 1 < n_day and int(decision_time_ms[idxs[local_i + 1]]) <= unwind.exit_ts_ms:
                        local_i += 1
                        next_hr = int(decision_time_ms[idxs[local_i]] // 3_600_000)
                        if next_hr != cur_hr:
                            _close_hour(None)
                            cur_hr = next_hr
                    last_exit_ms = int(decision_time_ms[idxs[local_i]])
                else:
                    ex_px = bk if pos == 1 else ak
                    _record_closed_trade(
                        exit_ts_ms=ts_k + config.latency_ms,
                        passive_qty=0.0,
                        taker_qty=entry_qty,
                        passive_notional=0.0,
                        taker_notional=entry_qty * ex_px,
                        flight_qty=0.0,
                        exit_reason=reason,
                    )
                    pos = 0
                    last_exit_ms = ts_k
        local_i += 1

    if pos != 0:
        k_end = int(idxs[-1])
        while k_end > int(idxs[0]) and not bool(exec_quotes.valid[k_end]):
            k_end -= 1
        if bool(exec_quotes.valid[k_end]):
            ex_px = float(exec_quotes.bid[k_end]) if pos == 1 else float(exec_quotes.ask[k_end])
            _record_closed_trade(
                exit_ts_ms=int(decision_time_ms[k_end]) + config.latency_ms,
                passive_qty=0.0,
                taker_qty=entry_qty,
                passive_notional=0.0,
                taker_notional=entry_qty * ex_px,
                flight_qty=0.0,
                exit_reason="eod_flatten",
            )
        pos = 0

    _close_hour(None)
    return realized_day_bps, day_trades


def simulate_dislocation_strategy(
    *,
    symbol: str,
    session_dates: Sequence[str],
    decision_time_ms: NDArray[np.int64],
    p1_bps: NDArray[np.float64],
    p60_bps: NDArray[np.float64],
    exec_quotes: ExecutableQuoteGrid,
    config: DislocationConfig,
    raw_ticks_by_day: Mapping[str, tuple[QuoteTickStream, TradeTickStream]] | None = None,
    n_trials_dsr: int = 1,
    bootstrap_n_boot: int = 1_000,
    bootstrap_seed: int = 42,
) -> DislocationBacktestResult:
    """Simulate stateful two-horizon dislocation execution across chronological daily sessions.

    Each session resets flat at EOD (exact crossing flatten with taker fee) so overnight jumps
    never contaminate intraday microstructure PnL. All UTC hourly mark-to-market returns are
    recorded cleanly for dependence-aware HAC / stationary bootstrap / DSR inference.
    """
    n = int(len(decision_time_ms))
    if not (len(session_dates) == n == len(p1_bps) == len(p60_bps) == len(exec_quotes.bid)):
        raise ValueError("All input arrays must have identical length")
    if config.mode == "timed_hybrid" and raw_ticks_by_day is None:
        raise ValueError("raw_ticks_by_day is required when mode='timed_hybrid'")

    day_spans: list[tuple[str, NDArray[np.int64]]] = []
    if n > 0:
        cur_d = str(session_dates[0])
        start_i = 0
        for i in range(1, n):
            d_i = str(session_dates[i])
            if d_i != cur_d:
                day_spans.append((cur_d, np.arange(start_i, i, dtype=np.int64)))
                cur_d = d_i
                start_i = i
        day_spans.append((cur_d, np.arange(start_i, n, dtype=np.int64)))

    trades_out: list[DislocationTradeRecord] = []
    hourly_epochs: list[int] = []
    hourly_pnl_bps: list[float] = []
    hourly_taker: list[float] = []
    hourly_maker: list[float] = []
    daily_pnl_bps: dict[str, float] = {}
    daily_trade_counts: dict[str, int] = {}

    for day_str, idxs in day_spans:
        if len(idxs) == 0:
            continue
        day_raw = (
            raw_ticks_by_day[day_str]
            if raw_ticks_by_day is not None and day_str in raw_ticks_by_day
            else None
        )
        if config.mode == "timed_hybrid" and day_raw is None:
            raise ValueError(f"Missing raw tick stream for session_date={day_str!r} in timed_hybrid mode")
        day_bps, day_cnt = _simulate_dislocation_session(
            day_str=day_str,
            idxs=idxs,
            decision_time_ms=decision_time_ms,
            p1_bps=p1_bps,
            p60_bps=p60_bps,
            exec_quotes=exec_quotes,
            config=config,
            day_raw=day_raw,
            trades_out=trades_out,
            hourly_epochs=hourly_epochs,
            hourly_pnl_bps=hourly_pnl_bps,
            hourly_taker_exposure_bps=hourly_taker,
            hourly_maker_exposure_bps=hourly_maker,
        )
        daily_pnl_bps[day_str] = day_bps
        daily_trade_counts[day_str] = day_cnt

    return _summarize_trades_and_hours(
        symbol=symbol,
        mode=config.mode,
        enter_threshold_bps=config.enter_threshold_bps,
        taker_fee_bps=config.taker_fee_bps,
        maker_fee_bps=config.maker_fee_bps,
        latency_ms=config.latency_ms,
        trades=trades_out,
        hourly_epochs=hourly_epochs,
        hourly_pnl_bps=hourly_pnl_bps,
        daily_pnl_bps=daily_pnl_bps,
        daily_trade_counts=daily_trade_counts,
        hourly_taker_exposure_bps=hourly_taker,
        hourly_maker_exposure_bps=hourly_maker,
        n_trials_dsr=n_trials_dsr,
        bootstrap_n_boot=bootstrap_n_boot,
        bootstrap_seed=bootstrap_seed,
    )


def reprice_dislocation_result(
    result: DislocationBacktestResult,
    *,
    taker_fee_bps: float,
    maker_fee_bps: float,
    n_trials_dsr: int = 1,
    bootstrap_n_boot: int = 1_000,
    bootstrap_seed: int = 42,
) -> DislocationBacktestResult:
    """Exact post-hoc fee repricing of a simulated DislocationBacktestResult.

    Since signal thresholds and FIFO fills do not depend on fee schedule (only the fee drag
    per entry/exit notional changes), repricing across taker & maker fee tiers is bit-exact.
    """
    taker_rate = float(taker_fee_bps) * 1e-4
    maker_rate = float(maker_fee_bps) * 1e-4
    old_taker_rate = result.taker_fee_bps * 1e-4
    old_maker_rate = result.maker_fee_bps * 1e-4
    new_trades: list[DislocationTradeRecord] = []
    daily_pnl: dict[str, float] = {d: 0.0 for d in result.daily_pnl_bps}
    daily_counts: dict[str, int] = dict(result.daily_trade_counts)

    for tr in result.trades:
        new_entry_fee = tr.entry_notional * taker_rate
        new_exit_fee = tr.passive_exit_notional * maker_rate + tr.taker_exit_notional * taker_rate

        new_net_usd = tr.gross_pnl_usd - new_entry_fee - new_exit_fee
        new_net_bps = new_net_usd / tr.entry_notional * 1e4
        daily_pnl[tr.session_date] = daily_pnl.get(tr.session_date, 0.0) + new_net_bps

        new_trades.append(
            DislocationTradeRecord(
                session_date=tr.session_date,
                side=tr.side,
                entry_decision_ms=tr.entry_decision_ms,
                entry_exec_ms=tr.entry_exec_ms,
                exit_ts_ms=tr.exit_ts_ms,
                hold_ms=tr.hold_ms,
                quantity=tr.quantity,
                entry_price=tr.entry_price,
                vwap_exit_price=tr.vwap_exit_price,
                passive_filled_qty=tr.passive_filled_qty,
                taker_filled_qty=tr.taker_filled_qty,
                flight_filled_qty=tr.flight_filled_qty,
                passive_fill_fraction=tr.passive_fill_fraction,
                entry_notional=tr.entry_notional,
                exit_notional=tr.exit_notional,
                passive_exit_notional=tr.passive_exit_notional,
                taker_exit_notional=tr.taker_exit_notional,
                gross_pnl_usd=tr.gross_pnl_usd,
                entry_fee_usd=new_entry_fee,
                exit_fee_usd=new_exit_fee,
                net_pnl_usd=new_net_usd,
                gross_return_bps=tr.gross_return_bps,
                net_return_bps=new_net_bps,
                entry_p60_bps=tr.entry_p60_bps,
                entry_p1_bps=tr.entry_p1_bps,
                exit_reason=tr.exit_reason,
            )
        )

    new_hourly = [
        pnl - (taker_rate - old_taker_rate) * taker - (maker_rate - old_maker_rate) * maker
        for pnl, taker, maker in zip(
            result.hourly_pnl_bps, result.hourly_taker_exposure_bps, result.hourly_maker_exposure_bps, strict=True
        )
    ]

    return _summarize_trades_and_hours(
        symbol=result.symbol,
        mode=result.mode,
        enter_threshold_bps=result.enter_threshold_bps,
        taker_fee_bps=taker_fee_bps,
        maker_fee_bps=maker_fee_bps,
        latency_ms=result.latency_ms,
        trades=new_trades,
        hourly_epochs=list(result.hourly_epochs),
        hourly_pnl_bps=new_hourly,
        daily_pnl_bps=daily_pnl,
        daily_trade_counts=daily_counts,
        hourly_taker_exposure_bps=list(result.hourly_taker_exposure_bps),
        hourly_maker_exposure_bps=list(result.hourly_maker_exposure_bps),
        n_trials_dsr=n_trials_dsr,
        bootstrap_n_boot=bootstrap_n_boot,
        bootstrap_seed=bootstrap_seed,
    )


def aggregate_dislocation_portfolio(
    per_symbol: Mapping[str, DislocationBacktestResult],
    *,
    n_trials_dsr: int = 1,
    bootstrap_n_boot: int = 1_000,
    bootstrap_seed: int = 42,
) -> DislocationPortfolioResult:
    """Aggregate symbol results into an exact UTC-hour-aligned equal-weight portfolio."""
    if not per_symbol:
        raise ValueError("per_symbol must be non-empty")

    symbols = tuple(per_symbol.keys())
    first = per_symbol[symbols[0]]
    n_sym = float(len(symbols))

    # Union of all UTC hour epochs sorted chronologically
    all_epochs = sorted({ep for res in per_symbol.values() for ep in res.hourly_epochs})
    ep_to_idx = {ep: i for i, ep in enumerate(all_epochs)}
    port_hourly = np.zeros(len(all_epochs), dtype=np.float64)
    for res in per_symbol.values():
        for ep, val in zip(res.hourly_epochs, res.hourly_pnl_bps, strict=True):
            port_hourly[ep_to_idx[ep]] += val / n_sym

    all_days = sorted({d for res in per_symbol.values() for d in res.daily_pnl_bps})
    daily_pnl = {
        d: sum(res.daily_pnl_bps.get(d, 0.0) for res in per_symbol.values()) / n_sym
        for d in all_days
    }
    pos_days = sum(1 for v in daily_pnl.values() if v > 0.0)

    hac = (
        newey_west_hac(port_hourly)
        if len(port_hourly) >= 4
        else HACResult(0.0, 0.0, 0.0, 1.0, 1.0, 0, len(port_hourly), 0.0)
    )
    boot = (
        stationary_bootstrap_ci(
            port_hourly,
            expected_block_size=6.0,
            samples=bootstrap_n_boot,
            seed=bootstrap_seed,
            annualization_factor=8_760.0,
        )
        if len(port_hourly) >= 4
        else StationaryBootstrapResult(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 6.0, 0, 0.95)
    )
    ann_sr = _compute_annualized_hourly_sharpe(port_hourly)
    dsr_val = _compute_dsr_for_hourly(port_hourly, n_trials_dsr)

    total_trades = sum(res.n_trades for res in per_symbol.values())
    total_qty_weighted_passive = sum(res.passive_exit_fraction * res.n_trades for res in per_symbol.values())
    mean_passive = total_qty_weighted_passive / total_trades if total_trades > 0 else 0.0
    port_gross = sum(res.total_gross_bps for res in per_symbol.values()) / n_sym
    port_net = sum(res.total_net_bps for res in per_symbol.values()) / n_sym

    return DislocationPortfolioResult(
        mode=first.mode,
        enter_threshold_bps=first.enter_threshold_bps,
        taker_fee_bps=first.taker_fee_bps,
        maker_fee_bps=first.maker_fee_bps,
        latency_ms=first.latency_ms,
        symbols=symbols,
        total_trades=total_trades,
        mean_passive_exit_fraction=mean_passive,
        portfolio_gross_bps=port_gross,
        portfolio_net_bps=port_net,
        max_drawdown_bps=_compute_max_drawdown_bps(port_hourly),
        annualized_sharpe=ann_sr,
        hourly_hac=hac,
        hourly_bootstrap=boot,
        deflated_sharpe=dsr_val,
        hourly_epochs=tuple(all_epochs),
        hourly_pnl_bps=tuple(float(v) for v in port_hourly),
        daily_pnl_bps=daily_pnl,
        positive_days=pos_days,
        total_days=len(daily_pnl),
        per_symbol=dict(per_symbol),
    )


def select_threshold_on_dev_portfolio(
    candidate_results: Mapping[float, DislocationPortfolioResult],
    *,
    min_trades: int = 25,
    min_threshold_bps: float = 0.0,
) -> tuple[float, DislocationPortfolioResult]:
    """Select entry threshold strictly on dev walk-forward portfolio HAC t-statistic."""
    if not candidate_results:
        raise ValueError("candidate_results must be non-empty")
    eligible = [
        (thr, res)
        for thr, res in sorted(candidate_results.items())
        if thr >= min_threshold_bps and res.total_trades >= min_trades
    ]
    if not eligible:
        eligible = sorted(candidate_results.items())
    # Maximize dev hourly Newey-West HAC t-stat; tie-break on portfolio net bps
    best_thr, best_res = max(
        eligible,
        key=lambda item: (float(item[1].hourly_hac.t_stat), float(item[1].portfolio_net_bps)),
    )
    return float(best_thr), best_res


def apply_study_f_bh_fdr(
    cells: Sequence[tuple[str, float]],
    *,
    alpha: float = 0.05,
) -> dict[str, dict[str, float | bool]]:
    """Apply Benjamini-Hochberg FDR across all positive-fee Study F cells."""
    if not cells:
        return {}
    names = [name for name, _ in cells]
    pvals = [float(p) for _, p in cells]
    bh = benjamini_hochberg(pvals, q=alpha)
    return {
        names[i]: {
            "raw_p": float(pvals[i]),
            "q_value": float(bh.adjusted_p_values[i]),
            "rejected": bool(bh.rejected[i]),
        }
        for i in range(len(names))
    }


def make_dev_walkforward_folds(
    dates: Sequence[str],
    timestamps_ms: NDArray[np.int64],
    *,
    min_train_days: int = 2,
    purge_ms: int = 60_000,
    embargo_ms: int = 60_000,
) -> list[CVFold]:
    """Convenience wrapper building purged chronological walk-forward folds for Study F dev."""
    cv = PurgedWalkForwardCV(purge_ms=purge_ms, embargo_ms=embargo_ms)
    return cv.split_by_dates(
        dates,
        timestamps_ms=timestamps_ms,
        min_train_days=min_train_days,
        val_days=0,
        test_days=1,
        expanding=True,
    )
