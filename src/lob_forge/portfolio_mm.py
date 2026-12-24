from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lob_forge.market_maker import (
    AlphaSignalStream,
    MakerFeePath,
    MarketMakerConfig,
    MarketMakerFillArrays,
    MarketMakerResult,
    PreparedTickStream,
    RawTickStream,
    _drawdown_across_hours,
    _fee_rows,
    _join_fee_paths,
    aggregate_market_maker_sessions,
    prepare_tick_stream,
    reprice_with_maker_fee,
    validate_config,
    validate_tick_stream,
)

PORTFOLIO_MODES = frozenset({"isolated_mm", "portfolio_beta_skew_mm", "portfolio_btc_hedge_mm"})
_INF_TS = 1 << 62


@dataclass(frozen=True)
class CausalBetaEstimate:
    """Strictly causal OLS market betas estimated from prior/training mid-returns."""

    hedge_symbol: str
    betas: dict[str, float]
    r_squared: dict[str, float]
    correlations: dict[str, float]
    n_observations: dict[str, int]
    return_interval_ms: int
    cutoff_ts_ms: int | None
    train_start_ts_ms: int | None
    train_end_ts_ms: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "hedge_symbol": self.hedge_symbol,
            "betas": dict(self.betas),
            "r_squared": dict(self.r_squared),
            "correlations": dict(self.correlations),
            "n_observations": dict(self.n_observations),
            "return_interval_ms": self.return_interval_ms,
            "cutoff_ts_ms": self.cutoff_ts_ms,
            "train_start_ts_ms": self.train_start_ts_ms,
            "train_end_ts_ms": self.train_end_ts_ms,
        }


@dataclass(frozen=True)
class HedgeFillArrays:
    """Compact array records for executed anchor-asset taker hedge orders."""

    submit_ts_ms: NDArray[np.int64]
    exec_ts_ms: NDArray[np.int64]
    side: NDArray[np.int8]
    qty: NDArray[np.float64]
    exec_price: NDArray[np.float64]
    mid_price: NDArray[np.float64]
    spread_cost_usd: NDArray[np.float64]
    fee_usd: NDArray[np.float64]
    net_beta_delta_before_usd: NDArray[np.float64]
    net_beta_delta_after_usd: NDArray[np.float64]


@dataclass(frozen=True)
class PortfolioMMConfig:
    """Configuration for synchronized multi-asset beta-neutral portfolio market-making."""

    mode: str = "portfolio_btc_hedge_mm"  # "isolated_mm" | "portfolio_beta_skew_mm" | "portfolio_btc_hedge_mm"
    hedge_symbol: str = "BTCUSDT"
    base_config: MarketMakerConfig = field(default_factory=lambda: MarketMakerConfig(strategy="alpha_skew_mm"))
    asset_configs: dict[str, MarketMakerConfig] = field(default_factory=dict)
    asset_tick_sizes: dict[str, float] = field(default_factory=dict)
    asset_lot_sizes: dict[str, float] = field(default_factory=dict)
    betas: dict[str, float] = field(default_factory=dict)
    local_inv_weight: float = 0.5
    portfolio_delta_weight: float = 0.5
    max_portfolio_beta_delta_usd: float = 15_000.0
    improve_touch_on_portfolio_skew: bool = True
    hedge_trigger_usd: float = 7_500.0
    hedge_target_usd: float = 0.0
    hedge_cooldown_ms: int = 1_000
    hedge_taker_fee_bps: float = 2.0
    hedge_latency_ms: int | None = None
    hedge_max_clip_usd: float | None = None
    hedge_max_walk_levels: int = 10
    initial_capital: float = 150_000.0
    flatten_at_end: bool = True
    periods_per_year: float = 365.0
    coalesce_same_price: bool = True
    equity_sample_interval_ms: int = 60_000


@dataclass(frozen=True)
class PortfolioMMResult:
    """Portfolio-level and per-asset results for synchronized multi-asset MM simulation."""

    mode: str
    symbols: tuple[str, ...]
    hedge_symbol: str
    betas: dict[str, float]
    asset_results: dict[str, MarketMakerResult]
    total_mm_gross_mtm_pnl_usd: float
    hedge_gross_mtm_pnl_usd: float
    total_gross_mtm_pnl_usd: float
    total_maker_fees_usd: float
    hedge_spread_cost_usd: float
    hedge_fee_usd: float
    total_hedge_cost_usd: float
    total_net_mtm_pnl_usd: float
    total_flatten_cost_usd: float
    total_net_flattened_pnl_usd: float
    total_net_pnl_usd: float
    total_mm_turnover_usd: float
    hedge_trade_count: int
    hedge_turnover_usd: float
    total_turnover_usd: float
    total_net_pnl_bps_on_turnover: float
    peak_abs_gross_inventory_usd: float
    mean_abs_gross_inventory_usd: float
    peak_abs_net_beta_delta_usd: float
    mean_abs_net_beta_delta_usd: float
    final_net_inventory_qty: dict[str, float]
    final_net_inventory_notional_usd: dict[str, float]
    final_hedge_qty: float
    final_hedge_notional_usd: float
    final_net_beta_delta_usd: float
    portfolio_max_drawdown_usd: float
    portfolio_max_drawdown_bps_on_capital: float
    portfolio_hourly_pnl: list[float]
    portfolio_daily_pnl: dict[str, float]
    portfolio_hourly_sharpe: float
    portfolio_daily_sharpe: float
    portfolio_hourly_pnl_std_usd: float
    portfolio_hourly_pnl_variance_usd2: float
    pnl_variance_reduction_pct: float | None = None
    drawdown_reduction_pct: float | None = None
    beta_delta_reduction_pct: float | None = None
    mean_beta_delta_reduction_pct: float | None = None
    initial_capital: float = 150_000.0
    session_duration_ms: int = 0
    events_processed: int = 0
    elapsed_seconds: float = 0.0
    hedge_fills: HedgeFillArrays | None = None
    sampled_ts_ms: tuple[int, ...] = ()
    sampled_equity_usd: tuple[float, ...] = ()
    sampled_net_beta_delta_usd: tuple[float, ...] = ()
    sampled_gross_inventory_usd: tuple[float, ...] = ()
    fee_path: MakerFeePath | None = field(default=None, repr=False, compare=False)

    def to_dict(self, *, include_series: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mode": self.mode,
            "symbols": list(self.symbols),
            "hedge_symbol": self.hedge_symbol,
            "betas": dict(self.betas),
            "asset_results": {sym: res.to_dict() for sym, res in self.asset_results.items()},
            "total_mm_gross_mtm_pnl_usd": self.total_mm_gross_mtm_pnl_usd,
            "hedge_gross_mtm_pnl_usd": self.hedge_gross_mtm_pnl_usd,
            "total_gross_mtm_pnl_usd": self.total_gross_mtm_pnl_usd,
            "total_maker_fees_usd": self.total_maker_fees_usd,
            "hedge_spread_cost_usd": self.hedge_spread_cost_usd,
            "hedge_fee_usd": self.hedge_fee_usd,
            "total_hedge_cost_usd": self.total_hedge_cost_usd,
            "total_net_mtm_pnl_usd": self.total_net_mtm_pnl_usd,
            "total_flatten_cost_usd": self.total_flatten_cost_usd,
            "total_net_flattened_pnl_usd": self.total_net_flattened_pnl_usd,
            "total_net_pnl_usd": self.total_net_pnl_usd,
            "total_mm_turnover_usd": self.total_mm_turnover_usd,
            "hedge_trade_count": self.hedge_trade_count,
            "hedge_turnover_usd": self.hedge_turnover_usd,
            "total_turnover_usd": self.total_turnover_usd,
            "total_net_pnl_bps_on_turnover": self.total_net_pnl_bps_on_turnover,
            "peak_abs_gross_inventory_usd": self.peak_abs_gross_inventory_usd,
            "mean_abs_gross_inventory_usd": self.mean_abs_gross_inventory_usd,
            "peak_abs_net_beta_delta_usd": self.peak_abs_net_beta_delta_usd,
            "mean_abs_net_beta_delta_usd": self.mean_abs_net_beta_delta_usd,
            "final_net_inventory_qty": dict(self.final_net_inventory_qty),
            "final_net_inventory_notional_usd": dict(self.final_net_inventory_notional_usd),
            "final_hedge_qty": self.final_hedge_qty,
            "final_hedge_notional_usd": self.final_hedge_notional_usd,
            "final_net_beta_delta_usd": self.final_net_beta_delta_usd,
            "portfolio_max_drawdown_usd": self.portfolio_max_drawdown_usd,
            "portfolio_max_drawdown_bps_on_capital": self.portfolio_max_drawdown_bps_on_capital,
            "portfolio_hourly_pnl": list(self.portfolio_hourly_pnl),
            "portfolio_daily_pnl": dict(self.portfolio_daily_pnl),
            "portfolio_hourly_sharpe": self.portfolio_hourly_sharpe,
            "portfolio_daily_sharpe": self.portfolio_daily_sharpe,
            "portfolio_hourly_pnl_std_usd": self.portfolio_hourly_pnl_std_usd,
            "portfolio_hourly_pnl_variance_usd2": self.portfolio_hourly_pnl_variance_usd2,
            "pnl_variance_reduction_pct": self.pnl_variance_reduction_pct,
            "drawdown_reduction_pct": self.drawdown_reduction_pct,
            "beta_delta_reduction_pct": self.beta_delta_reduction_pct,
            "mean_beta_delta_reduction_pct": self.mean_beta_delta_reduction_pct,
            "initial_capital": self.initial_capital,
            "session_duration_ms": self.session_duration_ms,
            "events_processed": self.events_processed,
            "elapsed_seconds": self.elapsed_seconds,
        }
        if include_series:
            payload["sampled_ts_ms"] = list(self.sampled_ts_ms)
            payload["sampled_equity_usd"] = list(self.sampled_equity_usd)
            payload["sampled_net_beta_delta_usd"] = list(self.sampled_net_beta_delta_usd)
            payload["sampled_gross_inventory_usd"] = list(self.sampled_gross_inventory_usd)
        return payload


def resolve_asset_config(config: PortfolioMMConfig, symbol: str) -> MarketMakerConfig:
    """Resolve the per-symbol MarketMakerConfig from PortfolioMMConfig."""
    base = config.asset_configs.get(symbol, config.base_config)
    tick_size = config.asset_tick_sizes.get(symbol, base.tick_size)
    lot_size = config.asset_lot_sizes.get(symbol, base.lot_size)
    return replace(
        base,
        tick_size=tick_size,
        lot_size=lot_size,
        flatten_at_end=config.flatten_at_end,
        periods_per_year=config.periods_per_year,
        coalesce_same_price=config.coalesce_same_price,
    )


def validate_portfolio_config(config: PortfolioMMConfig, symbols: Sequence[str]) -> None:
    """Validate PortfolioMMConfig and all per-asset MarketMakerConfigs."""
    if not symbols:
        raise ValueError("streams must contain at least one symbol")
    if config.mode not in PORTFOLIO_MODES:
        raise ValueError(f"mode must be one of {sorted(PORTFOLIO_MODES)}")
    if config.hedge_symbol not in symbols:
        raise ValueError(f"hedge_symbol '{config.hedge_symbol}' must be present in streams")

    for sym in symbols:
        sym_cfg = resolve_asset_config(config, sym)
        validate_config(sym_cfg)
        if sym_cfg.strategy not in {"naive_mm", "inventory_mm", "alpha_skew_mm"}:
            raise ValueError(
                f"{sym}: portfolio_mm supports per-asset strategy in "
                "{'naive_mm', 'inventory_mm', 'alpha_skew_mm'}, got "
                f"'{sym_cfg.strategy}'"
            )
        if (
            getattr(sym_cfg, "passive_offset_ticks", 0) != 0
            or getattr(sym_cfg, "vol_spread_mult", 0.0) != 0.0
            or getattr(sym_cfg, "min_spread_bps", 0.0) != 0.0
        ):
            raise ValueError(
                f"{sym}: portfolio_mm requires passive_offset_ticks=0, vol_spread_mult=0.0, "
                "and min_spread_bps=0.0 (use base_half_spread_bps / inventory_risk_aversion)"
            )

    if not math.isfinite(config.local_inv_weight) or config.local_inv_weight < 0.0:
        raise ValueError("local_inv_weight must be finite and non-negative")
    if not math.isfinite(config.portfolio_delta_weight) or config.portfolio_delta_weight < 0.0:
        raise ValueError("portfolio_delta_weight must be finite and non-negative")
    if not math.isfinite(config.max_portfolio_beta_delta_usd) or config.max_portfolio_beta_delta_usd <= 0.0:
        raise ValueError("max_portfolio_beta_delta_usd must be finite and positive")

    if not math.isfinite(config.hedge_trigger_usd) or config.hedge_trigger_usd <= 0.0:
        raise ValueError("hedge_trigger_usd must be finite and positive")
    if not math.isfinite(config.hedge_target_usd) or not (0.0 <= config.hedge_target_usd < config.hedge_trigger_usd):
        raise ValueError("hedge_target_usd must be finite and satisfy 0 <= hedge_target_usd < hedge_trigger_usd")
    if config.hedge_cooldown_ms < 0:
        raise ValueError("hedge_cooldown_ms must be non-negative")
    if not math.isfinite(config.hedge_taker_fee_bps) or config.hedge_taker_fee_bps < 0.0:
        raise ValueError("hedge_taker_fee_bps must be finite and non-negative")
    if config.hedge_latency_ms is not None and config.hedge_latency_ms < 0:
        raise ValueError("hedge_latency_ms must be None or non-negative")
    if config.hedge_max_clip_usd is not None and (
        not math.isfinite(config.hedge_max_clip_usd) or config.hedge_max_clip_usd <= 0.0
    ):
        raise ValueError("hedge_max_clip_usd must be None or finite positive")
    if config.hedge_max_walk_levels < 1:
        raise ValueError("hedge_max_walk_levels must be >= 1")

    if not math.isfinite(config.initial_capital) or config.initial_capital <= 0.0:
        raise ValueError("initial_capital must be finite and positive")
    if not math.isfinite(config.periods_per_year) or config.periods_per_year <= 0.0:
        raise ValueError("periods_per_year must be finite and positive")
    if config.equity_sample_interval_ms <= 0:
        raise ValueError("equity_sample_interval_ms must be positive")

    for sym, beta in config.betas.items():
        if not math.isfinite(beta):
            raise ValueError(f"beta for '{sym}' must be finite")
        if sym == config.hedge_symbol and abs(beta - 1.0) > 1e-12:
            raise ValueError(f"beta for hedge_symbol '{config.hedge_symbol}' must be 1.0")


def _extract_raw_stream(stream: RawTickStream | PreparedTickStream) -> RawTickStream:
    return stream.raw if isinstance(stream, PreparedTickStream) else stream


def estimate_causal_betas(
    streams: Mapping[str, RawTickStream | PreparedTickStream]
    | Sequence[Mapping[str, RawTickStream | PreparedTickStream]],
    *,
    hedge_symbol: str = "BTCUSDT",
    return_interval_ms: int = 60_000,
    cutoff_ts_ms: int | None = None,
    max_quote_age_ms: int | None = None,
    min_observations: int = 10,
    beta_clip: tuple[float, float] | None = None,
) -> CausalBetaEstimate:
    """Estimate strictly causal OLS mid-return betas against `hedge_symbol`.

    Accepts either a single session dict (`{symbol: stream}`) or a chronological sequence
    of past daily session dicts (e.g. dev days prior to holdout). Within each session,
    only quotes strictly prior to `cutoff_ts_ms` (`quote_ts_ms < cutoff_ts_ms`) are read;
    aligned simple mid-returns on a `return_interval_ms` grid are computed within each
    session (preventing cross-day boundary artifacts) and pooled for OLS:
        beta_s = Cov(r_s, r_h) / Var(r_h),   beta_{hedge_symbol} = 1.0.
    """
    if return_interval_ms <= 0:
        raise ValueError("return_interval_ms must be positive")
    if min_observations < 2:
        raise ValueError("min_observations must be >= 2")
    if max_quote_age_ms is not None and max_quote_age_ms < 0:
        raise ValueError("max_quote_age_ms must be None or non-negative")
    if beta_clip is not None and (
        not (math.isfinite(beta_clip[0]) and math.isfinite(beta_clip[1])) or beta_clip[0] > beta_clip[1]
    ):
        raise ValueError("beta_clip must be a finite (low, high) pair with low <= high")

    session_list: list[Mapping[str, RawTickStream | PreparedTickStream]] = (
        [streams] if isinstance(streams, Mapping) else list(streams)
    )
    if not session_list:
        raise ValueError("streams cannot be empty")

    all_symbols: list[str] = []
    seen_syms: set[str] = set()
    for sess in session_list:
        if hedge_symbol not in sess:
            raise ValueError(f"hedge_symbol '{hedge_symbol}' missing from session")
        for sym in sess:
            if sym not in seen_syms:
                seen_syms.add(sym)
                all_symbols.append(sym)

    pooled_r_h: dict[str, list[NDArray[np.float64]]] = {sym: [] for sym in all_symbols}
    pooled_r_s: dict[str, list[NDArray[np.float64]]] = {sym: [] for sym in all_symbols}
    train_start: int | None = None
    train_end: int | None = None

    for sess in session_list:
        h_raw = _extract_raw_stream(sess[hedge_symbol])
        validate_tick_stream(h_raw)
        h_ts = h_raw.quote_ts_ms
        h_bid = h_raw.bid
        h_ask = h_raw.ask
        if cutoff_ts_ms is not None:
            h_end_idx = int(np.searchsorted(h_ts, cutoff_ts_ms, side="left"))
            h_ts = h_ts[:h_end_idx]
            h_bid = h_bid[:h_end_idx]
            h_ask = h_ask[:h_end_idx]
        if len(h_ts) < 2:
            continue

        h_first = int(h_ts[0])
        h_last = int(h_ts[-1])
        train_start = h_first if train_start is None else min(train_start, h_first)
        train_end = h_last if train_end is None else max(train_end, h_last)

        for sym, sym_stream in sess.items():
            if sym == hedge_symbol:
                continue
            s_raw = _extract_raw_stream(sym_stream)
            validate_tick_stream(s_raw)
            s_ts = s_raw.quote_ts_ms
            s_bid = s_raw.bid
            s_ask = s_raw.ask
            if cutoff_ts_ms is not None:
                s_end_idx = int(np.searchsorted(s_ts, cutoff_ts_ms, side="left"))
                s_ts = s_ts[:s_end_idx]
                s_bid = s_bid[:s_end_idx]
                s_ask = s_ask[:s_end_idx]
            if len(s_ts) < 2:
                continue

            t0 = max(int(h_ts[0]), int(s_ts[0]))
            t1 = min(int(h_ts[-1]), int(s_ts[-1]))
            if cutoff_ts_ms is not None and t1 >= cutoff_ts_ms:
                t1 = cutoff_ts_ms - 1
            if t1 - t0 < return_interval_ms:
                continue

            grid = np.arange(t0, t1 + 1, return_interval_ms, dtype=np.int64)
            if len(grid) < 2:
                continue

            idx_h = np.searchsorted(h_ts, grid, side="right") - 1
            idx_s = np.searchsorted(s_ts, grid, side="right") - 1
            valid_pt = (idx_h >= 0) & (idx_s >= 0)
            if max_quote_age_ms is not None:
                age_h = grid - h_ts[np.maximum(idx_h, 0)]
                age_s = grid - s_ts[np.maximum(idx_s, 0)]
                valid_pt &= (age_h <= max_quote_age_ms) & (age_s <= max_quote_age_ms)

            valid_pair = valid_pt[1:] & valid_pt[:-1]
            if not bool(np.any(valid_pair)):
                continue

            mid_h = 0.5 * (h_bid[np.maximum(idx_h, 0)] + h_ask[np.maximum(idx_h, 0)])
            mid_s = 0.5 * (s_bid[np.maximum(idx_s, 0)] + s_ask[np.maximum(idx_s, 0)])

            rh = (mid_h[1:] - mid_h[:-1]) / mid_h[:-1]
            rs = (mid_s[1:] - mid_s[:-1]) / mid_s[:-1]
            mask = valid_pair & np.isfinite(rh) & np.isfinite(rs)
            if bool(np.any(mask)):
                pooled_r_h[sym].append(rh[mask])
                pooled_r_s[sym].append(rs[mask])

    betas: dict[str, float] = {}
    r_squared: dict[str, float] = {}
    correlations: dict[str, float] = {}
    n_observations: dict[str, int] = {}

    for sym in all_symbols:
        if sym == hedge_symbol:
            betas[sym] = 1.0
            r_squared[sym] = 1.0
            correlations[sym] = 1.0
            # Count anchor return observations across sessions.
            h_obs = 0
            for sess in session_list:
                h_raw = _extract_raw_stream(sess[hedge_symbol])
                h_ts = h_raw.quote_ts_ms
                if cutoff_ts_ms is not None:
                    h_ts = h_ts[: int(np.searchsorted(h_ts, cutoff_ts_ms, side="left"))]
                if len(h_ts) >= 2:
                    span = int(h_ts[-1]) - int(h_ts[0])
                    if span >= return_interval_ms:
                        h_obs += span // return_interval_ms
            n_observations[sym] = h_obs
            continue

        if not pooled_r_h[sym]:
            betas[sym] = 1.0
            r_squared[sym] = 0.0
            correlations[sym] = 0.0
            n_observations[sym] = 0
            continue

        rh_all = np.concatenate(pooled_r_h[sym])
        rs_all = np.concatenate(pooled_r_s[sym])
        n_obs = len(rh_all)
        n_observations[sym] = n_obs
        if n_obs < min_observations:
            betas[sym] = 1.0
            r_squared[sym] = 0.0
            correlations[sym] = 0.0
            continue

        rh_d = rh_all - float(np.mean(rh_all))
        rs_d = rs_all - float(np.mean(rs_all))
        var_h = float(np.dot(rh_d, rh_d))
        var_s = float(np.dot(rs_d, rs_d))
        if var_h <= 1e-24:
            betas[sym] = 1.0
            r_squared[sym] = 0.0
            correlations[sym] = 0.0
            continue

        cov_hs = float(np.dot(rh_d, rs_d))
        beta_val = cov_hs / var_h
        if beta_clip is not None:
            beta_val = max(beta_clip[0], min(beta_clip[1], beta_val))
        corr = cov_hs / math.sqrt(var_h * var_s) if var_s > 1e-24 else 0.0
        corr = max(-1.0, min(1.0, corr))
        betas[sym] = beta_val
        correlations[sym] = corr
        r_squared[sym] = corr * corr

    return CausalBetaEstimate(
        hedge_symbol=hedge_symbol,
        betas=betas,
        r_squared=r_squared,
        correlations=correlations,
        n_observations=n_observations,
        return_interval_ms=return_interval_ms,
        cutoff_ts_ms=cutoff_ts_ms,
        train_start_ts_ms=train_start,
        train_end_ts_ms=train_end,
    )


def _compute_taker_walk_price(
    *,
    side: int,
    qty: float,
    bid: float,
    ask: float,
    touch_qty: float,
    tick_size: float,
    max_walk_levels: int,
) -> float:
    """Conservative L1 touch + linear deeper-level walk VWAP for a taker market order.

    - Fits within L1 touch (`qty <= touch_qty`): executes cleanly at `ask` (buy) or `bid` (sell).
    - Exceeds L1 touch (`qty > touch_qty`): fills `touch_qty` at touch, then walks discrete
      levels spaced by `step = max(tick_size, ask - bid)` each holding `touch_qty` depth,
      capped at `max_walk_levels` deeper levels.
    """
    touch_px = ask if side > 0 else bid
    if qty <= 0.0:
        return touch_px
    step_px = max(tick_size, ask - bid)
    if touch_qty <= 1e-12:
        raw_px = touch_px + side * step_px
        return max(tick_size, raw_px)
    if qty <= touch_qty:
        return touch_px

    rem = qty - touch_qty
    notional = touch_qty * touch_px
    level = 1
    while rem > 1e-12 and level < max_walk_levels:
        take = touch_qty if rem > touch_qty else rem
        lvl_px = max(tick_size, touch_px + side * level * step_px)
        notional += take * lvl_px
        rem -= take
        level += 1
    if rem > 1e-12:
        cap_px = max(tick_size, touch_px + side * max_walk_levels * step_px)
        notional += rem * cap_px
    return notional / qty


@dataclass(slots=True)
class _AssetState:
    symbol: str
    idx: int
    beta: float
    config: MarketMakerConfig
    raw: RawTickStream
    prepared: PreparedTickStream

    # Native Python lists for fast hot-loop access
    q_ts_list: list[int]
    q_bid_list: list[float]
    q_ask_list: list[float]
    q_bq_list: list[float]
    q_aq_list: list[float]
    q_is_gap_list: list[bool]
    q_kept_list: list[int]
    n_q: int

    t_ts_list: list[int]
    t_px_list: list[float]
    t_qty_list: list[float]
    t_sell_list: list[bool]
    n_t: int

    s_ts_list: list[int]
    s_alpha_list: list[float]
    s_vol_list: list[float] | None
    n_s: int

    # Raw arrays & exact cancel-decay prefix arrays
    raw_q_ts: NDArray[np.int64]
    raw_bq_arr: NDArray[np.float64]
    raw_aq_arr: NDArray[np.float64]
    has_gaps: bool
    bid_zero_prefix: NDArray[np.int32]
    ask_zero_prefix: NDArray[np.int32]
    bid_log_prefix: NDArray[np.float64]
    ask_log_prefix: NDArray[np.float64]

    # Hoisted config parameters
    strategy_code: int
    quote_notional: float
    max_inv_notional: float
    tick_size: float
    tick_inv: float
    half_tick: float
    lot_size: float
    lot_inv: float
    maker_fee_rate: float
    taker_fee_rate: float
    order_lat: int
    cancel_lat: int
    q_scale: float
    cancel_frac: float
    quote_refresh_ms: int
    inv_skew_bps: float
    inv_gamma: float
    base_half_spread_bps: float
    alpha_weight: float
    alpha_thresh: float
    alpha_backoff_px: float
    pull_adverse: bool
    improve_touch: bool
    init_cap: float

    # Stream cursors
    iq: int = 0
    it: int = 0
    isig: int = 0
    next_q_ts: int = _INF_TS
    restored_raw_idx: int = -1  # dropped quote put back into the stream because an order is waiting to fill on it
    next_t_ts: int = _INF_TS
    next_s_ts: int = _INF_TS

    # Live market state
    has_quote: bool = False
    cur_bid: float = 0.0
    cur_ask: float = 0.0
    cur_bq: float = 0.0
    cur_aq: float = 0.0
    cur_mid: float = 0.0
    cur_alpha: float = 0.0
    cur_vol: float = 0.0
    cur_raw_idx: int = 0

    # Bid quote state
    bid_active: bool = False
    bid_price: float = 0.0
    bid_rem_qty: float = 0.0
    bid_queue: float = 0.0
    bid_last_lqty: float = -1.0
    bid_last_raw_idx: int = 0
    bid_decision_ts: int = -_INF_TS
    bid_had_fill: bool = False
    bid_cxl_flight: bool = False
    bid_cxl_ts: int = _INF_TS
    bid_pend_new: bool = False
    bid_pend_price: float = 0.0
    bid_pend_qty: float = 0.0
    bid_pend_dec_ts: int = -_INF_TS
    bid_pend_act_ts: int = _INF_TS
    bid_pend_cxl_ts: int = _INF_TS
    bid_last_ref_ts: int = -_INF_TS
    bid_ref_wake_ts: int = _INF_TS
    bid_trd_vol: float = 0.0

    # Ask quote state
    ask_active: bool = False
    ask_price: float = 0.0
    ask_rem_qty: float = 0.0
    ask_queue: float = 0.0
    ask_last_lqty: float = -1.0
    ask_last_raw_idx: int = 0
    ask_decision_ts: int = -_INF_TS
    ask_had_fill: bool = False
    ask_cxl_flight: bool = False
    ask_cxl_ts: int = _INF_TS
    ask_pend_new: bool = False
    ask_pend_price: float = 0.0
    ask_pend_qty: float = 0.0
    ask_pend_dec_ts: int = -_INF_TS
    ask_pend_act_ts: int = _INF_TS
    ask_pend_cxl_ts: int = _INF_TS
    ask_last_ref_ts: int = -_INF_TS
    ask_ref_wake_ts: int = _INF_TS
    ask_trd_vol: float = 0.0

    # Per-asset passive MM accounting & telemetry
    cash_delta: float = 0.0
    inv_qty: float = 0.0
    total_fees: float = 0.0
    spread_pnl: float = 0.0
    turnover: float = 0.0
    fills_total: int = 0
    bid_fills: int = 0
    ask_fills: int = 0
    quotes_submitted: int = 0
    quotes_activated: int = 0
    filled_quotes: int = 0
    post_only_rejections: int = 0
    cancels_sent: int = 0
    adverse_cancels_sent: int = 0
    fills_during_cxl: int = 0
    events_processed: int = 0

    peak_abs_inv_notional: float = 0.0
    abs_inv_time_integral: float = 0.0
    first_ts: int = 0
    prev_ts: int = 0
    seg_fees: float = 0.0
    seg_turnover: float = 0.0
    seg_high: float = 0.0
    seg_low: float = 0.0
    seg_drawdown: float = 0.0
    seg_rows: list[tuple[float, float, float, float, float]] = field(default_factory=list)
    cur_day_id: int = 0
    next_day_ts: int = 0
    day_start_equity: float = 0.0
    day_start_fees: float = 0.0
    day_start_turnover: float = 0.0
    daily_pnl_by_id: dict[int, float] = field(default_factory=dict)
    daily_fees_by_id: dict[int, tuple[float, float]] = field(default_factory=dict)
    cur_hour_id: int = 0
    next_hour_ts: int = 0
    hour_start_equity: float = 0.0
    hour_start_fees: float = 0.0
    hour_start_turnover: float = 0.0
    hourly_pnl: list[float] = field(default_factory=list)
    hourly_fees: list[tuple[float, float]] = field(default_factory=list)

    # Compact per-fill parallel lists
    f_ts: list[int] = field(default_factory=list)
    f_side: list[int] = field(default_factory=list)
    f_price: list[float] = field(default_factory=list)
    f_qty: list[float] = field(default_factory=list)
    f_mid: list[float] = field(default_factory=list)
    f_cxl_flag: list[bool] = field(default_factory=list)


@dataclass(frozen=True)
class _AssetBuffers:
    """Pre-materialized native Python lists & raw arrays reusable across portfolio modes."""

    raw: RawTickStream
    prepared: PreparedTickStream
    q_ts_list: list[int]
    q_bid_list: list[float]
    q_ask_list: list[float]
    q_bq_list: list[float]
    q_aq_list: list[float]
    q_is_gap_list: list[bool]
    q_kept_list: list[int]
    t_ts_list: list[int]
    t_px_list: list[float]
    t_qty_list: list[float]
    t_sell_list: list[bool]
    s_ts_list: list[int]
    s_alpha_list: list[float]
    s_vol_list: list[float] | None
    raw_q_ts: NDArray[np.int64]
    raw_bq_arr: NDArray[np.float64]
    raw_aq_arr: NDArray[np.float64]
    has_gaps: bool
    cancel_frac: float
    bid_zero_prefix: NDArray[np.int32]
    ask_zero_prefix: NDArray[np.int32]
    bid_log_prefix: NDArray[np.float64]
    ask_log_prefix: NDArray[np.float64]


def _build_asset_buffers(
    *,
    prepared: PreparedTickStream,
    signals: AlphaSignalStream | None,
    cancel_frac: float,
) -> _AssetBuffers:
    raw = prepared.raw
    raw_q_ts = np.ascontiguousarray(raw.quote_ts_ms, dtype=np.int64)
    raw_bq_arr = np.ascontiguousarray(raw.bid_qty, dtype=np.float64)
    raw_aq_arr = np.ascontiguousarray(raw.ask_qty, dtype=np.float64)
    n_raw_q = len(raw_q_ts)
    has_gaps = bool(np.any(prepared.is_coalesced_gap))
    if has_gaps and cancel_frac > 0.0:
        bid_factor = 1.0 - cancel_frac * prepared.raw_bid_drop_ratio
        ask_factor = 1.0 - cancel_frac * prepared.raw_ask_drop_ratio
        bid_zero_prefix = np.cumsum(bid_factor <= 1e-15, dtype=np.int32)
        ask_zero_prefix = np.cumsum(ask_factor <= 1e-15, dtype=np.int32)
        bid_log_prefix = np.cumsum(np.log(np.where(bid_factor > 1e-15, bid_factor, 1.0)))
        ask_log_prefix = np.cumsum(np.log(np.where(ask_factor > 1e-15, ask_factor, 1.0)))
    else:
        bid_zero_prefix = np.zeros(n_raw_q, dtype=np.int32)
        ask_zero_prefix = np.zeros(n_raw_q, dtype=np.int32)
        bid_log_prefix = np.zeros(n_raw_q, dtype=np.float64)
        ask_log_prefix = np.zeros(n_raw_q, dtype=np.float64)

    if signals is not None and len(signals.signal_ts_ms) > 0:
        s_ts_list: list[int] = signals.signal_ts_ms.tolist()
        s_alpha_list: list[float] = signals.alpha_bps.tolist()
        s_vol_list: list[float] | None = signals.vol_bps.tolist() if signals.vol_bps is not None else None
    else:
        s_ts_list = []
        s_alpha_list = []
        s_vol_list = None

    return _AssetBuffers(
        raw=raw,
        prepared=prepared,
        q_ts_list=prepared.quote_ts_ms.tolist(),
        q_bid_list=prepared.bid.tolist(),
        q_ask_list=prepared.ask.tolist(),
        q_bq_list=prepared.bid_qty.tolist(),
        q_aq_list=prepared.ask_qty.tolist(),
        q_is_gap_list=prepared.is_coalesced_gap.tolist(),
        q_kept_list=prepared.kept_indices.tolist(),
        t_ts_list=raw.trade_ts_ms.tolist(),
        t_px_list=raw.trade_price.tolist(),
        t_qty_list=raw.trade_qty.tolist(),
        t_sell_list=raw.trade_is_sell.tolist(),
        s_ts_list=s_ts_list,
        s_alpha_list=s_alpha_list,
        s_vol_list=s_vol_list,
        raw_q_ts=raw_q_ts,
        raw_bq_arr=raw_bq_arr,
        raw_aq_arr=raw_aq_arr,
        has_gaps=has_gaps,
        cancel_frac=cancel_frac,
        bid_zero_prefix=bid_zero_prefix,
        ask_zero_prefix=ask_zero_prefix,
        bid_log_prefix=bid_log_prefix,
        ask_log_prefix=ask_log_prefix,
    )


def _init_asset_state(
    *,
    symbol: str,
    idx: int,
    beta: float,
    config: MarketMakerConfig,
    prepared: PreparedTickStream,
    signals: AlphaSignalStream | None,
    buffers: _AssetBuffers | None = None,
) -> _AssetState:
    cancel_frac = config.cancel_ahead_fraction
    buf = (
        buffers
        if buffers is not None and abs(buffers.cancel_frac - cancel_frac) <= 1e-12
        else _build_asset_buffers(prepared=prepared, signals=signals, cancel_frac=cancel_frac)
    )
    q_ts_list = buf.q_ts_list
    n_q = len(q_ts_list)
    n_t = len(buf.t_ts_list)
    n_s = len(buf.s_ts_list)

    strategy_code = 0 if config.strategy == "naive_mm" else (1 if config.strategy == "inventory_mm" else 2)
    first_ts = q_ts_list[0]
    init_cap = config.initial_capital

    st = _AssetState(
        symbol=symbol,
        idx=idx,
        beta=beta,
        config=config,
        raw=buf.raw,
        prepared=buf.prepared,
        q_ts_list=q_ts_list,
        q_bid_list=buf.q_bid_list,
        q_ask_list=buf.q_ask_list,
        q_bq_list=buf.q_bq_list,
        q_aq_list=buf.q_aq_list,
        q_is_gap_list=buf.q_is_gap_list,
        q_kept_list=buf.q_kept_list,
        n_q=n_q,
        t_ts_list=buf.t_ts_list,
        t_px_list=buf.t_px_list,
        t_qty_list=buf.t_qty_list,
        t_sell_list=buf.t_sell_list,
        n_t=n_t,
        s_ts_list=buf.s_ts_list,
        s_alpha_list=buf.s_alpha_list,
        s_vol_list=buf.s_vol_list,
        n_s=n_s,
        raw_q_ts=buf.raw_q_ts,
        raw_bq_arr=buf.raw_bq_arr,
        raw_aq_arr=buf.raw_aq_arr,
        has_gaps=buf.has_gaps,
        bid_zero_prefix=buf.bid_zero_prefix,
        ask_zero_prefix=buf.ask_zero_prefix,
        bid_log_prefix=buf.bid_log_prefix,
        ask_log_prefix=buf.ask_log_prefix,
        strategy_code=strategy_code,
        quote_notional=config.quote_notional,
        max_inv_notional=config.max_inventory_notional,
        tick_size=config.tick_size,
        tick_inv=1.0 / config.tick_size,
        half_tick=0.5 * config.tick_size,
        lot_size=config.lot_size,
        lot_inv=1.0 / config.lot_size,
        maker_fee_rate=config.maker_fee_bps / 10_000.0,
        taker_fee_rate=config.taker_fee_bps / 10_000.0,
        order_lat=config.order_latency_ms,
        cancel_lat=config.cancel_latency_ms,
        q_scale=config.queue_position_scale,
        cancel_frac=cancel_frac,
        quote_refresh_ms=config.quote_refresh_ms,
        inv_skew_bps=config.inventory_skew_bps,
        inv_gamma=config.inventory_risk_aversion,
        base_half_spread_bps=config.base_half_spread_bps,
        alpha_weight=config.alpha_skew_weight,
        alpha_thresh=config.alpha_cancel_threshold_bps,
        alpha_backoff_px=config.alpha_backoff_ticks * config.tick_size,
        pull_adverse=config.pull_adverse_quote,
        improve_touch=config.improve_touch_on_alpha,
        init_cap=init_cap,
        next_q_ts=q_ts_list[0] if n_q > 0 else _INF_TS,
        next_t_ts=buf.t_ts_list[0] if n_t > 0 else _INF_TS,
        next_s_ts=buf.s_ts_list[0] if n_s > 0 else _INF_TS,
        first_ts=first_ts,
        prev_ts=first_ts,
        seg_high=init_cap,
        seg_low=init_cap,
        cur_day_id=first_ts // 86_400_000,
        next_day_ts=(first_ts // 86_400_000 + 1) * 86_400_000,
        day_start_equity=init_cap,
        cur_hour_id=first_ts // 3_600_000,
        next_hour_ts=(first_ts // 3_600_000 + 1) * 3_600_000,
        hour_start_equity=init_cap,
    )
    return st


def _asset_next_ext(st: _AssetState) -> tuple[int, int]:
    """Return earliest external (timestamp_ms, event_kind) for asset `st`."""
    ns = st.next_s_ts
    nt = st.next_t_ts
    nq = st.next_q_ts
    if ns <= nt and ns <= nq:
        return ns, 0
    if nt <= nq:
        return nt, 1
    return nq, 2


def _apply_raw_idx_decay(st: _AssetState, target_raw_idx: int) -> None:
    """Advance displayed size and exact multiplicative cancel decay to `target_raw_idx`."""
    if target_raw_idx <= st.cur_raw_idx:
        return
    cur_bq = float(st.raw_bq_arr[target_raw_idx])
    cur_aq = float(st.raw_aq_arr[target_raw_idx])
    st.cur_bq = cur_bq
    st.cur_aq = cur_aq
    st.cur_raw_idx = target_raw_idx
    ht = st.half_tick
    if st.bid_active and target_raw_idx > st.bid_last_raw_idx:
        diff_b = st.cur_bid - st.bid_price
        if -ht <= diff_b <= ht:
            if st.cancel_frac > 0.0:
                last_b = st.bid_last_raw_idx
                if int(st.bid_zero_prefix[target_raw_idx]) > int(st.bid_zero_prefix[last_b]):
                    st.bid_queue = 0.0
                else:
                    st.bid_queue *= math.exp(float(st.bid_log_prefix[target_raw_idx]) - float(st.bid_log_prefix[last_b]))
            st.bid_last_raw_idx = target_raw_idx
            st.bid_last_lqty = cur_bq
    if st.ask_active and target_raw_idx > st.ask_last_raw_idx:
        diff_a = st.cur_ask - st.ask_price
        if -ht <= diff_a <= ht:
            if st.cancel_frac > 0.0:
                last_a = st.ask_last_raw_idx
                if int(st.ask_zero_prefix[target_raw_idx]) > int(st.ask_zero_prefix[last_a]):
                    st.ask_queue = 0.0
                else:
                    st.ask_queue *= math.exp(float(st.ask_log_prefix[target_raw_idx]) - float(st.ask_log_prefix[last_a]))
            st.ask_last_raw_idx = target_raw_idx
            st.ask_last_lqty = cur_aq


def _sync_gap_for_timer(st: _AssetState, ev_ts: int) -> int:
    """Sync intra-gap raw depth for a timer wakeup at `ev_ts`; returns post-decision `r_right` index or -1."""
    timer_post_raw_idx = -1
    if st.has_gaps and st.iq < st.n_q and st.q_is_gap_list[st.iq]:
        lo = st.cur_raw_idx
        hi = st.q_kept_list[st.iq]
        if hi > lo + 1:
            raw_q_ts = st.raw_q_ts
            window = raw_q_ts[lo:hi]
            r_right = lo + int(window.searchsorted(ev_ts, "right")) - 1
            if r_right >= hi:
                r_right = hi - 1
            if r_right >= lo and int(raw_q_ts[r_right]) == ev_ts:
                r_left = lo + int(window.searchsorted(ev_ts, "left"))
                target_raw_idx = r_left
                if r_right > r_left:
                    timer_post_raw_idx = r_right
            else:
                target_raw_idx = r_right
            if target_raw_idx > lo:
                _apply_raw_idx_decay(st, target_raw_idx)
    return timer_post_raw_idx


def _sync_gap_for_cross_asset(st: _AssetState, ev_ts: int, *, inclusive: bool) -> None:
    """Sync intra-gap raw depth for a cross-asset wakeup strictly respecting `(ts, asset_idx)` ordering."""
    if not (st.has_quote and st.has_gaps and st.iq < st.n_q and st.q_is_gap_list[st.iq]):
        return
    lo = st.cur_raw_idx
    hi = st.q_kept_list[st.iq]
    if hi <= lo + 1:
        return
    window = st.raw_q_ts[lo:hi]
    target = lo + int(window.searchsorted(ev_ts, "right" if inclusive else "left")) - 1
    if target >= hi:
        target = hi - 1
    if target > lo:
        _apply_raw_idx_decay(st, target)


def _activate_bid(st: _AssetState, ev_ts: int, raw_idx: int) -> bool:
    """Activate pending bid; returns True if cancelled/rejected (caller should re-decide)."""
    st.bid_pend_new = False
    st.bid_pend_act_ts = _INF_TS
    if st.bid_pend_cxl_ts <= ev_ts:
        st.bid_pend_cxl_ts = _INF_TS
        return True
    if st.bid_pend_price >= st.cur_ask - 1e-12:
        st.post_only_rejections += 1
        st.bid_pend_cxl_ts = _INF_TS
        return True
    bp = st.bid_pend_price
    st.bid_active = True
    st.bid_price = bp
    st.bid_rem_qty = st.bid_pend_qty
    st.bid_decision_ts = st.bid_pend_dec_ts
    st.bid_had_fill = False
    st.bid_cxl_flight = st.bid_pend_cxl_ts < _INF_TS
    st.bid_cxl_ts = st.bid_pend_cxl_ts
    st.bid_pend_cxl_ts = _INF_TS
    st.bid_trd_vol = 0.0
    st.bid_last_raw_idx = raw_idx
    st.quotes_activated += 1
    diff = bp - st.cur_bid
    ht = st.half_tick
    if -ht <= diff <= ht:
        st.bid_queue = st.cur_bq * st.q_scale
        st.bid_last_lqty = st.cur_bq
    elif diff > ht:
        st.bid_queue = 0.0
        st.bid_last_lqty = 0.0
    else:
        st.bid_queue = st.cur_bq * st.q_scale
        st.bid_last_lqty = -1.0
    return False


def _activate_ask(st: _AssetState, ev_ts: int, raw_idx: int) -> bool:
    """Activate pending ask; returns True if cancelled/rejected (caller should re-decide)."""
    st.ask_pend_new = False
    st.ask_pend_act_ts = _INF_TS
    if st.ask_pend_cxl_ts <= ev_ts:
        st.ask_pend_cxl_ts = _INF_TS
        return True
    if st.ask_pend_price <= st.cur_bid + 1e-12:
        st.post_only_rejections += 1
        st.ask_pend_cxl_ts = _INF_TS
        return True
    ap = st.ask_pend_price
    st.ask_active = True
    st.ask_price = ap
    st.ask_rem_qty = st.ask_pend_qty
    st.ask_decision_ts = st.ask_pend_dec_ts
    st.ask_had_fill = False
    st.ask_cxl_flight = st.ask_pend_cxl_ts < _INF_TS
    st.ask_cxl_ts = st.ask_pend_cxl_ts
    st.ask_pend_cxl_ts = _INF_TS
    st.ask_trd_vol = 0.0
    st.ask_last_raw_idx = raw_idx
    st.quotes_activated += 1
    diff = ap - st.cur_ask
    ht = st.half_tick
    if -ht <= diff <= ht:
        st.ask_queue = st.cur_aq * st.q_scale
        st.ask_last_lqty = st.cur_aq
    elif diff < -ht:
        st.ask_queue = 0.0
        st.ask_last_lqty = 0.0
    else:
        st.ask_queue = st.cur_aq * st.q_scale
        st.ask_last_lqty = -1.0
    return False


def _decide_asset_quotes(
    st: _AssetState,
    ev_ts: int,
    *,
    portfolio_aware: bool,
    net_beta_delta_usd: float,
    local_inv_weight: float,
    portfolio_delta_weight: float,
    max_port_beta_delta: float,
    improve_touch_on_port_skew: bool,
) -> None:
    """Compute desired passive quotes and reconcile bid/ask state for one asset."""
    _floor = math.floor
    _ceil = math.ceil
    cur_bid = st.cur_bid
    cur_ask = st.cur_ask
    cur_mid = st.cur_mid
    max_inv = st.max_inv_notional
    tick_size = st.tick_size
    tick_inv = st.tick_inv
    half_tick = st.half_tick
    strat_code = st.strategy_code
    inv_notional = st.inv_qty * cur_mid
    adverse_bid = False
    adverse_ask = False

    if not portfolio_aware:
        # Exact single-asset `market_maker.py` decision logic.
        if strat_code == 0:
            shift_bps = 0.0
        elif strat_code == 1:
            q_frac = inv_notional / max_inv
            if q_frac > 1.0:
                q_frac = 1.0
            elif q_frac < -1.0:
                q_frac = -1.0
            shift_bps = -(st.inv_skew_bps + st.inv_gamma * st.cur_vol) * q_frac
        else:
            q_frac = inv_notional / max_inv
            if q_frac > 1.0:
                q_frac = 1.0
            elif q_frac < -1.0:
                q_frac = -1.0
            cur_alpha = st.cur_alpha
            shift_bps = -(st.inv_skew_bps + st.inv_gamma * st.cur_vol) * q_frac + st.alpha_weight * cur_alpha
            alpha_thresh = st.alpha_thresh
            if cur_alpha >= alpha_thresh:
                adverse_ask = True
            elif cur_alpha <= -alpha_thresh:
                adverse_bid = True

        desired_bid: float | None
        if inv_notional >= max_inv or (adverse_bid and st.pull_adverse):
            desired_bid = None
        else:
            bid_backoff_bps = st.base_half_spread_bps + (-shift_bps if shift_bps < 0.0 else 0.0)
            raw_bid = cur_bid * (1.0 - bid_backoff_bps * 1e-4)
            if adverse_bid and not st.pull_adverse and raw_bid > cur_bid - st.alpha_backoff_px:
                raw_bid = cur_bid - st.alpha_backoff_px
            if (
                st.improve_touch
                and strat_code == 2
                and adverse_ask
                and (cur_ask - cur_bid) >= 2.0 * tick_size - 1e-9
            ):
                raw_bid = cur_bid + tick_size
            snapped_bid = _floor(raw_bid * tick_inv + 1e-9) * tick_size
            if snapped_bid >= cur_ask - 1e-12:
                snapped_bid = _floor((cur_ask - tick_size) * tick_inv + 1e-9) * tick_size
            desired_bid = snapped_bid if snapped_bid > 0.0 else None

        desired_ask: float | None
        if inv_notional <= -max_inv or (adverse_ask and st.pull_adverse):
            desired_ask = None
        else:
            ask_backoff_bps = st.base_half_spread_bps + (shift_bps if shift_bps > 0.0 else 0.0)
            raw_ask = cur_ask * (1.0 + ask_backoff_bps * 1e-4)
            if adverse_ask and not st.pull_adverse and raw_ask < cur_ask + st.alpha_backoff_px:
                raw_ask = cur_ask + st.alpha_backoff_px
            if (
                st.improve_touch
                and strat_code == 2
                and adverse_bid
                and (cur_ask - cur_bid) >= 2.0 * tick_size - 1e-9
            ):
                raw_ask = cur_ask - tick_size
            snapped_ask = _ceil(raw_ask * tick_inv - 1e-9) * tick_size
            if snapped_ask <= cur_bid + 1e-12:
                snapped_ask = _ceil((cur_bid + tick_size) * tick_inv - 1e-9) * tick_size
            desired_ask = snapped_ask

        bid_room = max_inv - inv_notional
        ask_room = max_inv + inv_notional
    else:
        # Portfolio beta-aware skew & correlated macro risk capping.
        beta = st.beta
        eff_inv = local_inv_weight * inv_notional + portfolio_delta_weight * beta * net_beta_delta_usd
        q_frac = eff_inv / max_inv
        if q_frac > 1.0:
            q_frac = 1.0
        elif q_frac < -1.0:
            q_frac = -1.0
        shift_bps = -(st.inv_skew_bps + st.inv_gamma * st.cur_vol) * q_frac
        if strat_code >= 2:
            cur_alpha = st.cur_alpha
            shift_bps += st.alpha_weight * cur_alpha
            alpha_thresh = st.alpha_thresh
            if cur_alpha >= alpha_thresh:
                adverse_ask = True
            elif cur_alpha <= -alpha_thresh:
                adverse_bid = True

        # Portfolio beta cap check (respecting sign of beta).
        port_bid_capped = False
        port_ask_capped = False
        bid_room = max_inv - inv_notional
        ask_room = max_inv + inv_notional
        if beta > 1e-12:
            if net_beta_delta_usd >= max_port_beta_delta or eff_inv >= max_inv:
                port_bid_capped = True
            if net_beta_delta_usd <= -max_port_beta_delta or eff_inv <= -max_inv:
                port_ask_capped = True
            port_bid_room = (max_port_beta_delta - net_beta_delta_usd) / beta
            port_ask_room = (max_port_beta_delta + net_beta_delta_usd) / beta
            if port_bid_room < bid_room:
                bid_room = port_bid_room
            if port_ask_room < ask_room:
                ask_room = port_ask_room
        elif beta < -1e-12:
            abs_b = -beta
            if net_beta_delta_usd <= -max_port_beta_delta or eff_inv >= max_inv:
                port_bid_capped = True
            if net_beta_delta_usd >= max_port_beta_delta or eff_inv <= -max_inv:
                port_ask_capped = True
            port_bid_room = (max_port_beta_delta + net_beta_delta_usd) / abs_b
            port_ask_room = (max_port_beta_delta - net_beta_delta_usd) / abs_b
            if port_bid_room < bid_room:
                bid_room = port_bid_room
            if port_ask_room < ask_room:
                ask_room = port_ask_room

        spread_ge_2ticks = (cur_ask - cur_bid) >= 2.0 * tick_size - 1e-9

        if inv_notional >= max_inv or port_bid_capped or (adverse_bid and st.pull_adverse):
            desired_bid = None
        else:
            bid_backoff_bps = st.base_half_spread_bps - shift_bps
            if bid_backoff_bps < 0.0:
                bid_backoff_bps = 0.0
            raw_bid = cur_bid * (1.0 - bid_backoff_bps * 1e-4)
            if adverse_bid and not st.pull_adverse and raw_bid > cur_bid - st.alpha_backoff_px:
                raw_bid = cur_bid - st.alpha_backoff_px
            if spread_ge_2ticks and (
                (st.improve_touch and strat_code == 2 and adverse_ask)
                or (improve_touch_on_port_skew and q_frac <= -0.5 and not adverse_bid)
            ):
                raw_bid = cur_bid + tick_size
            snapped_bid = _floor(raw_bid * tick_inv + 1e-9) * tick_size
            if snapped_bid >= cur_ask - 1e-12:
                snapped_bid = _floor((cur_ask - tick_size) * tick_inv + 1e-9) * tick_size
            desired_bid = snapped_bid if snapped_bid > 0.0 else None

        if inv_notional <= -max_inv or port_ask_capped or (adverse_ask and st.pull_adverse):
            desired_ask = None
        else:
            ask_backoff_bps = st.base_half_spread_bps + shift_bps
            if ask_backoff_bps < 0.0:
                ask_backoff_bps = 0.0
            raw_ask = cur_ask * (1.0 + ask_backoff_bps * 1e-4)
            if adverse_ask and not st.pull_adverse and raw_ask < cur_ask + st.alpha_backoff_px:
                raw_ask = cur_ask + st.alpha_backoff_px
            if spread_ge_2ticks and (
                (st.improve_touch and strat_code == 2 and adverse_bid)
                or (improve_touch_on_port_skew and q_frac >= 0.5 and not adverse_ask)
            ):
                raw_ask = cur_ask - tick_size
            snapped_ask = _ceil(raw_ask * tick_inv - 1e-9) * tick_size
            if snapped_ask <= cur_bid + 1e-12:
                snapped_ask = _ceil((cur_bid + tick_size) * tick_inv - 1e-9) * tick_size
            desired_ask = snapped_ask

    refresh_ms = st.quote_refresh_ms
    cxl_lat = st.cancel_lat
    ord_lat = st.order_lat

    # Reconcile BID side
    st.bid_ref_wake_ts = _INF_TS
    if st.bid_active and not st.bid_cxl_flight:
        bp = st.bid_price
        if desired_bid is None or bp > desired_bid + half_tick:
            st.cancels_sent += 1
            if adverse_bid:
                st.adverse_cancels_sent += 1
            if cxl_lat == 0:
                st.bid_active = False
            else:
                st.bid_cxl_flight = True
                st.bid_cxl_ts = ev_ts + cxl_lat
        elif bp < desired_bid - half_tick:
            if ev_ts - st.bid_last_ref_ts >= refresh_ms:
                st.cancels_sent += 1
                if cxl_lat == 0:
                    st.bid_active = False
                else:
                    st.bid_cxl_flight = True
                    st.bid_cxl_ts = ev_ts + cxl_lat
            else:
                st.bid_ref_wake_ts = st.bid_last_ref_ts + refresh_ms

    if st.bid_pend_new and (desired_bid is None or st.bid_pend_price > desired_bid + half_tick):
        cxl_arrival = ev_ts + cxl_lat
        if cxl_arrival < st.bid_pend_cxl_ts:
            st.bid_pend_cxl_ts = cxl_arrival
            st.cancels_sent += 1
            if adverse_bid:
                st.adverse_cancels_sent += 1

    if desired_bid is not None and not st.bid_active and not st.bid_pend_new:
        if ev_ts - st.bid_last_ref_ts >= refresh_ms:
            bid_order_notional = st.quote_notional if st.quote_notional < bid_room else bid_room
            qty = (
                _floor((bid_order_notional / desired_bid) * st.lot_inv + 1e-12) * st.lot_size
                if bid_order_notional > 0.0
                else 0.0
            )
            if qty > 0.0:
                st.quotes_submitted += 1
                st.bid_last_ref_ts = ev_ts
                if ord_lat == 0:
                    if desired_bid >= cur_ask - 1e-12:
                        st.post_only_rejections += 1
                    else:
                        st.bid_active = True
                        st.bid_price = desired_bid
                        st.bid_rem_qty = qty
                        st.bid_decision_ts = ev_ts
                        st.bid_had_fill = False
                        st.bid_cxl_flight = False
                        st.bid_cxl_ts = _INF_TS
                        st.bid_trd_vol = 0.0
                        st.bid_last_raw_idx = st.cur_raw_idx
                        st.quotes_activated += 1
                        diff_b = desired_bid - cur_bid
                        if -half_tick <= diff_b <= half_tick:
                            st.bid_queue = st.cur_bq * st.q_scale
                            st.bid_last_lqty = st.cur_bq
                        elif diff_b > half_tick:
                            st.bid_queue = 0.0
                            st.bid_last_lqty = 0.0
                        else:
                            st.bid_queue = st.cur_bq * st.q_scale
                            st.bid_last_lqty = -1.0
                else:
                    st.bid_pend_new = True
                    st.bid_pend_price = desired_bid
                    st.bid_pend_qty = qty
                    st.bid_pend_dec_ts = ev_ts
                    st.bid_pend_act_ts = ev_ts + ord_lat
                    st.bid_pend_cxl_ts = _INF_TS
        else:
            st.bid_ref_wake_ts = st.bid_last_ref_ts + refresh_ms

    # Reconcile ASK side
    st.ask_ref_wake_ts = _INF_TS
    if st.ask_active and not st.ask_cxl_flight:
        ap = st.ask_price
        if desired_ask is None or ap < desired_ask - half_tick:
            st.cancels_sent += 1
            if adverse_ask:
                st.adverse_cancels_sent += 1
            if cxl_lat == 0:
                st.ask_active = False
            else:
                st.ask_cxl_flight = True
                st.ask_cxl_ts = ev_ts + cxl_lat
        elif ap > desired_ask + half_tick:
            if ev_ts - st.ask_last_ref_ts >= refresh_ms:
                st.cancels_sent += 1
                if cxl_lat == 0:
                    st.ask_active = False
                else:
                    st.ask_cxl_flight = True
                    st.ask_cxl_ts = ev_ts + cxl_lat
            else:
                st.ask_ref_wake_ts = st.ask_last_ref_ts + refresh_ms

    if st.ask_pend_new and (desired_ask is None or st.ask_pend_price < desired_ask - half_tick):
        cxl_arrival = ev_ts + cxl_lat
        if cxl_arrival < st.ask_pend_cxl_ts:
            st.ask_pend_cxl_ts = cxl_arrival
            st.cancels_sent += 1
            if adverse_ask:
                st.adverse_cancels_sent += 1

    if desired_ask is not None and not st.ask_active and not st.ask_pend_new:
        if ev_ts - st.ask_last_ref_ts >= refresh_ms:
            ask_order_notional = st.quote_notional if st.quote_notional < ask_room else ask_room
            qty = (
                _floor((ask_order_notional / desired_ask) * st.lot_inv + 1e-12) * st.lot_size
                if ask_order_notional > 0.0
                else 0.0
            )
            if qty > 0.0:
                st.quotes_submitted += 1
                st.ask_last_ref_ts = ev_ts
                if ord_lat == 0:
                    if desired_ask <= cur_bid + 1e-12:
                        st.post_only_rejections += 1
                    else:
                        st.ask_active = True
                        st.ask_price = desired_ask
                        st.ask_rem_qty = qty
                        st.ask_decision_ts = ev_ts
                        st.ask_had_fill = False
                        st.ask_cxl_flight = False
                        st.ask_cxl_ts = _INF_TS
                        st.ask_trd_vol = 0.0
                        st.ask_last_raw_idx = st.cur_raw_idx
                        st.quotes_activated += 1
                        diff_a = desired_ask - cur_ask
                        if -half_tick <= diff_a <= half_tick:
                            st.ask_queue = st.cur_aq * st.q_scale
                            st.ask_last_lqty = st.cur_aq
                        elif diff_a < -half_tick:
                            st.ask_queue = 0.0
                            st.ask_last_lqty = 0.0
                        else:
                            st.ask_queue = st.cur_aq * st.q_scale
                            st.ask_last_lqty = -1.0
                else:
                    st.ask_pend_new = True
                    st.ask_pend_price = desired_ask
                    st.ask_pend_qty = qty
                    st.ask_pend_dec_ts = ev_ts
                    st.ask_pend_act_ts = ev_ts + ord_lat
                    st.ask_pend_cxl_ts = _INF_TS
        else:
            st.ask_ref_wake_ts = st.ask_last_ref_ts + refresh_ms


def _compute_markout_curves_local(
    *,
    raw_quote_ts_ms: NDArray[np.int64],
    raw_bid: NDArray[np.float64],
    raw_ask: NDArray[np.float64],
    fill_ts_ms: NDArray[np.int64],
    fill_side: NDArray[np.int8],
    fill_price: NDArray[np.float64],
    fill_qty: NDArray[np.float64],
    fill_mid: NDArray[np.float64],
    horizons_ms: tuple[int, ...],
    maker_fee_bps: float,
) -> tuple[
    dict[int, float],
    dict[int, float],
    dict[int, float],
    dict[int, float],
    dict[int, int],
    NDArray[np.float64],
]:
    markout_bps: dict[int, float] = {}
    adverse_selection_bps: dict[int, float] = {}
    realized_spread_bps: dict[int, float] = {}
    net_realized_spread_bps: dict[int, float] = {}
    markout_counts: dict[int, int] = {}

    n_fills = len(fill_ts_ms)
    if n_fills == 0:
        for h in horizons_ms:
            markout_bps[h] = 0.0
            adverse_selection_bps[h] = 0.0
            realized_spread_bps[h] = 0.0
            net_realized_spread_bps[h] = 0.0
            markout_counts[h] = 0
        return (
            markout_bps,
            adverse_selection_bps,
            realized_spread_bps,
            net_realized_spread_bps,
            markout_counts,
            np.empty(0, dtype=np.float64),
        )

    side_f = fill_side.astype(np.float64)
    weights = fill_qty * fill_price
    half_spread_arr = side_f * (fill_mid - fill_price) / fill_price * 10_000.0
    max_quote_ts = int(raw_quote_ts_ms[-1])
    n_q = len(raw_quote_ts_ms)

    for h in horizons_ms:
        target_ts = fill_ts_ms + np.int64(h)
        valid = target_ts <= max_quote_ts
        count = int(np.sum(valid))
        markout_counts[h] = count
        if count == 0:
            markout_bps[h] = 0.0
            adverse_selection_bps[h] = 0.0
            realized_spread_bps[h] = 0.0
            net_realized_spread_bps[h] = 0.0
            continue

        idx_fut = np.clip(np.searchsorted(raw_quote_ts_ms, target_ts[valid], side="right") - 1, 0, n_q - 1)
        mid_fut = 0.5 * (raw_bid[idx_fut] + raw_ask[idx_fut])

        s_v = side_f[valid]
        fp_v = fill_price[valid]
        m0_v = fill_mid[valid]
        w_v = weights[valid]
        w_sum = float(np.sum(w_v))

        mo = s_v * (mid_fut - fp_v) / fp_v * 10_000.0
        adv = s_v * (m0_v - mid_fut) / fp_v * 10_000.0
        rs = half_spread_arr[valid] - adv

        if w_sum > 0.0:
            markout_bps[h] = float(np.sum(w_v * mo) / w_sum)
            adverse_selection_bps[h] = float(np.sum(w_v * adv) / w_sum)
            realized_spread_bps[h] = float(np.sum(w_v * rs) / w_sum)
        else:
            markout_bps[h] = float(np.mean(mo))
            adverse_selection_bps[h] = float(np.mean(adv))
            realized_spread_bps[h] = float(np.mean(rs))
        net_realized_spread_bps[h] = realized_spread_bps[h] - maker_fee_bps

    return (
        markout_bps,
        adverse_selection_bps,
        realized_spread_bps,
        net_realized_spread_bps,
        markout_counts,
        half_spread_arr,
    )


def _sharpe(values: list[float], *, periods_per_year: float = 365.0) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((val - mean) ** 2 for val in values) / (len(values) - 1)
    std = math.sqrt(max(0.0, variance))
    return mean / std * math.sqrt(periods_per_year) if std > 0.0 else 0.0


def _sample_variance(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return sum((val - mean) ** 2 for val in values) / (n - 1)


def _start_equity_stretch(st: _AssetState, equity: float) -> None:
    """Close the equity stretch that a maker fill ends and start the next one."""
    st.seg_rows.append((st.seg_fees, st.seg_turnover, st.seg_high, st.seg_low, st.seg_drawdown))
    st.seg_fees = st.total_fees
    st.seg_turnover = st.turnover
    st.seg_high = st.seg_low = equity
    st.seg_drawdown = 0.0


def _build_fee_path(
    hourly: Sequence[tuple[float, float]],
    daily_by_id: Mapping[int, tuple[float, float]],
    stretches: Sequence[tuple[float, float, float, float, float]],
    sampled: Sequence[tuple[float, float]] = (),
) -> MakerFeePath:
    return MakerFeePath(
        hourly=_fee_rows(hourly),
        daily={
            datetime.fromtimestamp(day_id * 86_400, tz=timezone.utc).date().isoformat(): booked
            for day_id, booked in sorted(daily_by_id.items())
        },
        sessions=(_fee_rows(stretches, 5),),
        sampled=_fee_rows(sampled),
    )


def _finalize_asset_result(
    st: _AssetState,
    *,
    return_fills: bool,
    elapsed_seconds: float,
) -> MarketMakerResult:
    cfg = st.config
    final_ts = st.prev_ts
    session_duration_ms = max(0, final_ts - st.first_ts)
    mean_abs_inv = (
        st.abs_inv_time_integral / session_duration_ms if session_duration_ms > 0 else abs(st.inv_qty * st.cur_mid)
    )
    final_inv_notional = st.inv_qty * st.cur_mid

    net_mtm_pnl = st.cash_delta + st.inv_qty * st.cur_mid
    gross_mtm_pnl = net_mtm_pnl + st.total_fees
    inventory_pnl = gross_mtm_pnl - st.spread_pnl

    flatten_cost = 0.0
    if cfg.flatten_at_end and abs(st.inv_qty) > 1e-12:
        flatten_price = st.cur_bid if st.inv_qty > 0.0 else st.cur_ask
        half_spread_slip = abs(st.inv_qty) * abs(st.cur_mid - flatten_price)
        flatten_fee = abs(st.inv_qty) * flatten_price * st.taker_fee_rate
        flatten_cost = half_spread_slip + flatten_fee
    net_flattened_pnl = net_mtm_pnl - flatten_cost

    final_equity = st.init_cap + net_flattened_pnl
    last_stretch = (
        st.seg_fees,
        st.seg_turnover,
        max(st.seg_high, final_equity),
        min(st.seg_low, final_equity),
        max(st.seg_drawdown, st.seg_high - final_equity),
    )
    day_fees = (st.total_fees - st.day_start_fees, st.turnover - st.day_start_turnover)
    hour_fees = (st.total_fees - st.hour_start_fees, st.turnover - st.hour_start_turnover)
    fee_path = _build_fee_path(
        [*st.hourly_fees, hour_fees], {**st.daily_fees_by_id, st.cur_day_id: day_fees}, [*st.seg_rows, last_stretch]
    )
    max_dd = fee_path.session_drawdown()

    daily_pnl_by_id = dict(st.daily_pnl_by_id)
    daily_pnl_by_id[st.cur_day_id] = daily_pnl_by_id.get(st.cur_day_id, 0.0) + (final_equity - st.day_start_equity)
    hourly_pnl = list(st.hourly_pnl)
    hourly_pnl.append(final_equity - st.hour_start_equity)

    daily_pnl = {
        datetime.fromtimestamp(day_id * 86_400, tz=timezone.utc).date().isoformat(): pnl
        for day_id, pnl in sorted(daily_pnl_by_id.items())
    }
    daily_returns = [pnl / st.init_cap for pnl in daily_pnl.values()]
    hourly_returns = [pnl / st.init_cap for pnl in hourly_pnl]

    gross_spread_bps = (st.spread_pnl / st.turnover * 10_000.0) if st.turnover > 0.0 else 0.0
    net_pnl_bps = (net_flattened_pnl / st.turnover * 10_000.0) if st.turnover > 0.0 else 0.0
    fill_rate = st.filled_quotes / st.quotes_activated if st.quotes_activated > 0 else 0.0

    fill_ts_arr = np.asarray(st.f_ts, dtype=np.int64)
    fill_side_arr = np.asarray(st.f_side, dtype=np.int8)
    fill_price_arr = np.asarray(st.f_price, dtype=np.float64)
    fill_qty_arr = np.asarray(st.f_qty, dtype=np.float64)
    fill_mid_arr = np.asarray(st.f_mid, dtype=np.float64)
    fill_cxl_arr = np.asarray(st.f_cxl_flag, dtype=np.bool_)

    (
        markout_bps,
        adverse_selection_bps,
        realized_spread_bps,
        net_realized_spread_bps,
        markout_counts,
        fill_half_spread_arr,
    ) = _compute_markout_curves_local(
        raw_quote_ts_ms=st.raw.quote_ts_ms,
        raw_bid=st.raw.bid,
        raw_ask=st.raw.ask,
        fill_ts_ms=fill_ts_arr,
        fill_side=fill_side_arr,
        fill_price=fill_price_arr,
        fill_qty=fill_qty_arr,
        fill_mid=fill_mid_arr,
        horizons_ms=cfg.markout_horizons_ms,
        maker_fee_bps=cfg.maker_fee_bps,
    )

    fill_records = (
        MarketMakerFillArrays(
            fill_ts_ms=fill_ts_arr,
            fill_side=fill_side_arr,
            fill_price=fill_price_arr,
            fill_qty=fill_qty_arr,
            fill_mid=fill_mid_arr,
            fill_half_spread_bps=fill_half_spread_arr,
            fill_during_cancel_flight=fill_cxl_arr,
        )
        if return_fills
        else None
    )

    return MarketMakerResult(
        strategy=cfg.strategy,
        fills_total=st.fills_total,
        bid_fills=st.bid_fills,
        ask_fills=st.ask_fills,
        quotes_submitted=st.quotes_submitted,
        quotes_activated=st.quotes_activated,
        post_only_rejections=st.post_only_rejections,
        cancels_sent=st.cancels_sent,
        adverse_cancels_sent=st.adverse_cancels_sent,
        fills_during_cancel_flight=st.fills_during_cxl,
        fill_rate=fill_rate,
        turnover_notional=st.turnover,
        gross_spread_captured_bps=gross_spread_bps,
        maker_fee_bps=cfg.maker_fee_bps,
        total_fees_usd=st.total_fees,
        spread_pnl_usd=st.spread_pnl,
        inventory_pnl_usd=inventory_pnl,
        gross_mtm_pnl_usd=gross_mtm_pnl,
        net_mtm_pnl_usd=net_mtm_pnl,
        flatten_cost_usd=flatten_cost,
        net_flattened_pnl_usd=net_flattened_pnl,
        net_pnl_bps_on_turnover=net_pnl_bps,
        final_inventory_qty=st.inv_qty,
        final_inventory_notional=final_inv_notional,
        peak_abs_inventory_notional=st.peak_abs_inv_notional,
        mean_abs_inventory_notional=mean_abs_inv,
        max_drawdown_usd=max_dd,
        max_drawdown_bps_on_capital=max_dd / st.init_cap * 10_000.0,
        daily_pnl=daily_pnl,
        hourly_pnl=hourly_pnl,
        daily_sharpe=_sharpe(daily_returns, periods_per_year=cfg.periods_per_year),
        hourly_sharpe=_sharpe(hourly_returns, periods_per_year=24.0 * cfg.periods_per_year),
        markout_bps=markout_bps,
        adverse_selection_bps=adverse_selection_bps,
        realized_spread_bps=realized_spread_bps,
        net_realized_spread_bps=net_realized_spread_bps,
        markout_counts=markout_counts,
        events_processed=st.events_processed,
        elapsed_seconds=elapsed_seconds,
        initial_capital=st.init_cap,
        session_duration_ms=session_duration_ms,
        fill_records=fill_records,
        fee_path=fee_path,
    )


def simulate_portfolio_market_maker(
    streams: Mapping[str, RawTickStream | PreparedTickStream],
    config: PortfolioMMConfig,
    signals: Mapping[str, AlphaSignalStream | None] | None = None,
    *,
    return_fills: bool = False,
) -> PortfolioMMResult:
    """Run synchronized multi-asset FIFO market-making with optional beta skew & BTC hedging.

    Modes:
    - `isolated_mm`: each asset quotes independently using only its own inventory (bit-for-bit
      identical per-asset execution and PnL to independent single-asset `simulate_market_maker`).
    - `portfolio_beta_skew_mm`: feeds `local_inv_weight * I_s + portfolio_delta_weight * beta_s * I_net`
      and portfolio net beta cap `max_portfolio_beta_delta_usd` into every asset's passive quoting.
    - `portfolio_btc_hedge_mm`: combines `portfolio_beta_skew_mm` with thresholded taker hedging
      on `config.hedge_symbol` whenever `|I_net(t)| > hedge_trigger_usd` (subject to cooldown,
      execution flight latency, L1 touch book-walking spread slippage, and taker fees).
    """
    return _simulate_portfolio_with_buffers(
        streams=streams,
        config=config,
        signals=signals,
        return_fills=return_fills,
        precomputed_buffers=None,
    )


def _simulate_portfolio_with_buffers(
    *,
    streams: Mapping[str, RawTickStream | PreparedTickStream],
    config: PortfolioMMConfig,
    signals: Mapping[str, AlphaSignalStream | None] | None,
    return_fills: bool,
    precomputed_buffers: Mapping[str, _AssetBuffers] | None,
) -> PortfolioMMResult:
    t0 = time.perf_counter()
    symbols = tuple(streams.keys())
    validate_portfolio_config(config, symbols)

    # Validate signal streams & prepare per-asset tick streams.
    assets: list[_AssetState] = []
    betas: dict[str, float] = {}
    for idx, sym in enumerate(symbols):
        sym_cfg = resolve_asset_config(config, sym)
        sym_sig = signals.get(sym) if signals is not None else None
        if sym_sig is not None:
            n_s = len(sym_sig.signal_ts_ms)
            if len(sym_sig.alpha_bps) != n_s:
                raise ValueError(f"{sym}: signal_ts_ms and alpha_bps must have identical length")
            if sym_sig.vol_bps is not None and len(sym_sig.vol_bps) != n_s:
                raise ValueError(f"{sym}: vol_bps must match signal_ts_ms length")
            if n_s > 1 and bool(np.any(sym_sig.signal_ts_ms[1:] < sym_sig.signal_ts_ms[:-1])):
                raise ValueError(f"{sym}: signal_ts_ms must be non-decreasing")

        stream_obj = streams[sym]
        if isinstance(stream_obj, PreparedTickStream):
            prepared = stream_obj
        else:
            prepared = prepare_tick_stream(stream_obj, sym_sig, coalesce_same_price=config.coalesce_same_price)

        beta_val = 1.0 if sym == config.hedge_symbol else float(config.betas.get(sym, 1.0))
        betas[sym] = beta_val
        assets.append(
            _init_asset_state(
                symbol=sym,
                idx=idx,
                beta=beta_val,
                config=sym_cfg,
                prepared=prepared,
                signals=sym_sig,
                buffers=precomputed_buffers.get(sym) if precomputed_buffers is not None else None,
            )
        )

    n_assets = len(assets)
    hedge_idx = symbols.index(config.hedge_symbol)
    hedge_st = assets[hedge_idx]
    hedge_lat = config.hedge_latency_ms if config.hedge_latency_ms is not None else hedge_st.order_lat
    hedge_taker_fee_rate = config.hedge_taker_fee_bps / 10_000.0
    hedge_trigger = config.hedge_trigger_usd
    hedge_target = config.hedge_target_usd
    hedge_cooldown = config.hedge_cooldown_ms
    hedge_max_clip = config.hedge_max_clip_usd
    hedge_max_walk = config.hedge_max_walk_levels

    portfolio_aware = config.mode != "isolated_mm"
    enable_hedging = config.mode == "portfolio_btc_hedge_mm"
    local_w = config.local_inv_weight
    port_w = config.portfolio_delta_weight
    max_port_beta = config.max_portfolio_beta_delta_usd
    improve_port = config.improve_touch_on_portfolio_skew
    port_init_cap = config.initial_capital
    sample_step_ms = config.equity_sample_interval_ms

    # Flat pre-computed candidate schedule arrays: updated ONLY when an asset steps or wakes.
    a_ext_ts: list[int] = [0] * n_assets
    a_ext_kind: list[int] = [2] * n_assets
    a_cand_ts: list[int] = [0] * n_assets
    a_cand_kind: list[int] = [2] * n_assets
    for i, st in enumerate(assets):
        ets, ekind = _asset_next_ext(st)
        a_ext_ts[i] = ets
        a_ext_kind[i] = ekind
        a_cand_ts[i] = ets
        a_cand_kind[i] = ekind

    # Hedge overlay state
    hedge_inv_qty = 0.0
    hedge_cash_delta_net = 0.0
    hedge_cash_mid = 0.0
    hedge_spread_cost = 0.0
    hedge_fee_total = 0.0
    hedge_turnover = 0.0
    hedge_trade_count = 0

    hedge_pend_active = False
    hedge_pend_side = 0
    hedge_pend_qty = 0.0
    hedge_pend_sub_ts = -_INF_TS
    hedge_pend_act_ts = _INF_TS
    last_hedge_submit_ts = -_INF_TS
    hedge_cooldown_wake_ts = _INF_TS

    hf_sub_ts: list[int] = []
    hf_exec_ts: list[int] = []
    hf_side: list[int] = []
    hf_qty: list[float] = []
    hf_px: list[float] = []
    hf_mid: list[float] = []
    hf_spread: list[float] = []
    hf_fee: list[float] = []
    hf_delta_before: list[float] = []
    hf_delta_after: list[float] = []

    # Synchronized portfolio-level exposure, equity, drawdown, and bucket PnL tracking.
    port_first_ts = min(st.first_ts for st in assets)
    port_prev_ts = port_first_ts
    # Equity extremes since the last maker fill on any asset.
    port_seg_fees = 0.0
    port_seg_turnover = 0.0
    port_seg_high = port_init_cap
    port_seg_low = port_init_cap
    port_seg_drawdown = 0.0
    port_seg_rows: list[tuple[float, float, float, float, float]] = []
    port_cur_day_id = port_first_ts // 86_400_000
    port_next_day_ts = (port_cur_day_id + 1) * 86_400_000
    port_day_start_equity = port_init_cap
    port_day_start_booked = (0.0, 0.0)
    port_daily_pnl_by_id: dict[int, float] = {}
    port_daily_fees_by_id: dict[int, tuple[float, float]] = {}
    port_cur_hour_id = port_first_ts // 3_600_000
    port_next_hour_ts = (port_cur_hour_id + 1) * 3_600_000
    port_hour_start_equity = port_init_cap
    port_hour_start_booked = (0.0, 0.0)
    port_hourly_pnl: list[float] = []
    port_hourly_fees: list[tuple[float, float]] = []

    peak_abs_gross_inv = 0.0
    abs_gross_inv_integral = 0.0
    peak_abs_net_beta = 0.0
    abs_net_beta_integral = 0.0

    net_beta_delta = 0.0
    gross_inv_usd = 0.0
    port_equity = port_init_cap

    sampled_ts: list[int] = [port_first_ts]
    sampled_eq: list[float] = [port_init_cap]
    sampled_delta: list[float] = [0.0]
    sampled_gross: list[float] = [0.0]
    sampled_fees: list[tuple[float, float]] = [(0.0, 0.0)]
    next_sample_ts = port_first_ts + sample_step_ms

    events_processed = 0
    is_three_assets = n_assets == 3

    def _recompute_portfolio_state() -> tuple[float, float, float]:
        net_d = 0.0
        gross_i = 0.0
        eq = port_init_cap + hedge_cash_delta_net
        for st_k in assets:
            eq += st_k.cash_delta
            tot_q = st_k.inv_qty + (hedge_inv_qty if st_k.idx == hedge_idx else 0.0)
            if tot_q != 0.0 and st_k.has_quote:
                notional_k = tot_q * st_k.cur_mid
                eq += notional_k
                net_d += st_k.beta * notional_k
                gross_i += notional_k if notional_k >= 0.0 else -notional_k
        return net_d, gross_i, eq

    def _maker_booked() -> tuple[float, float]:
        """Maker fees paid and maker turnover so far, across all assets."""
        return sum(st_k.total_fees for st_k in assets), sum(st_k.turnover for st_k in assets)

    def _update_portfolio_extrema() -> None:
        nonlocal port_seg_fees, port_seg_turnover, port_seg_high, port_seg_low, port_seg_drawdown
        nonlocal peak_abs_gross_inv, peak_abs_net_beta
        if gross_inv_usd > peak_abs_gross_inv:
            peak_abs_gross_inv = gross_inv_usd
        abs_d = net_beta_delta if net_beta_delta >= 0.0 else -net_beta_delta
        if abs_d > peak_abs_net_beta:
            peak_abs_net_beta = abs_d
        fees, turnover = _maker_booked()
        if turnover != port_seg_turnover:
            port_seg_rows.append((port_seg_fees, port_seg_turnover, port_seg_high, port_seg_low, port_seg_drawdown))
            port_seg_fees, port_seg_turnover = fees, turnover
            port_seg_high = port_seg_low = port_equity
            port_seg_drawdown = 0.0
        else:
            port_seg_drawdown = max(port_seg_drawdown, port_seg_high - port_equity)
            port_seg_high = max(port_seg_high, port_equity)
            port_seg_low = min(port_seg_low, port_equity)

    def _execute_due_hedge(ev_ts: int) -> bool:
        """Execute pending BTC taker hedge if due at `ev_ts`. Returns True if executed."""
        nonlocal hedge_pend_active, hedge_pend_act_ts, hedge_inv_qty
        nonlocal hedge_cash_delta_net, hedge_cash_mid, hedge_spread_cost, hedge_fee_total
        nonlocal hedge_turnover, hedge_trade_count, net_beta_delta, gross_inv_usd, port_equity

        if not (hedge_pend_active and hedge_pend_act_ts <= ev_ts):
            return False
        hedge_pend_active = False
        hedge_pend_act_ts = _INF_TS

        delta_before = net_beta_delta
        h_side = hedge_pend_side
        h_qty = hedge_pend_qty
        touch_qty = hedge_st.cur_aq if h_side > 0 else hedge_st.cur_bq
        exec_px = _compute_taker_walk_price(
            side=h_side,
            qty=h_qty,
            bid=hedge_st.cur_bid,
            ask=hedge_st.cur_ask,
            touch_qty=touch_qty,
            tick_size=hedge_st.tick_size,
            max_walk_levels=hedge_max_walk,
        )
        notional = h_qty * exec_px
        fee = notional * hedge_taker_fee_rate
        diff_px = exec_px - hedge_st.cur_mid
        spread_slip = h_qty * (diff_px if diff_px >= 0.0 else -diff_px)

        if h_side > 0:
            hedge_cash_delta_net -= notional + fee
            hedge_cash_mid -= h_qty * hedge_st.cur_mid
            hedge_inv_qty += h_qty
        else:
            hedge_cash_delta_net += notional - fee
            hedge_cash_mid += h_qty * hedge_st.cur_mid
            hedge_inv_qty -= h_qty

        hedge_spread_cost += spread_slip
        hedge_fee_total += fee
        hedge_turnover += notional
        hedge_trade_count += 1

        net_beta_delta, gross_inv_usd, port_equity = _recompute_portfolio_state()
        _update_portfolio_extrema()

        if return_fills:
            hf_sub_ts.append(hedge_pend_sub_ts)
            hf_exec_ts.append(ev_ts)
            hf_side.append(h_side)
            hf_qty.append(h_qty)
            hf_px.append(exec_px)
            hf_mid.append(hedge_st.cur_mid)
            hf_spread.append(spread_slip)
            hf_fee.append(fee)
            hf_delta_before.append(delta_before)
            hf_delta_after.append(net_beta_delta)
        return True

    def _maybe_submit_hedge(ev_ts: int) -> bool:
        """Check hedge trigger & cooldown at `ev_ts`. Returns True if executed immediately (latency==0)."""
        nonlocal hedge_pend_active, hedge_pend_side, hedge_pend_qty, hedge_pend_sub_ts
        nonlocal hedge_pend_act_ts, last_hedge_submit_ts, hedge_cooldown_wake_ts

        hedge_cooldown_wake_ts = _INF_TS
        if not enable_hedging or not hedge_st.has_quote or hedge_pend_active:
            return False
        abs_d = net_beta_delta if net_beta_delta >= 0.0 else -net_beta_delta
        if abs_d <= hedge_trigger:
            return False
        if ev_ts - last_hedge_submit_ts < hedge_cooldown:
            hedge_cooldown_wake_ts = last_hedge_submit_ts + hedge_cooldown
            return False

        reduction_usd = abs_d - hedge_target
        if hedge_max_clip is not None and reduction_usd > hedge_max_clip:
            reduction_usd = hedge_max_clip
        if reduction_usd <= 0.0 or hedge_st.cur_mid <= 0.0:
            return False

        qty = math.floor((reduction_usd / hedge_st.cur_mid) * hedge_st.lot_inv + 1e-12) * hedge_st.lot_size
        if qty <= 0.0:
            return False

        side = -1 if net_beta_delta > 0.0 else 1
        last_hedge_submit_ts = ev_ts
        hedge_pend_active = True
        hedge_pend_side = side
        hedge_pend_qty = qty
        hedge_pend_sub_ts = ev_ts
        hedge_pend_act_ts = ev_ts + hedge_lat
        if hedge_lat == 0:
            if best_asset not in (-1, hedge_idx):
                # Another asset triggered this hedge, so first apply the coalesced depth updates it would have seen.
                _sync_gap_for_cross_asset(hedge_st, ev_ts, inclusive=hedge_idx < best_asset)
            return _execute_due_hedge(ev_ts)
        return False

    def _wake_all_assets(ev_ts: int, trigger_idx: int) -> None:
        """Re-evaluate all other assets after a fill or hedge changes portfolio net beta delta."""
        for other in assets:
            oi = other.idx
            if oi == trigger_idx or not other.has_quote:
                continue
            _sync_gap_for_cross_asset(other, ev_ts, inclusive=(oi < trigger_idx))
            _decide_asset_quotes(
                other,
                ev_ts,
                portfolio_aware=True,
                net_beta_delta_usd=net_beta_delta,
                local_inv_weight=local_w,
                portfolio_delta_weight=port_w,
                max_port_beta_delta=max_port_beta,
                improve_touch_on_port_skew=improve_port,
            )
            e_ts_o = a_ext_ts[oi]
            if e_ts_o < _INF_TS:
                t_o = other.bid_cxl_ts
                if other.ask_cxl_ts < t_o:
                    t_o = other.ask_cxl_ts
                if other.bid_pend_act_ts < t_o:
                    t_o = other.bid_pend_act_ts
                if other.ask_pend_act_ts < t_o:
                    t_o = other.ask_pend_act_ts
                if other.bid_ref_wake_ts < t_o:
                    t_o = other.bid_ref_wake_ts
                if other.ask_ref_wake_ts < t_o:
                    t_o = other.ask_ref_wake_ts
                if t_o < e_ts_o:
                    a_cand_ts[oi] = t_o
                    a_cand_kind[oi] = 3
                else:
                    a_cand_ts[oi] = e_ts_o
                    a_cand_kind[oi] = a_ext_kind[oi]

    _exp = math.exp

    # --- Main Chronological Multi-Asset Event Loop ---
    while True:
        if is_three_assets:
            c0 = a_cand_ts[0]
            c1 = a_cand_ts[1]
            c2 = a_cand_ts[2]
            if c0 <= c1:
                if c0 <= c2:
                    best_ts = c0
                    best_asset = 0
                else:
                    best_ts = c2
                    best_asset = 2
            elif c1 <= c2:
                best_ts = c1
                best_asset = 1
            else:
                best_ts = c2
                best_asset = 2
            best_kind = a_cand_kind[best_asset]
        else:
            best_ts = _INF_TS
            best_asset = -1
            best_kind = 3
            for idx in range(n_assets):
                c_ts = a_cand_ts[idx]
                if c_ts < best_ts:
                    best_ts = c_ts
                    best_asset = idx
                    best_kind = a_cand_kind[idx]

        if best_ts >= _INF_TS:
            break

        if enable_hedging:
            h_timer = hedge_pend_act_ts if hedge_pend_act_ts < hedge_cooldown_wake_ts else hedge_cooldown_wake_ts
            if h_timer < best_ts or (h_timer == best_ts and hedge_idx < best_asset):
                best_ts = h_timer
                best_asset = -1
                best_kind = 4

        ev_ts = best_ts
        events_processed += 1

        # Advance portfolio-level continuous-time integrals, bucket PnL, and downsampled curve.
        if ev_ts > port_prev_ts:
            dt_port = ev_ts - port_prev_ts
            abs_gross_inv_integral += gross_inv_usd * dt_port
            abs_nb = net_beta_delta if net_beta_delta >= 0.0 else -net_beta_delta
            abs_net_beta_integral += abs_nb * dt_port
            if gross_inv_usd > peak_abs_gross_inv:
                peak_abs_gross_inv = gross_inv_usd
            if abs_nb > peak_abs_net_beta:
                peak_abs_net_beta = abs_nb

            if ev_ts >= next_sample_ts:
                while ev_ts >= next_sample_ts:
                    sampled_ts.append(next_sample_ts)
                    sampled_eq.append(port_equity)
                    sampled_delta.append(net_beta_delta)
                    sampled_gross.append(gross_inv_usd)
                    sampled_fees.append(_maker_booked())
                    next_sample_ts += sample_step_ms

            if ev_ts >= port_next_day_ts:
                p_day = ev_ts // 86_400_000
                port_daily_pnl_by_id[port_cur_day_id] = port_daily_pnl_by_id.get(port_cur_day_id, 0.0) + (
                    port_equity - port_day_start_equity
                )
                booked = _maker_booked()
                port_daily_fees_by_id[port_cur_day_id] = (
                    booked[0] - port_day_start_booked[0],
                    booked[1] - port_day_start_booked[1],
                )
                port_day_start_booked = booked
                port_day_start_equity = port_equity
                port_cur_day_id = p_day
                port_next_day_ts = (p_day + 1) * 86_400_000

            if ev_ts >= port_next_hour_ts:
                p_hour = ev_ts // 3_600_000
                port_hourly_pnl.append(port_equity - port_hour_start_equity)
                booked = _maker_booked()
                port_hourly_fees.append((booked[0] - port_hour_start_booked[0], booked[1] - port_hour_start_booked[1]))
                port_hour_start_booked = booked
                port_hour_start_equity = port_equity
                port_cur_hour_id = p_hour
                port_next_hour_ts = (p_hour + 1) * 3_600_000

            port_prev_ts = ev_ts

        # --- Portfolio Hedge Timer Event (ev_kind == 4) ---
        if best_kind == 4:
            timer_post_h = _sync_gap_for_timer(hedge_st, ev_ts)
            executed = _execute_due_hedge(ev_ts)
            if executed:
                if _maybe_submit_hedge(ev_ts):
                    executed = True
            elif ev_ts >= hedge_cooldown_wake_ts:
                hedge_cooldown_wake_ts = _INF_TS
                executed = _maybe_submit_hedge(ev_ts)
            if executed:
                _decide_asset_quotes(
                    hedge_st,
                    ev_ts,
                    portfolio_aware=True,
                    net_beta_delta_usd=net_beta_delta,
                    local_inv_weight=local_w,
                    portfolio_delta_weight=port_w,
                    max_port_beta_delta=max_port_beta,
                    improve_touch_on_port_skew=improve_port,
                )
                e_ts_h = a_ext_ts[hedge_idx]
                if e_ts_h < _INF_TS:
                    t_h = hedge_st.bid_cxl_ts
                    if hedge_st.ask_cxl_ts < t_h:
                        t_h = hedge_st.ask_cxl_ts
                    if hedge_st.bid_pend_act_ts < t_h:
                        t_h = hedge_st.bid_pend_act_ts
                    if hedge_st.ask_pend_act_ts < t_h:
                        t_h = hedge_st.ask_pend_act_ts
                    if hedge_st.bid_ref_wake_ts < t_h:
                        t_h = hedge_st.bid_ref_wake_ts
                    if hedge_st.ask_ref_wake_ts < t_h:
                        t_h = hedge_st.ask_ref_wake_ts
                    if t_h < e_ts_h:
                        a_cand_ts[hedge_idx] = t_h
                        a_cand_kind[hedge_idx] = 3
                    else:
                        a_cand_ts[hedge_idx] = e_ts_h
                        a_cand_kind[hedge_idx] = a_ext_kind[hedge_idx]
                _wake_all_assets(ev_ts, hedge_idx)
            if timer_post_h > hedge_st.cur_raw_idx:
                _apply_raw_idx_decay(hedge_st, timer_post_h)
            continue

        # --- Per-Asset Event (best_asset >= 0, best_kind in {0, 1, 2, 3}) ---
        st = assets[best_asset]
        st.events_processed += 1

        if st.has_quote and ev_ts > st.prev_ts:
            dt = ev_ts - st.prev_ts
            inv_n_now = st.inv_qty * st.cur_mid
            abs_inv_now = inv_n_now if inv_n_now >= 0.0 else -inv_n_now
            st.abs_inv_time_integral += abs_inv_now * dt
            if abs_inv_now > st.peak_abs_inv_notional:
                st.peak_abs_inv_notional = abs_inv_now
            st.prev_ts = ev_ts

            if ev_ts >= st.next_day_ts:
                day_id = ev_ts // 86_400_000
                eq_now = st.init_cap + st.cash_delta + inv_n_now
                st.daily_pnl_by_id[st.cur_day_id] = st.daily_pnl_by_id.get(st.cur_day_id, 0.0) + (
                    eq_now - st.day_start_equity
                )
                st.daily_fees_by_id[st.cur_day_id] = (
                    st.total_fees - st.day_start_fees,
                    st.turnover - st.day_start_turnover,
                )
                st.day_start_equity = eq_now
                st.day_start_fees = st.total_fees
                st.day_start_turnover = st.turnover
                st.cur_day_id = day_id
                st.next_day_ts = (day_id + 1) * 86_400_000
            if ev_ts >= st.next_hour_ts:
                hour_id = ev_ts // 3_600_000
                eq_now = st.init_cap + st.cash_delta + inv_n_now
                st.hourly_pnl.append(eq_now - st.hour_start_equity)
                st.hourly_fees.append((st.total_fees - st.hour_start_fees, st.turnover - st.hour_start_turnover))
                st.hour_start_equity = eq_now
                st.hour_start_fees = st.total_fees
                st.hour_start_turnover = st.turnover
                st.cur_hour_id = hour_id
                st.next_hour_ts = (hour_id + 1) * 3_600_000

        if best_kind == 3:
            timer_post_raw_idx = _sync_gap_for_timer(st, ev_ts)
        else:
            timer_post_raw_idx = -1
            if best_kind == 0:
                # Preserve exact lossless parity even when a PreparedTickStream was built with signals=None
                # or a different signal grid: sync strictly prior (< ev_ts) raw quote depth & cancel decay.
                _sync_gap_for_cross_asset(st, ev_ts, inclusive=False)

        # Step 1: Due exchange-side cancels & new-order activations for `st`
        run_decision = (best_kind == 3) or (
            st.has_quote and (ev_ts >= st.bid_ref_wake_ts or ev_ts >= st.ask_ref_wake_ts)
        )
        if st.bid_active and st.bid_cxl_flight and ev_ts >= st.bid_cxl_ts:
            st.bid_active = False
            st.bid_cxl_flight = False
            st.bid_cxl_ts = _INF_TS
            run_decision = st.has_quote
        if st.ask_active and st.ask_cxl_flight and ev_ts >= st.ask_cxl_ts:
            st.ask_active = False
            st.ask_cxl_flight = False
            st.ask_cxl_ts = _INF_TS
            run_decision = st.has_quote

        if (
            st.bid_pend_new
            and st.has_quote
            and (st.bid_pend_act_ts < ev_ts or (best_kind != 2 and st.bid_pend_act_ts == ev_ts))
        ):
            _activate_bid(st, ev_ts, st.cur_raw_idx)
            run_decision = True
        if (
            st.ask_pend_new
            and st.has_quote
            and (st.ask_pend_act_ts < ev_ts or (best_kind != 2 and st.ask_pend_act_ts == ev_ts))
        ):
            _activate_ask(st, ev_ts, st.cur_raw_idx)
            run_decision = True

        had_fill = False
        port_price_dirty = False
        crossed_port_cap = False

        # Step 2: Process event by kind
        if best_kind == 0:
            isig = st.isig
            st.cur_alpha = st.s_alpha_list[isig]
            if st.s_vol_list is not None:
                st.cur_vol = st.s_vol_list[isig]
            isig += 1
            st.isig = isig
            ns = st.s_ts_list[isig] if isig < st.n_s else _INF_TS
            st.next_s_ts = ns
            nt = st.next_t_ts
            nq = st.next_q_ts
            if ns <= nt and ns <= nq:
                a_ext_ts[best_asset] = ns
                a_ext_kind[best_asset] = 0
            elif nt <= nq:
                a_ext_ts[best_asset] = nt
                a_ext_kind[best_asset] = 1
            else:
                a_ext_ts[best_asset] = nq
                a_ext_kind[best_asset] = 2
            run_decision = st.has_quote
        elif best_kind == 1:
            it = st.it
            t_px = st.t_px_list[it]
            t_qty = st.t_qty_list[it]
            t_sell = st.t_sell_list[it]
            it += 1
            st.it = it
            nt = st.t_ts_list[it] if it < st.n_t else _INF_TS
            st.next_t_ts = nt
            ns = st.next_s_ts
            nq = st.next_q_ts
            if ns <= nt and ns <= nq:
                a_ext_ts[best_asset] = ns
                a_ext_kind[best_asset] = 0
            elif nt <= nq:
                a_ext_ts[best_asset] = nt
                a_ext_kind[best_asset] = 1
            else:
                a_ext_ts[best_asset] = nq
                a_ext_kind[best_asset] = 2

            if st.has_quote and t_qty > 0.0:
                ht = st.half_tick
                if st.bid_active and ev_ts > st.bid_decision_ts:
                    bp = st.bid_price
                    fill_qty = 0.0
                    if t_px < bp - 1e-12:
                        st.bid_queue = 0.0
                        fill_qty = st.bid_rem_qty
                        st.bid_rem_qty = 0.0
                    elif t_sell:
                        diff_t = t_px - bp
                        if -ht <= diff_t <= ht:
                            st.bid_trd_vol += t_qty
                            bq = st.bid_queue
                            if t_qty <= bq:
                                st.bid_queue = bq - t_qty
                            else:
                                avail = t_qty - bq
                                st.bid_queue = 0.0
                                fill_qty = avail if avail < st.bid_rem_qty else st.bid_rem_qty
                                st.bid_rem_qty -= fill_qty
                    if fill_qty > 1e-12:
                        notional = fill_qty * bp
                        fee = notional * st.maker_fee_rate
                        st.cash_delta -= notional + fee
                        st.inv_qty += fill_qty
                        st.total_fees += fee
                        st.turnover += notional
                        st.spread_pnl += fill_qty * (st.cur_mid - bp)
                        st.fills_total += 1
                        st.bid_fills += 1
                        if not st.bid_had_fill:
                            st.bid_had_fill = True
                            st.filled_quotes += 1
                        if st.bid_cxl_flight:
                            st.fills_during_cxl += 1
                        st.f_ts.append(ev_ts)
                        st.f_side.append(1)
                        st.f_price.append(bp)
                        st.f_qty.append(fill_qty)
                        st.f_mid.append(st.cur_mid)
                        st.f_cxl_flag.append(st.bid_cxl_flight)
                        if st.bid_rem_qty <= 1e-12:
                            st.bid_active = False
                            st.bid_cxl_flight = False
                            st.bid_cxl_ts = _INF_TS
                        inv_n = st.inv_qty * st.cur_mid
                        abs_inv_now = inv_n if inv_n >= 0.0 else -inv_n
                        if abs_inv_now > st.peak_abs_inv_notional:
                            st.peak_abs_inv_notional = abs_inv_now
                        eq_now = st.init_cap + st.cash_delta + inv_n
                        _start_equity_stretch(st, eq_now)
                        run_decision = True
                        had_fill = True

                if st.ask_active and ev_ts > st.ask_decision_ts:
                    ap = st.ask_price
                    fill_qty = 0.0
                    if t_px > ap + 1e-12:
                        st.ask_queue = 0.0
                        fill_qty = st.ask_rem_qty
                        st.ask_rem_qty = 0.0
                    elif not t_sell:
                        diff_t = t_px - ap
                        if -ht <= diff_t <= ht:
                            st.ask_trd_vol += t_qty
                            aq = st.ask_queue
                            if t_qty <= aq:
                                st.ask_queue = aq - t_qty
                            else:
                                avail = t_qty - aq
                                st.ask_queue = 0.0
                                fill_qty = avail if avail < st.ask_rem_qty else st.ask_rem_qty
                                st.ask_rem_qty -= fill_qty
                    if fill_qty > 1e-12:
                        notional = fill_qty * ap
                        fee = notional * st.maker_fee_rate
                        st.cash_delta += notional - fee
                        st.inv_qty -= fill_qty
                        st.total_fees += fee
                        st.turnover += notional
                        st.spread_pnl += fill_qty * (ap - st.cur_mid)
                        st.fills_total += 1
                        st.ask_fills += 1
                        if not st.ask_had_fill:
                            st.ask_had_fill = True
                            st.filled_quotes += 1
                        if st.ask_cxl_flight:
                            st.fills_during_cxl += 1
                        st.f_ts.append(ev_ts)
                        st.f_side.append(-1)
                        st.f_price.append(ap)
                        st.f_qty.append(fill_qty)
                        st.f_mid.append(st.cur_mid)
                        st.f_cxl_flag.append(st.ask_cxl_flight)
                        if st.ask_rem_qty <= 1e-12:
                            st.ask_active = False
                            st.ask_cxl_flight = False
                            st.ask_cxl_ts = _INF_TS
                        inv_n = st.inv_qty * st.cur_mid
                        abs_inv_now = inv_n if inv_n >= 0.0 else -inv_n
                        if abs_inv_now > st.peak_abs_inv_notional:
                            st.peak_abs_inv_notional = abs_inv_now
                        eq_now = st.init_cap + st.cash_delta + inv_n
                        _start_equity_stretch(st, eq_now)
                        run_decision = True
                        had_fill = True
        elif best_kind == 2:
            iq = st.iq
            if st.restored_raw_idx >= 0:
                raw_idx = st.restored_raw_idx
                st.restored_raw_idx = -1
                new_bid = st.cur_bid
                new_ask = st.cur_ask
                new_bq = float(st.raw_bq_arr[raw_idx])
                new_aq = float(st.raw_aq_arr[raw_idx])
                is_gap = True
                same_ms = st.raw_q_ts[raw_idx : st.q_kept_list[iq]]
                timer_post_raw_idx = raw_idx + int(same_ms.searchsorted(ev_ts, "right")) - 1
            else:
                new_bid = st.q_bid_list[iq]
                new_ask = st.q_ask_list[iq]
                new_bq = st.q_bq_list[iq]
                new_aq = st.q_aq_list[iq]
                is_gap = st.q_is_gap_list[iq]
                raw_idx = st.q_kept_list[iq]
                iq += 1
                st.iq = iq
            nq = st.q_ts_list[iq] if iq < st.n_q else _INF_TS
            st.next_q_ts = nq
            ns = st.next_s_ts
            nt = st.next_t_ts
            if ns <= nt and ns <= nq:
                a_ext_ts[best_asset] = ns
                a_ext_kind[best_asset] = 0
            elif nt <= nq:
                a_ext_ts[best_asset] = nt
                a_ext_kind[best_asset] = 1
            else:
                a_ext_ts[best_asset] = nq
                a_ext_kind[best_asset] = 2

            # If multiple unchanged-price raw quotes share exact timestamp ev_ts at the end of a coalesced gap,
            # process the first quote at ev_ts (r_left) before activations/hedges/decisions, then apply
            # remaining same-ms quotes through raw_idx via timer_post_raw_idx (exact uncoalesced parity).
            if is_gap and raw_idx > st.cur_raw_idx + 1 and int(st.raw_q_ts[raw_idx - 1]) == ev_ts:
                lo_g = st.cur_raw_idx + 1
                r_left = lo_g + int(st.raw_q_ts[lo_g : raw_idx + 1].searchsorted(ev_ts, "left"))
                if r_left < raw_idx:
                    timer_post_raw_idx = raw_idx
                    raw_idx = r_left
                    new_bq = float(st.raw_bq_arr[r_left])
                    new_aq = float(st.raw_aq_arr[r_left])

            old_mid = st.cur_mid
            was_has_quote = st.has_quote
            price_changed = (not was_has_quote) or (new_bid != st.cur_bid) or (new_ask != st.cur_ask)
            new_mid = 0.5 * (new_bid + new_ask)
            st.cur_bid = new_bid
            st.cur_ask = new_ask
            st.cur_bq = new_bq
            st.cur_aq = new_aq
            st.cur_mid = new_mid
            st.cur_raw_idx = raw_idx
            st.has_quote = True

            if price_changed:
                if st.inv_qty != 0.0:
                    inv_n = st.inv_qty * new_mid
                    abs_inv_now = inv_n if inv_n >= 0.0 else -inv_n
                    if abs_inv_now > st.peak_abs_inv_notional:
                        st.peak_abs_inv_notional = abs_inv_now
                    eq_now = st.init_cap + st.cash_delta + inv_n
                    if eq_now > st.seg_high:
                        st.seg_high = eq_now
                    else:
                        if st.seg_high - eq_now > st.seg_drawdown:
                            st.seg_drawdown = st.seg_high - eq_now
                        if eq_now < st.seg_low:
                            st.seg_low = eq_now
                tot_q_a = st.inv_qty + (hedge_inv_qty if best_asset == hedge_idx else 0.0)
                if tot_q_a != 0.0 and was_has_quote:
                    d_mid = new_mid - old_mid
                    if d_mid != 0.0:
                        prev_abs_delta = net_beta_delta if net_beta_delta >= 0.0 else -net_beta_delta
                        d_val = tot_q_a * d_mid
                        port_equity += d_val
                        net_beta_delta += st.beta * d_val
                        old_n = tot_q_a * old_mid
                        new_n = tot_q_a * new_mid
                        gross_inv_usd += (new_n if new_n >= 0.0 else -new_n) - (old_n if old_n >= 0.0 else -old_n)
                        if gross_inv_usd > peak_abs_gross_inv:
                            peak_abs_gross_inv = gross_inv_usd
                        new_abs_delta = net_beta_delta if net_beta_delta >= 0.0 else -net_beta_delta
                        if new_abs_delta > peak_abs_net_beta:
                            peak_abs_net_beta = new_abs_delta
                        if port_equity > port_seg_high:
                            port_seg_high = port_equity
                        else:
                            if port_seg_high - port_equity > port_seg_drawdown:
                                port_seg_drawdown = port_seg_high - port_equity
                            if port_equity < port_seg_low:
                                port_seg_low = port_equity
                        if portfolio_aware and (
                            (prev_abs_delta < max_port_beta <= new_abs_delta)
                            or (prev_abs_delta >= max_port_beta > new_abs_delta)
                        ):
                            crossed_port_cap = True
                        port_price_dirty = True

            ht = st.half_tick
            # Evolve resting bid queue & check opposite-touch cross
            if st.bid_active:
                bp = st.bid_price
                if ev_ts > st.bid_decision_ts and new_ask <= bp + 1e-12:
                    fill_qty = st.bid_rem_qty
                    st.bid_rem_qty = 0.0
                    st.bid_queue = 0.0
                    notional = fill_qty * bp
                    fee = notional * st.maker_fee_rate
                    st.cash_delta -= notional + fee
                    st.inv_qty += fill_qty
                    st.total_fees += fee
                    st.turnover += notional
                    st.spread_pnl += fill_qty * (new_mid - bp)
                    st.fills_total += 1
                    st.bid_fills += 1
                    if not st.bid_had_fill:
                        st.bid_had_fill = True
                        st.filled_quotes += 1
                    if st.bid_cxl_flight:
                        st.fills_during_cxl += 1
                    st.f_ts.append(ev_ts)
                    st.f_side.append(1)
                    st.f_price.append(bp)
                    st.f_qty.append(fill_qty)
                    st.f_mid.append(new_mid)
                    st.f_cxl_flag.append(st.bid_cxl_flight)
                    st.bid_active = False
                    st.bid_cxl_flight = False
                    st.bid_cxl_ts = _INF_TS
                    inv_n = st.inv_qty * new_mid
                    abs_inv_now = inv_n if inv_n >= 0.0 else -inv_n
                    if abs_inv_now > st.peak_abs_inv_notional:
                        st.peak_abs_inv_notional = abs_inv_now
                    eq_now = st.init_cap + st.cash_delta + inv_n
                    _start_equity_stretch(st, eq_now)
                    had_fill = True
                elif raw_idx > st.bid_last_raw_idx:
                    diff_b = new_bid - bp
                    if diff_b < -ht:
                        st.bid_queue = 0.0
                        st.bid_last_lqty = 0.0
                        st.bid_last_raw_idx = raw_idx
                    elif diff_b <= ht:
                        if is_gap:
                            if st.cancel_frac > 0.0:
                                last_b = st.bid_last_raw_idx
                                if int(st.bid_zero_prefix[raw_idx]) > int(st.bid_zero_prefix[last_b]):
                                    st.bid_queue = 0.0
                                else:
                                    st.bid_queue *= _exp(
                                        float(st.bid_log_prefix[raw_idx]) - float(st.bid_log_prefix[last_b])
                                    )
                        elif st.bid_last_lqty > 1e-12:
                            non_trd_drop = (st.bid_last_lqty - new_bq) - st.bid_trd_vol
                            if non_trd_drop > 0.0:
                                dr = non_trd_drop / st.bid_last_lqty
                                if dr > 1.0:
                                    dr = 1.0
                                st.bid_queue *= 1.0 - st.cancel_frac * dr
                        elif st.bid_last_lqty < 0.0:
                            cap_q = new_bq * st.q_scale
                            if st.bid_queue > cap_q:
                                st.bid_queue = cap_q
                        st.bid_last_lqty = new_bq
                        st.bid_last_raw_idx = raw_idx
            st.bid_trd_vol = 0.0

            # Evolve resting ask queue & check opposite-touch cross
            if st.ask_active:
                ap = st.ask_price
                if ev_ts > st.ask_decision_ts and new_bid >= ap - 1e-12:
                    fill_qty = st.ask_rem_qty
                    st.ask_rem_qty = 0.0
                    st.ask_queue = 0.0
                    notional = fill_qty * ap
                    fee = notional * st.maker_fee_rate
                    st.cash_delta += notional - fee
                    st.inv_qty -= fill_qty
                    st.total_fees += fee
                    st.turnover += notional
                    st.spread_pnl += fill_qty * (ap - new_mid)
                    st.fills_total += 1
                    st.ask_fills += 1
                    if not st.ask_had_fill:
                        st.ask_had_fill = True
                        st.filled_quotes += 1
                    if st.ask_cxl_flight:
                        st.fills_during_cxl += 1
                    st.f_ts.append(ev_ts)
                    st.f_side.append(-1)
                    st.f_price.append(ap)
                    st.f_qty.append(fill_qty)
                    st.f_mid.append(new_mid)
                    st.f_cxl_flag.append(st.ask_cxl_flight)
                    st.ask_active = False
                    st.ask_cxl_flight = False
                    st.ask_cxl_ts = _INF_TS
                    inv_n = st.inv_qty * new_mid
                    abs_inv_now = inv_n if inv_n >= 0.0 else -inv_n
                    if abs_inv_now > st.peak_abs_inv_notional:
                        st.peak_abs_inv_notional = abs_inv_now
                    eq_now = st.init_cap + st.cash_delta + inv_n
                    _start_equity_stretch(st, eq_now)
                    had_fill = True
                elif raw_idx > st.ask_last_raw_idx:
                    diff_a = new_ask - ap
                    if diff_a > ht:
                        st.ask_queue = 0.0
                        st.ask_last_lqty = 0.0
                        st.ask_last_raw_idx = raw_idx
                    elif diff_a >= -ht:
                        if is_gap:
                            if st.cancel_frac > 0.0:
                                last_a = st.ask_last_raw_idx
                                if int(st.ask_zero_prefix[raw_idx]) > int(st.ask_zero_prefix[last_a]):
                                    st.ask_queue = 0.0
                                else:
                                    st.ask_queue *= _exp(
                                        float(st.ask_log_prefix[raw_idx]) - float(st.ask_log_prefix[last_a])
                                    )
                        elif st.ask_last_lqty > 1e-12:
                            non_trd_drop = (st.ask_last_lqty - new_aq) - st.ask_trd_vol
                            if non_trd_drop > 0.0:
                                dr = non_trd_drop / st.ask_last_lqty
                                if dr > 1.0:
                                    dr = 1.0
                                st.ask_queue *= 1.0 - st.cancel_frac * dr
                        elif st.ask_last_lqty < 0.0:
                            cap_q = new_aq * st.q_scale
                            if st.ask_queue > cap_q:
                                st.ask_queue = cap_q
                        st.ask_last_lqty = new_aq
                        st.ask_last_raw_idx = raw_idx
            st.ask_trd_vol = 0.0

            # Activate orders whose exact arrival timestamp equals this quote update
            if st.bid_pend_new and st.bid_pend_act_ts == ev_ts:
                _activate_bid(st, ev_ts, raw_idx)
                run_decision = True
            if st.ask_pend_new and st.ask_pend_act_ts == ev_ts:
                _activate_ask(st, ev_ts, raw_idx)
                run_decision = True

            if (
                price_changed
                or had_fill
                or (not st.bid_active and not st.bid_pend_new)
                or (not st.ask_active and not st.ask_pend_new)
            ):
                run_decision = True

        # Exact portfolio recompute on fills (eliminates floating-point drift; price ticks handled O(1) inline above).
        hedge_executed_here = False
        if had_fill:
            prev_abs_delta = net_beta_delta if net_beta_delta >= 0.0 else -net_beta_delta
            net_beta_delta, gross_inv_usd, port_equity = _recompute_portfolio_state()
            _update_portfolio_extrema()
            new_abs_delta = net_beta_delta if net_beta_delta >= 0.0 else -net_beta_delta
            if portfolio_aware and (
                (prev_abs_delta < max_port_beta <= new_abs_delta)
                or (prev_abs_delta >= max_port_beta > new_abs_delta)
            ):
                crossed_port_cap = True

        # Execute due hedge arriving at exact same timestamp as hedge_symbol event (after quote update).
        if enable_hedging and best_asset == hedge_idx and hedge_pend_active and hedge_pend_act_ts <= ev_ts:
            hedge_executed_here = _execute_due_hedge(ev_ts)
            if hedge_executed_here:
                run_decision = True

        # Check BTC hedge trigger whenever delta breaches threshold or cooldown expired on hedge_symbol.
        if (
            enable_hedging
            and not hedge_pend_active
            and (
                (
                    (had_fill or port_price_dirty)
                    and (net_beta_delta > hedge_trigger or net_beta_delta < -hedge_trigger)
                )
                or (best_asset == hedge_idx and ev_ts >= hedge_cooldown_wake_ts)
            )
            and _maybe_submit_hedge(ev_ts)
        ):
            hedge_executed_here = True
            run_decision = True

        # Step 3: Strategy quoting & cancel/replace decision for `st`
        if run_decision and st.has_quote:
            _decide_asset_quotes(
                st,
                ev_ts,
                portfolio_aware=portfolio_aware,
                net_beta_delta_usd=net_beta_delta,
                local_inv_weight=local_w,
                portfolio_delta_weight=port_w,
                max_port_beta_delta=max_port_beta,
                improve_touch_on_port_skew=improve_port,
            )

        # A zero-latency order can be crossed by a later quote in its own millisecond. It fills on the next quote
        # after that millisecond, even one that repeats the price, so put that quote back if it was dropped.
        if (
            best_kind == 2
            and st.config.order_latency_ms == 0
            and st.iq < st.n_q
            and st.q_is_gap_list[st.iq]
            and (
                (st.bid_active and st.cur_ask <= st.bid_price + 1e-12)
                or (st.ask_active and st.cur_bid >= st.ask_price - 1e-12)
            )
        ):
            next_kept = st.q_kept_list[st.iq]
            lo = st.cur_raw_idx + 1
            first_later = lo + int(st.raw_q_ts[lo:next_kept].searchsorted(ev_ts, "right"))
            if first_later < next_kept:
                st.restored_raw_idx = first_later
                st.next_q_ts = int(st.raw_q_ts[first_later])
                if st.next_q_ts < a_ext_ts[best_asset]:
                    a_ext_ts[best_asset] = st.next_q_ts
                    a_ext_kind[best_asset] = 2

        # Update pre-computed next candidate timestamp/kind for `best_asset`
        e_ts_cur = a_ext_ts[best_asset]
        if e_ts_cur >= _INF_TS:
            a_cand_ts[best_asset] = _INF_TS
            a_cand_kind[best_asset] = 3
        elif st.has_quote:
            t_cur = st.bid_cxl_ts
            if st.ask_cxl_ts < t_cur:
                t_cur = st.ask_cxl_ts
            if st.bid_pend_act_ts < t_cur:
                t_cur = st.bid_pend_act_ts
            if st.ask_pend_act_ts < t_cur:
                t_cur = st.ask_pend_act_ts
            if st.bid_ref_wake_ts < t_cur:
                t_cur = st.bid_ref_wake_ts
            if st.ask_ref_wake_ts < t_cur:
                t_cur = st.ask_ref_wake_ts
            if t_cur < e_ts_cur:
                a_cand_ts[best_asset] = t_cur
                a_cand_kind[best_asset] = 3
            else:
                a_cand_ts[best_asset] = e_ts_cur
                a_cand_kind[best_asset] = a_ext_kind[best_asset]
        else:
            a_cand_ts[best_asset] = e_ts_cur
            a_cand_kind[best_asset] = a_ext_kind[best_asset]

        # Apply remaining dropped raw quotes sharing exact timestamp ev_ts.
        if timer_post_raw_idx > st.cur_raw_idx:
            _apply_raw_idx_decay(st, timer_post_raw_idx)

        # In portfolio-aware modes, wake all other assets immediately when fills, hedges, or cap breaches shift delta.
        if portfolio_aware and (had_fill or hedge_executed_here or crossed_port_cap):
            _wake_all_assets(ev_ts, best_asset)

    # --- Post-Loop Exact Portfolio & Per-Asset Accounting ---
    elapsed = time.perf_counter() - t0
    asset_results: dict[str, MarketMakerResult] = {
        st.symbol: _finalize_asset_result(st, return_fills=return_fills, elapsed_seconds=elapsed) for st in assets
    }

    net_beta_delta, gross_inv_usd, port_equity = _recompute_portfolio_state()
    _update_portfolio_extrema()

    total_mm_gross_mtm = sum(r.gross_mtm_pnl_usd for r in asset_results.values())
    total_maker_fees = sum(r.total_fees_usd for r in asset_results.values())
    total_mm_turnover = sum(r.turnover_notional for r in asset_results.values())

    hedge_gross_mtm = hedge_cash_mid + hedge_inv_qty * hedge_st.cur_mid
    total_hedge_cost = hedge_spread_cost + hedge_fee_total
    total_gross_mtm = total_mm_gross_mtm + hedge_gross_mtm
    total_net_mtm = total_gross_mtm - total_maker_fees - total_hedge_cost

    # Netted end-of-session flatten cost across true combined positions (MM + hedge overlay).
    final_net_inv_qty: dict[str, float] = {}
    final_net_inv_notional: dict[str, float] = {}
    total_flatten_cost = 0.0
    for st in assets:
        tot_q = st.inv_qty + (hedge_inv_qty if st.idx == hedge_idx else 0.0)
        final_net_inv_qty[st.symbol] = tot_q
        final_net_inv_notional[st.symbol] = tot_q * st.cur_mid
        if config.flatten_at_end and abs(tot_q) > 1e-12:
            flatten_px = st.cur_bid if tot_q > 0.0 else st.cur_ask
            half_spread_slip = abs(tot_q) * abs(st.cur_mid - flatten_px)
            flatten_fee = abs(tot_q) * flatten_px * st.taker_fee_rate
            total_flatten_cost += half_spread_slip + flatten_fee

    total_net_flattened = total_net_mtm - total_flatten_cost
    final_port_equity = port_init_cap + total_net_flattened
    port_seg_rows.append(
        (
            port_seg_fees,
            port_seg_turnover,
            max(port_seg_high, final_port_equity),
            min(port_seg_low, final_port_equity),
            max(port_seg_drawdown, port_seg_high - final_port_equity),
        )
    )

    port_daily_pnl_by_id[port_cur_day_id] = port_daily_pnl_by_id.get(port_cur_day_id, 0.0) + (
        final_port_equity - port_day_start_equity
    )
    port_hourly_pnl.append(final_port_equity - port_hour_start_equity)
    booked = _maker_booked()
    port_daily_fees_by_id[port_cur_day_id] = (booked[0] - port_day_start_booked[0], booked[1] - port_day_start_booked[1])
    port_hourly_fees.append((booked[0] - port_hour_start_booked[0], booked[1] - port_hour_start_booked[1]))

    # Append terminal snapshot to downsampled curves.
    if port_prev_ts > sampled_ts[-1] or abs(final_port_equity - sampled_eq[-1]) > 1e-12:
        sampled_ts.append(port_prev_ts)
        sampled_eq.append(final_port_equity)
        sampled_delta.append(net_beta_delta)
        sampled_gross.append(gross_inv_usd)
        sampled_fees.append(booked)
    fee_path = _build_fee_path(port_hourly_fees, port_daily_fees_by_id, port_seg_rows, sampled_fees)
    port_max_drawdown = fee_path.session_drawdown()

    port_daily_pnl = {
        datetime.fromtimestamp(day_id * 86_400, tz=timezone.utc).date().isoformat(): pnl
        for day_id, pnl in sorted(port_daily_pnl_by_id.items())
    }
    port_daily_returns = [pnl / port_init_cap for pnl in port_daily_pnl.values()]
    port_hourly_returns = [pnl / port_init_cap for pnl in port_hourly_pnl]

    session_duration_ms = max(0, port_prev_ts - port_first_ts)
    mean_abs_gross = abs_gross_inv_integral / session_duration_ms if session_duration_ms > 0 else gross_inv_usd
    mean_abs_beta = abs_net_beta_integral / session_duration_ms if session_duration_ms > 0 else abs(net_beta_delta)
    total_turnover = total_mm_turnover + hedge_turnover
    total_net_bps = (total_net_flattened / total_turnover * 10_000.0) if total_turnover > 0.0 else 0.0

    hourly_var = _sample_variance(port_hourly_pnl)
    hourly_std = math.sqrt(max(0.0, hourly_var))

    hedge_fills = (
        HedgeFillArrays(
            submit_ts_ms=np.asarray(hf_sub_ts, dtype=np.int64),
            exec_ts_ms=np.asarray(hf_exec_ts, dtype=np.int64),
            side=np.asarray(hf_side, dtype=np.int8),
            qty=np.asarray(hf_qty, dtype=np.float64),
            exec_price=np.asarray(hf_px, dtype=np.float64),
            mid_price=np.asarray(hf_mid, dtype=np.float64),
            spread_cost_usd=np.asarray(hf_spread, dtype=np.float64),
            fee_usd=np.asarray(hf_fee, dtype=np.float64),
            net_beta_delta_before_usd=np.asarray(hf_delta_before, dtype=np.float64),
            net_beta_delta_after_usd=np.asarray(hf_delta_after, dtype=np.float64),
        )
        if return_fills
        else None
    )

    return PortfolioMMResult(
        mode=config.mode,
        symbols=symbols,
        hedge_symbol=config.hedge_symbol,
        betas=betas,
        asset_results=asset_results,
        total_mm_gross_mtm_pnl_usd=total_mm_gross_mtm,
        hedge_gross_mtm_pnl_usd=hedge_gross_mtm,
        total_gross_mtm_pnl_usd=total_gross_mtm,
        total_maker_fees_usd=total_maker_fees,
        hedge_spread_cost_usd=hedge_spread_cost,
        hedge_fee_usd=hedge_fee_total,
        total_hedge_cost_usd=total_hedge_cost,
        total_net_mtm_pnl_usd=total_net_mtm,
        total_flatten_cost_usd=total_flatten_cost,
        total_net_flattened_pnl_usd=total_net_flattened,
        total_net_pnl_usd=total_net_flattened,
        total_mm_turnover_usd=total_mm_turnover,
        hedge_trade_count=hedge_trade_count,
        hedge_turnover_usd=hedge_turnover,
        total_turnover_usd=total_turnover,
        total_net_pnl_bps_on_turnover=total_net_bps,
        peak_abs_gross_inventory_usd=peak_abs_gross_inv,
        mean_abs_gross_inventory_usd=mean_abs_gross,
        peak_abs_net_beta_delta_usd=peak_abs_net_beta,
        mean_abs_net_beta_delta_usd=mean_abs_beta,
        final_net_inventory_qty=final_net_inv_qty,
        final_net_inventory_notional_usd=final_net_inv_notional,
        final_hedge_qty=hedge_inv_qty,
        final_hedge_notional_usd=hedge_inv_qty * hedge_st.cur_mid,
        final_net_beta_delta_usd=net_beta_delta,
        portfolio_max_drawdown_usd=port_max_drawdown,
        portfolio_max_drawdown_bps_on_capital=port_max_drawdown / port_init_cap * 10_000.0,
        portfolio_hourly_pnl=port_hourly_pnl,
        portfolio_daily_pnl=port_daily_pnl,
        portfolio_hourly_sharpe=_sharpe(port_hourly_returns, periods_per_year=24.0 * config.periods_per_year),
        portfolio_daily_sharpe=_sharpe(port_daily_returns, periods_per_year=config.periods_per_year),
        portfolio_hourly_pnl_std_usd=hourly_std,
        portfolio_hourly_pnl_variance_usd2=hourly_var,
        initial_capital=port_init_cap,
        session_duration_ms=session_duration_ms,
        events_processed=events_processed,
        elapsed_seconds=elapsed,
        hedge_fills=hedge_fills,
        sampled_ts_ms=tuple(sampled_ts),
        sampled_equity_usd=tuple(sampled_eq),
        sampled_net_beta_delta_usd=tuple(sampled_delta),
        sampled_gross_inventory_usd=tuple(sampled_gross),
        fee_path=fee_path,
    )


def _pnl_variance_for_comparison(result: PortfolioMMResult) -> float:
    if len(result.portfolio_hourly_pnl) >= 2:
        return result.portfolio_hourly_pnl_variance_usd2
    if len(result.sampled_equity_usd) >= 3:
        diffs = [result.sampled_equity_usd[i] - result.sampled_equity_usd[i - 1] for i in range(1, len(result.sampled_equity_usd))]
        return _sample_variance(diffs)
    return 0.0


def annotate_portfolio_reductions(
    result: PortfolioMMResult,
    baseline: PortfolioMMResult,
) -> PortfolioMMResult:
    """Compute exact variance, drawdown, and net beta-delta reductions relative to `baseline`."""
    base_var = _pnl_variance_for_comparison(baseline)
    res_var = _pnl_variance_for_comparison(result)
    var_red = (1.0 - res_var / base_var) * 100.0 if base_var > 1e-24 else 0.0

    base_dd = baseline.portfolio_max_drawdown_usd
    dd_red = (1.0 - result.portfolio_max_drawdown_usd / base_dd) * 100.0 if base_dd > 1e-12 else 0.0

    base_peak = baseline.peak_abs_net_beta_delta_usd
    peak_red = (1.0 - result.peak_abs_net_beta_delta_usd / base_peak) * 100.0 if base_peak > 1e-12 else 0.0

    base_mean = baseline.mean_abs_net_beta_delta_usd
    mean_red = (1.0 - result.mean_abs_net_beta_delta_usd / base_mean) * 100.0 if base_mean > 1e-12 else 0.0

    return replace(
        result,
        pnl_variance_reduction_pct=var_red,
        drawdown_reduction_pct=dd_red,
        beta_delta_reduction_pct=peak_red,
        mean_beta_delta_reduction_pct=mean_red,
    )


def compare_portfolio_mm_modes(
    streams: Mapping[str, RawTickStream | PreparedTickStream],
    signals: Mapping[str, AlphaSignalStream | None] | None = None,
    *,
    base_config: PortfolioMMConfig,
    modes: tuple[str, ...] = (
        "isolated_mm",
        "portfolio_beta_skew_mm",
        "portfolio_btc_hedge_mm",
    ),
    return_fills: bool = False,
) -> dict[str, PortfolioMMResult]:
    """Compare portfolio MM modes apples-to-apples on the exact same pre-coalesced tick streams."""
    if not modes:
        raise ValueError("modes cannot be empty")
    prepared_streams: dict[str, PreparedTickStream] = {}
    shared_buffers: dict[str, _AssetBuffers] = {}
    for sym, stream in streams.items():
        sym_sig = signals.get(sym) if signals is not None else None
        sym_cfg = resolve_asset_config(base_config, sym)
        prep = (
            stream
            if isinstance(stream, PreparedTickStream)
            else prepare_tick_stream(stream, sym_sig, coalesce_same_price=base_config.coalesce_same_price)
        )
        prepared_streams[sym] = prep
        shared_buffers[sym] = _build_asset_buffers(
            prepared=prep,
            signals=sym_sig,
            cancel_frac=sym_cfg.cancel_ahead_fraction,
        )

    raw_results: dict[str, PortfolioMMResult] = {}
    for mode in modes:
        mode_cfg = replace(base_config, mode=mode)
        raw_results[mode] = _simulate_portfolio_with_buffers(
            streams=prepared_streams,
            config=mode_cfg,
            signals=signals,
            return_fills=return_fills,
            precomputed_buffers=shared_buffers,
        )

    baseline = raw_results.get("isolated_mm")
    if baseline is None:
        return raw_results

    return {mode: annotate_portfolio_reductions(res, baseline) for mode, res in raw_results.items()}


def _multi_day_drawdown(session_drawdown: float, hourly_pnl: Sequence[float], equity: Sequence[float]) -> float:
    """Keep both the worst intraday loss and losses that build up over several days."""
    max_dd = _drawdown_across_hours(session_drawdown, hourly_pnl)
    peak = equity[0] if equity else 0.0
    for value in equity:
        if value > peak:
            peak = value
        elif peak - value > max_dd:
            max_dd = peak - value
    return max_dd


def aggregate_portfolio_mm_sessions(
    sessions: list[PortfolioMMResult],
    *,
    baseline: PortfolioMMResult | None = None,
    periods_per_year: float = 365.0,
) -> PortfolioMMResult:
    """Aggregate per-day multi-asset portfolio MM results into an exact multi-day summary."""
    if not sessions:
        raise ValueError("sessions cannot be empty")
    mode = sessions[0].mode
    symbols = sessions[0].symbols
    hedge_symbol = sessions[0].hedge_symbol
    init_cap = sessions[0].initial_capital
    if any(s.mode != mode for s in sessions):
        raise ValueError("all sessions must share the same mode")
    if any(s.symbols != symbols or s.hedge_symbol != hedge_symbol for s in sessions):
        raise ValueError("all sessions must share the same symbols and hedge_symbol")

    asset_results: dict[str, MarketMakerResult] = {
        sym: aggregate_market_maker_sessions(
            [s.asset_results[sym] for s in sessions],
            periods_per_year=periods_per_year,
        )
        for sym in symbols
    }

    total_mm_gross = sum(s.total_mm_gross_mtm_pnl_usd for s in sessions)
    hedge_gross = sum(s.hedge_gross_mtm_pnl_usd for s in sessions)
    total_gross = total_mm_gross + hedge_gross
    total_maker_fees = sum(s.total_maker_fees_usd for s in sessions)
    hedge_spread = sum(s.hedge_spread_cost_usd for s in sessions)
    hedge_fee = sum(s.hedge_fee_usd for s in sessions)
    total_hedge_cost = hedge_spread + hedge_fee
    total_net_mtm = total_gross - total_maker_fees - total_hedge_cost
    total_flatten = sum(s.total_flatten_cost_usd for s in sessions)
    total_net_flattened = total_net_mtm - total_flatten

    total_mm_turnover = sum(s.total_mm_turnover_usd for s in sessions)
    hedge_trade_count = sum(s.hedge_trade_count for s in sessions)
    hedge_turnover = sum(s.hedge_turnover_usd for s in sessions)
    total_turnover = total_mm_turnover + hedge_turnover
    total_net_bps = (total_net_flattened / total_turnover * 10_000.0) if total_turnover > 0.0 else 0.0

    daily_pnl: dict[str, float] = {}
    hourly_pnl: list[float] = []
    for s in sessions:
        for day, pnl in s.portfolio_daily_pnl.items():
            daily_pnl[day] = daily_pnl.get(day, 0.0) + pnl
        hourly_pnl.extend(s.portfolio_hourly_pnl)
    daily_pnl = dict(sorted(daily_pnl.items()))

    # Stitch continuous multi-day downsampled equity & exposure curves for plotting.
    stitched_ts: list[int] = []
    stitched_eq: list[float] = []
    stitched_delta: list[float] = []
    stitched_gross: list[float] = []
    cum_offset = 0.0
    for s in sessions:
        if s.sampled_ts_ms:
            base_eq = s.initial_capital
            for ts_v, eq_v, d_v, g_v in zip(
                s.sampled_ts_ms,
                s.sampled_equity_usd,
                s.sampled_net_beta_delta_usd,
                s.sampled_gross_inventory_usd,
                strict=True,
            ):
                stitched_ts.append(ts_v)
                stitched_eq.append(init_cap + cum_offset + (eq_v - base_eq))
                stitched_delta.append(d_v)
                stitched_gross.append(g_v)
            cum_offset += s.total_net_flattened_pnl_usd
    max_dd = _multi_day_drawdown(max(s.portfolio_max_drawdown_usd for s in sessions), hourly_pnl, stitched_eq)

    total_dur = sum(s.session_duration_ms for s in sessions)
    mean_gross = (
        sum(s.mean_abs_gross_inventory_usd * s.session_duration_ms for s in sessions) / total_dur
        if total_dur > 0
        else sum(s.mean_abs_gross_inventory_usd for s in sessions) / len(sessions)
    )
    mean_beta = (
        sum(s.mean_abs_net_beta_delta_usd * s.session_duration_ms for s in sessions) / total_dur
        if total_dur > 0
        else sum(s.mean_abs_net_beta_delta_usd for s in sessions) / len(sessions)
    )
    peak_gross = max(s.peak_abs_gross_inventory_usd for s in sessions)
    peak_beta = max(s.peak_abs_net_beta_delta_usd for s in sessions)

    # Duration-weighted average betas across sessions (exact equality when static betas are used).
    avg_betas: dict[str, float] = {}
    for sym in symbols:
        if sym == hedge_symbol:
            avg_betas[sym] = 1.0
        elif total_dur > 0:
            avg_betas[sym] = sum(s.betas.get(sym, 1.0) * s.session_duration_ms for s in sessions) / total_dur
        else:
            avg_betas[sym] = sum(s.betas.get(sym, 1.0) for s in sessions) / len(sessions)

    daily_returns = [pnl / init_cap for pnl in daily_pnl.values()]
    hourly_returns = [pnl / init_cap for pnl in hourly_pnl]
    hourly_var = _sample_variance(hourly_pnl)
    hourly_std = math.sqrt(max(0.0, hourly_var))

    last = sessions[-1]
    agg = PortfolioMMResult(
        mode=mode,
        symbols=symbols,
        hedge_symbol=hedge_symbol,
        betas=avg_betas,
        asset_results=asset_results,
        total_mm_gross_mtm_pnl_usd=total_mm_gross,
        hedge_gross_mtm_pnl_usd=hedge_gross,
        total_gross_mtm_pnl_usd=total_gross,
        total_maker_fees_usd=total_maker_fees,
        hedge_spread_cost_usd=hedge_spread,
        hedge_fee_usd=hedge_fee,
        total_hedge_cost_usd=total_hedge_cost,
        total_net_mtm_pnl_usd=total_net_mtm,
        total_flatten_cost_usd=total_flatten,
        total_net_flattened_pnl_usd=total_net_flattened,
        total_net_pnl_usd=total_net_flattened,
        total_mm_turnover_usd=total_mm_turnover,
        hedge_trade_count=hedge_trade_count,
        hedge_turnover_usd=hedge_turnover,
        total_turnover_usd=total_turnover,
        total_net_pnl_bps_on_turnover=total_net_bps,
        peak_abs_gross_inventory_usd=peak_gross,
        mean_abs_gross_inventory_usd=mean_gross,
        peak_abs_net_beta_delta_usd=peak_beta,
        mean_abs_net_beta_delta_usd=mean_beta,
        final_net_inventory_qty=dict(last.final_net_inventory_qty),
        final_net_inventory_notional_usd=dict(last.final_net_inventory_notional_usd),
        final_hedge_qty=last.final_hedge_qty,
        final_hedge_notional_usd=last.final_hedge_notional_usd,
        final_net_beta_delta_usd=last.final_net_beta_delta_usd,
        portfolio_max_drawdown_usd=max_dd,
        portfolio_max_drawdown_bps_on_capital=max_dd / init_cap * 10_000.0,
        portfolio_hourly_pnl=hourly_pnl,
        portfolio_daily_pnl=daily_pnl,
        portfolio_hourly_sharpe=_sharpe(hourly_returns, periods_per_year=24.0 * periods_per_year),
        portfolio_daily_sharpe=_sharpe(daily_returns, periods_per_year=periods_per_year),
        portfolio_hourly_pnl_std_usd=hourly_std,
        portfolio_hourly_pnl_variance_usd2=hourly_var,
        initial_capital=init_cap,
        session_duration_ms=total_dur,
        events_processed=sum(s.events_processed for s in sessions),
        elapsed_seconds=sum(s.elapsed_seconds for s in sessions),
        hedge_fills=None,
        sampled_ts_ms=tuple(stitched_ts),
        sampled_equity_usd=tuple(stitched_eq),
        sampled_net_beta_delta_usd=tuple(stitched_delta),
        sampled_gross_inventory_usd=tuple(stitched_gross),
        fee_path=_join_fee_paths([s.fee_path for s in sessions]),
    )
    if baseline is not None:
        return annotate_portfolio_reductions(agg, baseline)
    return agg


def reprice_portfolio_with_maker_fee(
    result: PortfolioMMResult,
    maker_fee_bps: float,
    *,
    periods_per_year: float = 365.0,
) -> PortfolioMMResult:
    """Exact post-hoc maker fee tier repricing across all assets (passive fills & hedges are fee-invariant)."""
    if not math.isfinite(maker_fee_bps):
        raise ValueError("maker_fee_bps must be finite")
    old_path = result.fee_path
    if old_path is None:
        raise ValueError("result has no fee_path; reprice results returned by the simulators")
    fee_path = old_path.repriced(maker_fee_bps)

    new_assets = {
        sym: reprice_with_maker_fee(res, maker_fee_bps, periods_per_year=periods_per_year)
        for sym, res in result.asset_results.items()
    }
    new_total_maker_fees = sum(r.total_fees_usd for r in new_assets.values())

    new_net_mtm = result.total_gross_mtm_pnl_usd - new_total_maker_fees - result.total_hedge_cost_usd
    new_net_flattened = new_net_mtm - result.total_flatten_cost_usd
    new_net_bps = (
        (new_net_flattened / result.total_turnover_usd * 10_000.0) if result.total_turnover_usd > 0.0 else 0.0
    )

    new_daily = {
        day: pnl + old_path.daily[day][0] - fee_path.daily[day][0] for day, pnl in result.portfolio_daily_pnl.items()
    }
    new_hourly = (np.asarray(result.portfolio_hourly_pnl) + old_path.hourly[:, 0] - fee_path.hourly[:, 0]).tolist()
    new_sampled = (np.asarray(result.sampled_equity_usd) + old_path.sampled[:, 0] - fee_path.sampled[:, 0]).tolist()
    drawdown = fee_path.session_drawdown()
    if len(fee_path.sessions) > 1:
        drawdown = _multi_day_drawdown(drawdown, new_hourly, new_sampled)

    init_cap = result.initial_capital
    daily_returns = [pnl / init_cap for pnl in new_daily.values()]
    hourly_returns = [pnl / init_cap for pnl in new_hourly]
    hourly_var = _sample_variance(new_hourly)
    hourly_std = math.sqrt(max(0.0, hourly_var))

    return replace(
        result,
        asset_results=new_assets,
        total_maker_fees_usd=new_total_maker_fees,
        total_net_mtm_pnl_usd=new_net_mtm,
        total_net_flattened_pnl_usd=new_net_flattened,
        total_net_pnl_usd=new_net_flattened,
        total_net_pnl_bps_on_turnover=new_net_bps,
        portfolio_max_drawdown_usd=drawdown,
        portfolio_max_drawdown_bps_on_capital=drawdown / init_cap * 10_000.0,
        # These compare with a baseline at the old fee. Annotate again against a repriced baseline.
        pnl_variance_reduction_pct=None,
        drawdown_reduction_pct=None,
        portfolio_daily_pnl=new_daily,
        portfolio_hourly_pnl=new_hourly,
        portfolio_daily_sharpe=_sharpe(daily_returns, periods_per_year=periods_per_year),
        portfolio_hourly_sharpe=_sharpe(hourly_returns, periods_per_year=24.0 * periods_per_year),
        portfolio_hourly_pnl_std_usd=hourly_std,
        portfolio_hourly_pnl_variance_usd2=hourly_var,
        sampled_equity_usd=tuple(new_sampled),
        fee_path=fee_path,
    )
