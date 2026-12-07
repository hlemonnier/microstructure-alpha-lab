from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class RawTickStream:
    """Chronological raw L1 quote (`bookTicker`) and aggressive trade (`aggTrades`) arrays.

    Conventions:
    - All timestamps are UTC epoch milliseconds (`int64`, non-decreasing).
    - `trade_is_sell`: True when the trade was seller-initiated (hits the bid,
      i.e., Binance `is_buyer_maker == True`); False when buyer-initiated
      (lifts the ask, i.e., `is_buyer_maker == False`).
    """

    quote_ts_ms: NDArray[np.int64]
    bid: NDArray[np.float64]
    ask: NDArray[np.float64]
    bid_qty: NDArray[np.float64]
    ask_qty: NDArray[np.float64]
    trade_ts_ms: NDArray[np.int64]
    trade_price: NDArray[np.float64]
    trade_qty: NDArray[np.float64]
    trade_is_sell: NDArray[np.bool_]

    @classmethod
    def from_streams(cls, quotes: Any, trades: Any) -> RawTickStream:
        """Build from `data_pipeline.QuoteTickStream` and `TradeTickStream` objects."""
        return cls(
            quote_ts_ms=np.asarray(quotes.ts_ms, dtype=np.int64),
            bid=np.asarray(quotes.bid, dtype=np.float64),
            ask=np.asarray(quotes.ask, dtype=np.float64),
            bid_qty=np.asarray(quotes.bid_qty, dtype=np.float64),
            ask_qty=np.asarray(quotes.ask_qty, dtype=np.float64),
            trade_ts_ms=np.asarray(trades.ts_ms, dtype=np.int64),
            trade_price=np.asarray(trades.price, dtype=np.float64),
            trade_qty=np.asarray(trades.qty, dtype=np.float64),
            trade_is_sell=np.asarray(trades.is_sell, dtype=np.bool_),
        )

    @classmethod
    def from_raw_dict(cls, data: dict[str, Any]) -> RawTickStream:
        """Build from `data_pipeline.export_raw_ticks(quotes, trades)` dictionary."""
        return cls(
            quote_ts_ms=np.asarray(data["ts"], dtype=np.int64),
            bid=np.asarray(data["bid"], dtype=np.float64),
            ask=np.asarray(data["ask"], dtype=np.float64),
            bid_qty=np.asarray(data["bid_qty"], dtype=np.float64),
            ask_qty=np.asarray(data["ask_qty"], dtype=np.float64),
            trade_ts_ms=np.asarray(data.get("trade_ts", np.empty(0, dtype=np.int64)), dtype=np.int64),
            trade_price=np.asarray(data.get("trade_price", np.empty(0, dtype=np.float64)), dtype=np.float64),
            trade_qty=np.asarray(data.get("trade_qty", np.empty(0, dtype=np.float64)), dtype=np.float64),
            trade_is_sell=np.asarray(data.get("trade_is_sell", np.empty(0, dtype=np.bool_)), dtype=np.bool_),
        )


@dataclass(frozen=True)
class AlphaSignalStream:
    """Strictly causal alpha forecast stream aligned on UTC epoch milliseconds.

    Each entry at `signal_ts_ms[i]` must be computed strictly from observations
    prior to `signal_ts_ms[i]`.
    - `alpha_bps`: predicted forward mid-return in bps (>0 bullish, <0 bearish).
    - `vol_bps`: optional local volatility forecast in bps (for risk-aversion skew).
    """

    signal_ts_ms: NDArray[np.int64]
    alpha_bps: NDArray[np.float64]
    vol_bps: NDArray[np.float64] | None = None

    @classmethod
    def from_tuple(
        cls,
        arrays: tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64] | None],
    ) -> AlphaSignalStream:
        """Build directly from `models.generate_oos_walk_forward_alpha(...)` output."""
        sig_ts, alpha, vol = arrays
        return cls(
            signal_ts_ms=np.asarray(sig_ts, dtype=np.int64),
            alpha_bps=np.asarray(alpha, dtype=np.float64),
            vol_bps=None if vol is None else np.asarray(vol, dtype=np.float64),
        )


@dataclass(frozen=True)
class PreparedTickStream:
    """Pre-coalesced tick stream reusable across strategies and latency sweeps.

    Exact lossless coalescing collapses runs of unchanged-BBO-price quotes that
    contain no trades and no signals, while preserving the raw quote arrays and
    per-step drop ratios so internal timer wakeups and queue-cancellation decay
    remain exact for any latency/refresh/cancel_ahead_fraction settings.
    """

    raw: RawTickStream
    kept_indices: NDArray[np.int64]
    quote_ts_ms: NDArray[np.int64]
    bid: NDArray[np.float64]
    ask: NDArray[np.float64]
    bid_qty: NDArray[np.float64]
    ask_qty: NDArray[np.float64]
    is_coalesced_gap: NDArray[np.bool_]
    raw_bid_drop_ratio: NDArray[np.float64]
    raw_ask_drop_ratio: NDArray[np.float64]
    signal_ts_ms: NDArray[np.int64]


@dataclass(frozen=True)
class MarketMakerConfig:
    strategy: str = "alpha_skew_mm"  # "naive_mm" | "inventory_mm" | "alpha_skew_mm"
    quote_notional: float = 1_000.0
    max_inventory_notional: float = 10_000.0
    tick_size: float = 0.1
    lot_size: float = 0.001
    maker_fee_bps: float = 0.0
    taker_fee_bps: float = 2.0
    order_latency_ms: int = 25
    cancel_latency_ms: int = 25
    queue_position_scale: float = 1.0
    cancel_ahead_fraction: float = 0.5
    quote_refresh_ms: int = 250
    inventory_skew_bps: float = 2.0
    inventory_risk_aversion: float = 0.0
    base_half_spread_bps: float = 0.0
    alpha_skew_weight: float = 1.0
    alpha_cancel_threshold_bps: float = 0.5
    alpha_backoff_ticks: int = 2
    pull_adverse_quote: bool = True
    improve_touch_on_alpha: bool = False
    markout_horizons_ms: tuple[int, ...] = (100, 500, 1000, 5000, 30000)
    initial_capital: float = 50_000.0
    flatten_at_end: bool = True
    periods_per_year: float = 365.0
    coalesce_same_price: bool = True


@dataclass(frozen=True)
class MarketMakerFillArrays:
    fill_ts_ms: NDArray[np.int64]
    fill_side: NDArray[np.int8]
    fill_price: NDArray[np.float64]
    fill_qty: NDArray[np.float64]
    fill_mid: NDArray[np.float64]
    fill_half_spread_bps: NDArray[np.float64]
    fill_during_cancel_flight: NDArray[np.bool_]


@dataclass(frozen=True)
class MarketMakerResult:
    strategy: str
    fills_total: int
    bid_fills: int
    ask_fills: int
    quotes_submitted: int
    quotes_activated: int
    post_only_rejections: int
    cancels_sent: int
    adverse_cancels_sent: int
    fills_during_cancel_flight: int
    fill_rate: float
    turnover_notional: float
    gross_spread_captured_bps: float
    maker_fee_bps: float
    total_fees_usd: float
    spread_pnl_usd: float
    inventory_pnl_usd: float
    gross_mtm_pnl_usd: float
    net_mtm_pnl_usd: float
    flatten_cost_usd: float
    net_flattened_pnl_usd: float
    net_pnl_bps_on_turnover: float
    final_inventory_qty: float
    final_inventory_notional: float
    peak_abs_inventory_notional: float
    mean_abs_inventory_notional: float
    max_drawdown_usd: float
    max_drawdown_bps_on_capital: float
    daily_pnl: dict[str, float]
    hourly_pnl: list[float]
    daily_sharpe: float
    hourly_sharpe: float
    markout_bps: dict[int, float]
    adverse_selection_bps: dict[int, float]
    realized_spread_bps: dict[int, float]
    net_realized_spread_bps: dict[int, float]
    markout_counts: dict[int, int]
    events_processed: int
    elapsed_seconds: float
    initial_capital: float = 50_000.0
    session_duration_ms: int = 0
    fill_records: MarketMakerFillArrays | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "fills_total": self.fills_total,
            "bid_fills": self.bid_fills,
            "ask_fills": self.ask_fills,
            "quotes_submitted": self.quotes_submitted,
            "quotes_activated": self.quotes_activated,
            "post_only_rejections": self.post_only_rejections,
            "cancels_sent": self.cancels_sent,
            "adverse_cancels_sent": self.adverse_cancels_sent,
            "fills_during_cancel_flight": self.fills_during_cancel_flight,
            "fill_rate": self.fill_rate,
            "turnover_notional": self.turnover_notional,
            "gross_spread_captured_bps": self.gross_spread_captured_bps,
            "maker_fee_bps": self.maker_fee_bps,
            "total_fees_usd": self.total_fees_usd,
            "spread_pnl_usd": self.spread_pnl_usd,
            "inventory_pnl_usd": self.inventory_pnl_usd,
            "gross_mtm_pnl_usd": self.gross_mtm_pnl_usd,
            "net_mtm_pnl_usd": self.net_mtm_pnl_usd,
            "flatten_cost_usd": self.flatten_cost_usd,
            "net_flattened_pnl_usd": self.net_flattened_pnl_usd,
            "net_pnl_bps_on_turnover": self.net_pnl_bps_on_turnover,
            "final_inventory_qty": self.final_inventory_qty,
            "final_inventory_notional": self.final_inventory_notional,
            "peak_abs_inventory_notional": self.peak_abs_inventory_notional,
            "mean_abs_inventory_notional": self.mean_abs_inventory_notional,
            "max_drawdown_usd": self.max_drawdown_usd,
            "max_drawdown_bps_on_capital": self.max_drawdown_bps_on_capital,
            "daily_pnl": dict(self.daily_pnl),
            "daily_sharpe": self.daily_sharpe,
            "hourly_sharpe": self.hourly_sharpe,
            "markout_bps": {str(k): v for k, v in self.markout_bps.items()},
            "adverse_selection_bps": {str(k): v for k, v in self.adverse_selection_bps.items()},
            "realized_spread_bps": {str(k): v for k, v in self.realized_spread_bps.items()},
            "net_realized_spread_bps": {str(k): v for k, v in self.net_realized_spread_bps.items()},
            "markout_counts": {str(k): v for k, v in self.markout_counts.items()},
            "events_processed": self.events_processed,
            "elapsed_seconds": self.elapsed_seconds,
        }


def validate_tick_stream(stream: RawTickStream) -> None:
    n_q = len(stream.quote_ts_ms)
    if n_q == 0:
        raise ValueError("quote stream cannot be empty")
    if not (len(stream.bid) == len(stream.ask) == len(stream.bid_qty) == len(stream.ask_qty) == n_q):
        raise ValueError("quote arrays must have identical length")
    n_t = len(stream.trade_ts_ms)
    if not (len(stream.trade_price) == len(stream.trade_qty) == len(stream.trade_is_sell) == n_t):
        raise ValueError("trade arrays must have identical length")
    if n_q > 1 and bool(np.any(stream.quote_ts_ms[1:] < stream.quote_ts_ms[:-1])):
        raise ValueError("quote_ts_ms must be non-decreasing")
    if n_t > 1 and bool(np.any(stream.trade_ts_ms[1:] < stream.trade_ts_ms[:-1])):
        raise ValueError("trade_ts_ms must be non-decreasing")
    if bool(np.any(stream.bid <= 0.0)) or bool(np.any(stream.ask < stream.bid)):
        raise ValueError("quotes must have positive uncrossed bid <= ask")
    if bool(np.any(stream.bid_qty < 0.0)) or bool(np.any(stream.ask_qty < 0.0)):
        raise ValueError("quote quantities must be non-negative")
    if n_t > 0 and (bool(np.any(stream.trade_price <= 0.0)) or bool(np.any(stream.trade_qty < 0.0))):
        raise ValueError("trades must have positive price and non-negative quantity")


def validate_config(config: MarketMakerConfig) -> None:
    if config.strategy not in {"naive_mm", "inventory_mm", "alpha_skew_mm"}:
        raise ValueError("strategy must be 'naive_mm', 'inventory_mm', or 'alpha_skew_mm'")
    finite_positive = (
        config.quote_notional,
        config.max_inventory_notional,
        config.tick_size,
        config.lot_size,
        config.initial_capital,
        config.periods_per_year,
    )
    if not all(math.isfinite(v) and v > 0.0 for v in finite_positive):
        raise ValueError("quote_notional, max_inventory_notional, tick_size, lot_size, capital must be positive finite")
    finite_nonneg = (
        config.taker_fee_bps,
        config.inventory_skew_bps,
        config.inventory_risk_aversion,
        config.base_half_spread_bps,
        config.alpha_skew_weight,
        config.alpha_cancel_threshold_bps,
    )
    if not all(math.isfinite(v) and v >= 0.0 for v in finite_nonneg):
        raise ValueError("skew, spread, threshold, and taker_fee_bps parameters must be finite and non-negative")
    if not math.isfinite(config.maker_fee_bps):
        raise ValueError("maker_fee_bps must be finite")
    if min(config.order_latency_ms, config.cancel_latency_ms, config.quote_refresh_ms, config.alpha_backoff_ticks) < 0:
        raise ValueError("latency, quote_refresh_ms, and alpha_backoff_ticks must be non-negative")
    if not math.isfinite(config.queue_position_scale) or not 0.0 <= config.queue_position_scale <= 1.0:
        raise ValueError("queue_position_scale must be finite and in [0, 1]")
    if not math.isfinite(config.cancel_ahead_fraction) or not 0.0 <= config.cancel_ahead_fraction <= 1.0:
        raise ValueError("cancel_ahead_fraction must be finite and in [0, 1]")
    if any(h <= 0 for h in config.markout_horizons_ms):
        raise ValueError("markout_horizons_ms must contain positive integers")


def prepare_tick_stream(
    stream: RawTickStream,
    signals: AlphaSignalStream | None = None,
    *,
    coalesce_same_price: bool = True,
) -> PreparedTickStream:
    """Pre-coalesce unchanged-price quote runs for fast, exact multi-strategy replay.

    Keeps every BBO price change, every quote bracketing a trade or signal, and
    the first/last quotes. Precomputes per-step displayed size drop ratios so
    internal timer wakeups and queue-cancellation decay match uncoalesced replay
    identically for any latency, refresh cadence, or `cancel_ahead_fraction`.
    """
    validate_tick_stream(stream)
    q_ts = np.ascontiguousarray(stream.quote_ts_ms, dtype=np.int64)
    bid = np.ascontiguousarray(stream.bid, dtype=np.float64)
    ask = np.ascontiguousarray(stream.ask, dtype=np.float64)
    bid_qty = np.ascontiguousarray(stream.bid_qty, dtype=np.float64)
    ask_qty = np.ascontiguousarray(stream.ask_qty, dtype=np.float64)
    t_ts = np.ascontiguousarray(stream.trade_ts_ms, dtype=np.int64)
    s_ts = (
        np.ascontiguousarray(signals.signal_ts_ms, dtype=np.int64)
        if signals is not None and len(signals.signal_ts_ms) > 0
        else np.empty(0, dtype=np.int64)
    )
    n_q = len(q_ts)

    # Precompute raw per-step fractional size drops at unchanged price.
    raw_bid_drop_ratio = np.zeros(n_q, dtype=np.float64)
    raw_ask_drop_ratio = np.zeros(n_q, dtype=np.float64)
    if n_q > 1:
        same_bid = bid[1:] == bid[:-1]
        prev_bq = bid_qty[:-1]
        bq_drop = np.where(
            same_bid & (prev_bq > 1e-12) & (bid_qty[1:] < prev_bq),
            (prev_bq - bid_qty[1:]) / np.where(prev_bq > 1e-12, prev_bq, 1.0),
            0.0,
        )
        raw_bid_drop_ratio[1:] = np.clip(bq_drop, 0.0, 1.0)

        same_ask = ask[1:] == ask[:-1]
        prev_aq = ask_qty[:-1]
        aq_drop = np.where(
            same_ask & (prev_aq > 1e-12) & (ask_qty[1:] < prev_aq),
            (prev_aq - ask_qty[1:]) / np.where(prev_aq > 1e-12, prev_aq, 1.0),
            0.0,
        )
        raw_ask_drop_ratio[1:] = np.clip(aq_drop, 0.0, 1.0)

    if not coalesce_same_price or n_q <= 2:
        kept_indices = np.arange(n_q, dtype=np.int64)
        return PreparedTickStream(
            raw=stream,
            kept_indices=kept_indices,
            quote_ts_ms=q_ts,
            bid=bid,
            ask=ask,
            bid_qty=bid_qty,
            ask_qty=ask_qty,
            is_coalesced_gap=np.zeros(n_q, dtype=np.bool_),
            raw_bid_drop_ratio=raw_bid_drop_ratio,
            raw_ask_drop_ratio=raw_ask_drop_ratio,
            signal_ts_ms=s_ts,
        )

    keep = np.zeros(n_q, dtype=np.bool_)
    keep[0] = True
    keep[-1] = True

    # Keep both endpoints of every BBO price change.
    price_changed = (bid[1:] != bid[:-1]) | (ask[1:] != ask[:-1])
    keep[1:] |= price_changed
    keep[:-1] |= price_changed

    # Keep quotes strictly before, first at/after, last at/before, and immediately after every trade
    # so the first post-trade quote is always a single adjacent raw step (never coalesced across a trade).
    if len(t_ts) > 0:
        t_left = np.searchsorted(q_ts, t_ts, side="left")
        t_right = np.searchsorted(q_ts, t_ts, side="right")
        keep[np.clip(t_left - 1, 0, n_q - 1)] = True
        keep[np.clip(t_left, 0, n_q - 1)] = True
        keep[np.clip(t_right - 1, 0, n_q - 1)] = True
        keep[np.clip(t_right, 0, n_q - 1)] = True

    # Keep quotes bracketing every signal update.
    if len(s_ts) > 0:
        s_left = np.searchsorted(q_ts, s_ts, side="left")
        s_right = np.searchsorted(q_ts, s_ts, side="right")
        keep[np.clip(s_left - 1, 0, n_q - 1)] = True
        keep[np.clip(s_left, 0, n_q - 1)] = True
        keep[np.clip(s_right - 1, 0, n_q - 1)] = True
        keep[np.clip(s_right, 0, n_q - 1)] = True

    kept_indices = np.flatnonzero(keep).astype(np.int64)
    is_gap = np.zeros(len(kept_indices), dtype=np.bool_)
    if len(kept_indices) > 1:
        is_gap[1:] = (kept_indices[1:] - kept_indices[:-1]) > 1

    return PreparedTickStream(
        raw=stream,
        kept_indices=kept_indices,
        quote_ts_ms=q_ts[kept_indices],
        bid=bid[kept_indices],
        ask=ask[kept_indices],
        bid_qty=bid_qty[kept_indices],
        ask_qty=ask_qty[kept_indices],
        is_coalesced_gap=is_gap,
        raw_bid_drop_ratio=raw_bid_drop_ratio,
        raw_ask_drop_ratio=raw_ask_drop_ratio,
        signal_ts_ms=s_ts,
    )


def simulate_market_maker(
    stream: RawTickStream | PreparedTickStream,
    config: MarketMakerConfig,
    signals: AlphaSignalStream | None = None,
    *,
    return_fills: bool = False,
) -> MarketMakerResult:
    """Run strictly causal passive market-making simulation with FIFO queue & latency physics."""
    t0 = time.perf_counter()
    validate_config(config)

    if isinstance(stream, PreparedTickStream):
        prepared = stream
        raw_stream = stream.raw
    else:
        raw_stream = stream
        prepared = prepare_tick_stream(stream, signals, coalesce_same_price=config.coalesce_same_price)

    if signals is not None:
        n_s = len(signals.signal_ts_ms)
        if len(signals.alpha_bps) != n_s:
            raise ValueError("signal_ts_ms and alpha_bps must have identical length")
        if signals.vol_bps is not None and len(signals.vol_bps) != n_s:
            raise ValueError("vol_bps must match signal_ts_ms length")
        if n_s > 1 and bool(np.any(signals.signal_ts_ms[1:] < signals.signal_ts_ms[:-1])):
            raise ValueError("signal_ts_ms must be non-decreasing")

    # Precompute exact raw log-cancel & zero-drop prefix arrays for O(1) intra-gap queue evolution.
    cancel_frac = config.cancel_ahead_fraction
    raw_q_ts = np.ascontiguousarray(raw_stream.quote_ts_ms, dtype=np.int64)
    raw_bq_arr = np.ascontiguousarray(raw_stream.bid_qty, dtype=np.float64)
    raw_aq_arr = np.ascontiguousarray(raw_stream.ask_qty, dtype=np.float64)
    n_raw_q = len(raw_q_ts)
    has_gaps = bool(np.any(prepared.is_coalesced_gap))
    if has_gaps and cancel_frac > 0.0:
        bid_factor = 1.0 - cancel_frac * prepared.raw_bid_drop_ratio
        ask_factor = 1.0 - cancel_frac * prepared.raw_ask_drop_ratio
        bid_zero_prefix = np.cumsum((bid_factor <= 1e-15).astype(np.int32))
        ask_zero_prefix = np.cumsum((ask_factor <= 1e-15).astype(np.int32))
        bid_log_prefix = np.cumsum(np.log(np.where(bid_factor > 1e-15, bid_factor, 1.0)))
        ask_log_prefix = np.cumsum(np.log(np.where(ask_factor > 1e-15, ask_factor, 1.0)))
    else:
        bid_zero_prefix = np.zeros(n_raw_q, dtype=np.int32)
        ask_zero_prefix = np.zeros(n_raw_q, dtype=np.int32)
        bid_log_prefix = np.zeros(n_raw_q, dtype=np.float64)
        ask_log_prefix = np.zeros(n_raw_q, dtype=np.float64)

    n_q = len(prepared.quote_ts_ms)
    # Convert arrays to native Python lists once to eliminate per-element NumPy scalar boxing.
    q_ts_list: list[int] = prepared.quote_ts_ms.tolist()
    q_bid_list: list[float] = prepared.bid.tolist()
    q_ask_list: list[float] = prepared.ask.tolist()
    q_bq_list: list[float] = prepared.bid_qty.tolist()
    q_aq_list: list[float] = prepared.ask_qty.tolist()
    q_is_gap_list: list[bool] = prepared.is_coalesced_gap.tolist()
    q_kept_list: list[int] = prepared.kept_indices.tolist()

    t_ts_list: list[int] = raw_stream.trade_ts_ms.tolist()
    t_px_list: list[float] = raw_stream.trade_price.tolist()
    t_qty_list: list[float] = raw_stream.trade_qty.tolist()
    t_sell_list: list[bool] = raw_stream.trade_is_sell.tolist()
    n_t = len(t_ts_list)

    if signals is not None and len(signals.signal_ts_ms) > 0:
        s_ts_list: list[int] = signals.signal_ts_ms.tolist()
        s_alpha_list: list[float] = signals.alpha_bps.tolist()
        s_vol_list: list[float] | None = signals.vol_bps.tolist() if signals.vol_bps is not None else None
        n_s = len(s_ts_list)
    else:
        s_ts_list = []
        s_alpha_list = []
        s_vol_list = None
        n_s = 0

    # Hoist all config parameters to local variables for hot-loop speed.
    strategy_code = 0 if config.strategy == "naive_mm" else (1 if config.strategy == "inventory_mm" else 2)
    quote_notional = config.quote_notional
    max_inv_notional = config.max_inventory_notional
    tick_size = config.tick_size
    tick_inv = 1.0 / tick_size
    half_tick = 0.5 * tick_size
    lot_size = config.lot_size
    lot_inv = 1.0 / lot_size
    maker_fee_rate = config.maker_fee_bps / 10_000.0
    taker_fee_rate = config.taker_fee_bps / 10_000.0
    order_lat = config.order_latency_ms
    cancel_lat = config.cancel_latency_ms
    q_scale = config.queue_position_scale
    quote_refresh_ms = config.quote_refresh_ms
    inv_skew_bps = config.inventory_skew_bps
    inv_gamma = config.inventory_risk_aversion
    base_half_spread_bps = config.base_half_spread_bps
    alpha_weight = config.alpha_skew_weight
    alpha_thresh = config.alpha_cancel_threshold_bps
    alpha_backoff_px = config.alpha_backoff_ticks * tick_size
    pull_adverse = config.pull_adverse_quote
    improve_touch = config.improve_touch_on_alpha
    init_cap = config.initial_capital

    inf_ts = 1 << 62

    # Market state
    has_quote = False
    cur_bid = 0.0
    cur_ask = 0.0
    cur_bq = 0.0
    cur_aq = 0.0
    cur_mid = 0.0
    cur_alpha = 0.0
    cur_vol = 0.0
    cur_raw_idx = 0

    # Bid quote state
    bid_active = False
    bid_price = 0.0
    bid_rem_qty = 0.0
    bid_queue = 0.0
    bid_last_lqty = -1.0
    bid_last_raw_idx = 0
    bid_decision_ts = -inf_ts
    bid_had_fill = False
    bid_cxl_flight = False
    bid_cxl_ts = inf_ts
    bid_pend_new = False
    bid_pend_price = 0.0
    bid_pend_qty = 0.0
    bid_pend_dec_ts = -inf_ts
    bid_pend_act_ts = inf_ts
    bid_pend_cxl_ts = inf_ts
    bid_last_ref_ts = -inf_ts
    bid_ref_wake_ts = inf_ts
    bid_trd_vol = 0.0

    # Ask quote state
    ask_active = False
    ask_price = 0.0
    ask_rem_qty = 0.0
    ask_queue = 0.0
    ask_last_lqty = -1.0
    ask_last_raw_idx = 0
    ask_decision_ts = -inf_ts
    ask_had_fill = False
    ask_cxl_flight = False
    ask_cxl_ts = inf_ts
    ask_pend_new = False
    ask_pend_price = 0.0
    ask_pend_qty = 0.0
    ask_pend_dec_ts = -inf_ts
    ask_pend_act_ts = inf_ts
    ask_pend_cxl_ts = inf_ts
    ask_last_ref_ts = -inf_ts
    ask_ref_wake_ts = inf_ts
    ask_trd_vol = 0.0

    # Portfolio & microstructure counters
    cash_delta = 0.0
    inv_qty = 0.0
    total_fees = 0.0
    spread_pnl = 0.0
    turnover = 0.0
    fills_total = 0
    bid_fills = 0
    ask_fills = 0
    quotes_submitted = 0
    quotes_activated = 0
    filled_quotes = 0
    post_only_rejections = 0
    cancels_sent = 0
    adverse_cancels_sent = 0
    fills_during_cxl = 0

    peak_abs_inv_notional = 0.0
    abs_inv_time_integral = 0.0
    first_ts = q_ts_list[0]
    prev_ts = first_ts

    # Intraday equity / drawdown / bucket PnL tracking
    peak_equity = init_cap
    max_drawdown = 0.0
    cur_day_id = first_ts // 86_400_000
    day_start_equity = init_cap
    daily_pnl_by_id: dict[int, float] = {}
    cur_hour_id = first_ts // 3_600_000
    hour_start_equity = init_cap
    hourly_pnl: list[float] = []

    # Compact per-fill parallel lists for vectorized markout computation
    f_ts: list[int] = []
    f_side: list[int] = []
    f_price: list[float] = []
    f_qty: list[float] = []
    f_mid: list[float] = []
    f_cxl_flag: list[bool] = []

    iq = 0
    it = 0
    isig = 0
    events_processed = 0

    next_q_ts = q_ts_list[0] if n_q > 0 else inf_ts
    next_t_ts = t_ts_list[0] if n_t > 0 else inf_ts
    next_s_ts = s_ts_list[0] if n_s > 0 else inf_ts

    while iq < n_q or it < n_t or isig < n_s:
        # Compute earliest external event timestamp & kind.
        # Causal tie-break at identical timestamps: 0: Signal (< t) -> 1: Trade -> 2: Quote
        if next_s_ts <= next_t_ts and next_s_ts <= next_q_ts:
            ext_kind = 0
            ext_ts = next_s_ts
        elif next_t_ts <= next_q_ts:
            ext_kind = 1
            ext_ts = next_t_ts
        else:
            ext_kind = 2
            ext_ts = next_q_ts

        # Check explicit internal exchange/refresh timers so latency & refresh physics
        # execute at exact timestamps even inside coalesced same-price quote gaps.
        next_timer_ts = bid_cxl_ts
        if ask_cxl_ts < next_timer_ts:
            next_timer_ts = ask_cxl_ts
        if bid_pend_act_ts < next_timer_ts:
            next_timer_ts = bid_pend_act_ts
        if ask_pend_act_ts < next_timer_ts:
            next_timer_ts = ask_pend_act_ts
        if bid_ref_wake_ts < next_timer_ts:
            next_timer_ts = bid_ref_wake_ts
        if ask_ref_wake_ts < next_timer_ts:
            next_timer_ts = ask_ref_wake_ts

        if has_quote and next_timer_ts < ext_ts:
            ev_kind = 3
            ev_ts = next_timer_ts
        else:
            ev_kind = ext_kind
            ev_ts = ext_ts

        events_processed += 1

        if has_quote and ev_ts > prev_ts:
            dt = ev_ts - prev_ts
            abs_inv_now = abs(inv_qty * cur_mid)
            abs_inv_time_integral += abs_inv_now * dt
            if abs_inv_now > peak_abs_inv_notional:
                peak_abs_inv_notional = abs_inv_now
            prev_ts = ev_ts

            day_id = ev_ts // 86_400_000
            if day_id != cur_day_id:
                eq_now = init_cap + cash_delta + inv_qty * cur_mid
                daily_pnl_by_id[cur_day_id] = daily_pnl_by_id.get(cur_day_id, 0.0) + (eq_now - day_start_equity)
                day_start_equity = eq_now
                cur_day_id = day_id
            hour_id = ev_ts // 3_600_000
            if hour_id != cur_hour_id:
                eq_now = init_cap + cash_delta + inv_qty * cur_mid
                hourly_pnl.append(eq_now - hour_start_equity)
                hour_start_equity = eq_now
                cur_hour_id = hour_id

        # If waking on an internal timer inside a coalesced same-price quote gap,
        # advance raw book depth and exact multiplicative cancel decay to ev_ts,
        # matching uncoalesced quote ordering even when multiple raw quotes share ev_ts.
        timer_post_raw_idx = -1
        if ev_kind == 3 and has_gaps and iq < n_q and q_is_gap_list[iq]:
            lo = cur_raw_idx
            hi = q_kept_list[iq]
            if hi > lo + 1:
                window = raw_q_ts[lo:hi]
                r_right = lo + int(np.searchsorted(window, ev_ts, side="right")) - 1
                if r_right >= hi:
                    r_right = hi - 1
                r_left = lo + int(np.searchsorted(window, ev_ts, side="left"))
                if r_left <= r_right:
                    # One or more dropped raw quotes share exact timestamp ev_ts:
                    # activate against the first quote at ev_ts (r_left), then
                    # apply any remaining same-timestamp quote updates through r_right.
                    target_raw_idx = r_left
                    if r_right > r_left:
                        timer_post_raw_idx = r_right
                else:
                    target_raw_idx = r_right
                if target_raw_idx > cur_raw_idx:
                    cur_bq = float(raw_bq_arr[target_raw_idx])
                    cur_aq = float(raw_aq_arr[target_raw_idx])
                    cur_raw_idx = target_raw_idx
                    if bid_active and target_raw_idx > bid_last_raw_idx and abs(cur_bid - bid_price) <= half_tick:
                        if cancel_frac > 0.0:
                            if int(bid_zero_prefix[target_raw_idx]) > int(bid_zero_prefix[bid_last_raw_idx]):
                                bid_queue = 0.0
                            else:
                                bid_queue *= math.exp(
                                    float(bid_log_prefix[target_raw_idx]) - float(bid_log_prefix[bid_last_raw_idx])
                                )
                        bid_last_raw_idx = target_raw_idx
                        bid_last_lqty = cur_bq
                    if ask_active and target_raw_idx > ask_last_raw_idx and abs(cur_ask - ask_price) <= half_tick:
                        if cancel_frac > 0.0:
                            if int(ask_zero_prefix[target_raw_idx]) > int(ask_zero_prefix[ask_last_raw_idx]):
                                ask_queue = 0.0
                            else:
                                ask_queue *= math.exp(
                                    float(ask_log_prefix[target_raw_idx]) - float(ask_log_prefix[ask_last_raw_idx])
                                )
                        ask_last_raw_idx = target_raw_idx
                        ask_last_lqty = cur_aq

        # --- Step 1: Process due exchange-side cancels & new-order activations ---
        run_decision = (ev_kind == 3) or (has_quote and (ev_ts >= bid_ref_wake_ts or ev_ts >= ask_ref_wake_ts))
        if bid_active and bid_cxl_flight and ev_ts >= bid_cxl_ts:
            bid_active = False
            bid_cxl_flight = False
            bid_cxl_ts = inf_ts
            run_decision = has_quote
        if ask_active and ask_cxl_flight and ev_ts >= ask_cxl_ts:
            ask_active = False
            ask_cxl_flight = False
            ask_cxl_ts = inf_ts
            run_decision = has_quote

        # When an order's activation timestamp equals a quote update's timestamp,
        # defer post-only check until after the quote update so it cannot fill
        # on the very quote that makes it cross.
        if bid_pend_new and has_quote and (bid_pend_act_ts < ev_ts or (ev_kind != 2 and bid_pend_act_ts == ev_ts)):
            bid_pend_new = False
            bid_pend_act_ts = inf_ts
            if bid_pend_cxl_ts <= ev_ts:
                bid_pend_cxl_ts = inf_ts
            elif bid_pend_price >= cur_ask - 1e-12:
                post_only_rejections += 1
                bid_pend_cxl_ts = inf_ts
            else:
                bid_active = True
                bid_price = bid_pend_price
                bid_rem_qty = bid_pend_qty
                bid_decision_ts = bid_pend_dec_ts
                bid_had_fill = False
                bid_cxl_flight = bid_pend_cxl_ts < inf_ts
                bid_cxl_ts = bid_pend_cxl_ts
                bid_pend_cxl_ts = inf_ts
                bid_trd_vol = 0.0
                bid_last_raw_idx = cur_raw_idx
                quotes_activated += 1
                if abs(bid_price - cur_bid) <= half_tick:
                    bid_queue = cur_bq * q_scale
                    bid_last_lqty = cur_bq
                elif bid_price > cur_bid + half_tick:
                    bid_queue = 0.0
                    bid_last_lqty = 0.0
                else:
                    bid_queue = cur_bq * q_scale
                    bid_last_lqty = -1.0

        if ask_pend_new and has_quote and (ask_pend_act_ts < ev_ts or (ev_kind != 2 and ask_pend_act_ts == ev_ts)):
            ask_pend_new = False
            ask_pend_act_ts = inf_ts
            if ask_pend_cxl_ts <= ev_ts:
                ask_pend_cxl_ts = inf_ts
            elif ask_pend_price <= cur_bid + 1e-12:
                post_only_rejections += 1
                ask_pend_cxl_ts = inf_ts
            else:
                ask_active = True
                ask_price = ask_pend_price
                ask_rem_qty = ask_pend_qty
                ask_decision_ts = ask_pend_dec_ts
                ask_had_fill = False
                ask_cxl_flight = ask_pend_cxl_ts < inf_ts
                ask_cxl_ts = ask_pend_cxl_ts
                ask_pend_cxl_ts = inf_ts
                ask_trd_vol = 0.0
                ask_last_raw_idx = cur_raw_idx
                quotes_activated += 1
                if abs(ask_price - cur_ask) <= half_tick:
                    ask_queue = cur_aq * q_scale
                    ask_last_lqty = cur_aq
                elif ask_price < cur_ask - half_tick:
                    ask_queue = 0.0
                    ask_last_lqty = 0.0
                else:
                    ask_queue = cur_aq * q_scale
                    ask_last_lqty = -1.0

        # --- Step 2: Process event by kind ---
        if ev_kind == 0:
            cur_alpha = s_alpha_list[isig]
            if s_vol_list is not None:
                cur_vol = s_vol_list[isig]
            isig += 1
            next_s_ts = s_ts_list[isig] if isig < n_s else inf_ts
            run_decision = has_quote
        elif ev_kind == 1:
            t_px = t_px_list[it]
            t_qty = t_qty_list[it]
            t_sell = t_sell_list[it]
            it += 1
            next_t_ts = t_ts_list[it] if it < n_t else inf_ts

            if has_quote and t_qty > 0.0:
                if bid_active and ev_ts > bid_decision_ts:
                    fill_qty = 0.0
                    if t_px < bid_price - 1e-12:
                        bid_queue = 0.0
                        fill_qty = bid_rem_qty
                        bid_rem_qty = 0.0
                    elif t_sell and abs(t_px - bid_price) <= half_tick:
                        bid_trd_vol += t_qty
                        if t_qty <= bid_queue:
                            bid_queue -= t_qty
                        else:
                            avail = t_qty - bid_queue
                            bid_queue = 0.0
                            fill_qty = avail if avail < bid_rem_qty else bid_rem_qty
                            bid_rem_qty -= fill_qty
                    if fill_qty > 1e-12:
                        notional = fill_qty * bid_price
                        fee = notional * maker_fee_rate
                        cash_delta -= notional + fee
                        inv_qty += fill_qty
                        total_fees += fee
                        turnover += notional
                        spread_pnl += fill_qty * (cur_mid - bid_price)
                        fills_total += 1
                        bid_fills += 1
                        if not bid_had_fill:
                            bid_had_fill = True
                            filled_quotes += 1
                        if bid_cxl_flight:
                            fills_during_cxl += 1
                        f_ts.append(ev_ts)
                        f_side.append(1)
                        f_price.append(bid_price)
                        f_qty.append(fill_qty)
                        f_mid.append(cur_mid)
                        f_cxl_flag.append(bid_cxl_flight)
                        if bid_rem_qty <= 1e-12:
                            bid_active = False
                            bid_cxl_flight = False
                            bid_cxl_ts = inf_ts
                        abs_inv_now = abs(inv_qty * cur_mid)
                        if abs_inv_now > peak_abs_inv_notional:
                            peak_abs_inv_notional = abs_inv_now
                        eq_now = init_cap + cash_delta + inv_qty * cur_mid
                        if eq_now > peak_equity:
                            peak_equity = eq_now
                        elif peak_equity - eq_now > max_drawdown:
                            max_drawdown = peak_equity - eq_now
                        run_decision = True

                if ask_active and ev_ts > ask_decision_ts:
                    fill_qty = 0.0
                    if t_px > ask_price + 1e-12:
                        ask_queue = 0.0
                        fill_qty = ask_rem_qty
                        ask_rem_qty = 0.0
                    elif (not t_sell) and abs(t_px - ask_price) <= half_tick:
                        ask_trd_vol += t_qty
                        if t_qty <= ask_queue:
                            ask_queue -= t_qty
                        else:
                            avail = t_qty - ask_queue
                            ask_queue = 0.0
                            fill_qty = avail if avail < ask_rem_qty else ask_rem_qty
                            ask_rem_qty -= fill_qty
                    if fill_qty > 1e-12:
                        notional = fill_qty * ask_price
                        fee = notional * maker_fee_rate
                        cash_delta += notional - fee
                        inv_qty -= fill_qty
                        total_fees += fee
                        turnover += notional
                        spread_pnl += fill_qty * (ask_price - cur_mid)
                        fills_total += 1
                        ask_fills += 1
                        if not ask_had_fill:
                            ask_had_fill = True
                            filled_quotes += 1
                        if ask_cxl_flight:
                            fills_during_cxl += 1
                        f_ts.append(ev_ts)
                        f_side.append(-1)
                        f_price.append(ask_price)
                        f_qty.append(fill_qty)
                        f_mid.append(cur_mid)
                        f_cxl_flag.append(ask_cxl_flight)
                        if ask_rem_qty <= 1e-12:
                            ask_active = False
                            ask_cxl_flight = False
                            ask_cxl_ts = inf_ts
                        abs_inv_now = abs(inv_qty * cur_mid)
                        if abs_inv_now > peak_abs_inv_notional:
                            peak_abs_inv_notional = abs_inv_now
                        eq_now = init_cap + cash_delta + inv_qty * cur_mid
                        if eq_now > peak_equity:
                            peak_equity = eq_now
                        elif peak_equity - eq_now > max_drawdown:
                            max_drawdown = peak_equity - eq_now
                        run_decision = True
        elif ev_kind == 2:
            new_bid = q_bid_list[iq]
            new_ask = q_ask_list[iq]
            new_bq = q_bq_list[iq]
            new_aq = q_aq_list[iq]
            is_gap = q_is_gap_list[iq]
            raw_idx = q_kept_list[iq]
            iq += 1
            next_q_ts = q_ts_list[iq] if iq < n_q else inf_ts

            price_changed = (not has_quote) or (new_bid != cur_bid) or (new_ask != cur_ask)
            cur_bid = new_bid
            cur_ask = new_ask
            cur_bq = new_bq
            cur_aq = new_aq
            cur_mid = 0.5 * (new_bid + new_ask)
            cur_raw_idx = raw_idx
            has_quote = True

            if inv_qty != 0.0 and price_changed:
                abs_inv_now = abs(inv_qty * cur_mid)
                if abs_inv_now > peak_abs_inv_notional:
                    peak_abs_inv_notional = abs_inv_now
                eq_now = init_cap + cash_delta + inv_qty * cur_mid
                if eq_now > peak_equity:
                    peak_equity = eq_now
                elif peak_equity - eq_now > max_drawdown:
                    max_drawdown = peak_equity - eq_now

            # Evolve resting bid queue & check opposite-touch cross
            if bid_active:
                if ev_ts > bid_decision_ts and cur_ask <= bid_price + 1e-12:
                    fill_qty = bid_rem_qty
                    bid_rem_qty = 0.0
                    bid_queue = 0.0
                    notional = fill_qty * bid_price
                    fee = notional * maker_fee_rate
                    cash_delta -= notional + fee
                    inv_qty += fill_qty
                    total_fees += fee
                    turnover += notional
                    spread_pnl += fill_qty * (cur_mid - bid_price)
                    fills_total += 1
                    bid_fills += 1
                    if not bid_had_fill:
                        bid_had_fill = True
                        filled_quotes += 1
                    if bid_cxl_flight:
                        fills_during_cxl += 1
                    f_ts.append(ev_ts)
                    f_side.append(1)
                    f_price.append(bid_price)
                    f_qty.append(fill_qty)
                    f_mid.append(cur_mid)
                    f_cxl_flag.append(bid_cxl_flight)
                    bid_active = False
                    bid_cxl_flight = False
                    bid_cxl_ts = inf_ts
                    eq_now = init_cap + cash_delta + inv_qty * cur_mid
                    if eq_now > peak_equity:
                        peak_equity = eq_now
                    elif peak_equity - eq_now > max_drawdown:
                        max_drawdown = peak_equity - eq_now
                elif raw_idx > bid_last_raw_idx:
                    if cur_bid < bid_price - half_tick:
                        bid_queue = 0.0
                        bid_last_lqty = 0.0
                        bid_last_raw_idx = raw_idx
                    elif abs(cur_bid - bid_price) <= half_tick:
                        if is_gap:
                            if cancel_frac > 0.0:
                                if int(bid_zero_prefix[raw_idx]) > int(bid_zero_prefix[bid_last_raw_idx]):
                                    bid_queue = 0.0
                                else:
                                    bid_queue *= math.exp(
                                        float(bid_log_prefix[raw_idx]) - float(bid_log_prefix[bid_last_raw_idx])
                                    )
                        elif bid_last_lqty > 1e-12:
                            non_trd_drop = (bid_last_lqty - cur_bq) - bid_trd_vol
                            if non_trd_drop > 0.0:
                                dr = non_trd_drop / bid_last_lqty
                                if dr > 1.0:
                                    dr = 1.0
                                bid_queue *= 1.0 - cancel_frac * dr
                        elif bid_last_lqty < 0.0:
                            cap_q = cur_bq * q_scale
                            if bid_queue > cap_q:
                                bid_queue = cap_q
                        bid_last_lqty = cur_bq
                        bid_last_raw_idx = raw_idx
            bid_trd_vol = 0.0

            # Evolve resting ask queue & check opposite-touch cross
            if ask_active:
                if ev_ts > ask_decision_ts and cur_bid >= ask_price - 1e-12:
                    fill_qty = ask_rem_qty
                    ask_rem_qty = 0.0
                    ask_queue = 0.0
                    notional = fill_qty * ask_price
                    fee = notional * maker_fee_rate
                    cash_delta += notional - fee
                    inv_qty -= fill_qty
                    total_fees += fee
                    turnover += notional
                    spread_pnl += fill_qty * (ask_price - cur_mid)
                    fills_total += 1
                    ask_fills += 1
                    if not ask_had_fill:
                        ask_had_fill = True
                        filled_quotes += 1
                    if ask_cxl_flight:
                        fills_during_cxl += 1
                    f_ts.append(ev_ts)
                    f_side.append(-1)
                    f_price.append(ask_price)
                    f_qty.append(fill_qty)
                    f_mid.append(cur_mid)
                    f_cxl_flag.append(ask_cxl_flight)
                    ask_active = False
                    ask_cxl_flight = False
                    ask_cxl_ts = inf_ts
                    eq_now = init_cap + cash_delta + inv_qty * cur_mid
                    if eq_now > peak_equity:
                        peak_equity = eq_now
                    elif peak_equity - eq_now > max_drawdown:
                        max_drawdown = peak_equity - eq_now
                elif raw_idx > ask_last_raw_idx:
                    if cur_ask > ask_price + half_tick:
                        ask_queue = 0.0
                        ask_last_lqty = 0.0
                        ask_last_raw_idx = raw_idx
                    elif abs(cur_ask - ask_price) <= half_tick:
                        if is_gap:
                            if cancel_frac > 0.0:
                                if int(ask_zero_prefix[raw_idx]) > int(ask_zero_prefix[ask_last_raw_idx]):
                                    ask_queue = 0.0
                                else:
                                    ask_queue *= math.exp(
                                        float(ask_log_prefix[raw_idx]) - float(ask_log_prefix[ask_last_raw_idx])
                                    )
                        elif ask_last_lqty > 1e-12:
                            non_trd_drop = (ask_last_lqty - cur_aq) - ask_trd_vol
                            if non_trd_drop > 0.0:
                                dr = non_trd_drop / ask_last_lqty
                                if dr > 1.0:
                                    dr = 1.0
                                ask_queue *= 1.0 - cancel_frac * dr
                        elif ask_last_lqty < 0.0:
                            cap_q = cur_aq * q_scale
                            if ask_queue > cap_q:
                                ask_queue = cap_q
                        ask_last_lqty = cur_aq
                        ask_last_raw_idx = raw_idx
            ask_trd_vol = 0.0

            # Activate orders whose exact arrival timestamp equals this quote update
            # using the freshly updated BBO (strict post-only check).
            if bid_pend_new and bid_pend_act_ts == ev_ts:
                bid_pend_new = False
                bid_pend_act_ts = inf_ts
                if bid_pend_cxl_ts <= ev_ts:
                    bid_pend_cxl_ts = inf_ts
                elif bid_pend_price >= cur_ask - 1e-12:
                    post_only_rejections += 1
                    bid_pend_cxl_ts = inf_ts
                else:
                    bid_active = True
                    bid_price = bid_pend_price
                    bid_rem_qty = bid_pend_qty
                    bid_decision_ts = bid_pend_dec_ts
                    bid_had_fill = False
                    bid_cxl_flight = bid_pend_cxl_ts < inf_ts
                    bid_cxl_ts = bid_pend_cxl_ts
                    bid_pend_cxl_ts = inf_ts
                    bid_trd_vol = 0.0
                    bid_last_raw_idx = raw_idx
                    quotes_activated += 1
                    if abs(bid_price - cur_bid) <= half_tick:
                        bid_queue = cur_bq * q_scale
                        bid_last_lqty = cur_bq
                    elif bid_price > cur_bid + half_tick:
                        bid_queue = 0.0
                        bid_last_lqty = 0.0
                    else:
                        bid_queue = cur_bq * q_scale
                        bid_last_lqty = -1.0

            if ask_pend_new and ask_pend_act_ts == ev_ts:
                ask_pend_new = False
                ask_pend_act_ts = inf_ts
                if ask_pend_cxl_ts <= ev_ts:
                    ask_pend_cxl_ts = inf_ts
                elif ask_pend_price <= cur_bid + 1e-12:
                    post_only_rejections += 1
                    ask_pend_cxl_ts = inf_ts
                else:
                    ask_active = True
                    ask_price = ask_pend_price
                    ask_rem_qty = ask_pend_qty
                    ask_decision_ts = ask_pend_dec_ts
                    ask_had_fill = False
                    ask_cxl_flight = ask_pend_cxl_ts < inf_ts
                    ask_cxl_ts = ask_pend_cxl_ts
                    ask_pend_cxl_ts = inf_ts
                    ask_trd_vol = 0.0
                    ask_last_raw_idx = raw_idx
                    quotes_activated += 1
                    if abs(ask_price - cur_ask) <= half_tick:
                        ask_queue = cur_aq * q_scale
                        ask_last_lqty = cur_aq
                    elif ask_price < cur_ask - half_tick:
                        ask_queue = 0.0
                        ask_last_lqty = 0.0
                    else:
                        ask_queue = cur_aq * q_scale
                        ask_last_lqty = -1.0

            if price_changed or (not bid_active and not bid_pend_new) or (not ask_active and not ask_pend_new):
                run_decision = True

        # --- Step 3: Strategy Quoting & Adverse-Selection Cancel/Replace Decision ---
        if not run_decision:
            continue

        inv_notional = inv_qty * cur_mid
        adverse_bid = False
        adverse_ask = False

        if strategy_code == 0:
            shift_bps = 0.0
        elif strategy_code == 1:
            q_frac = inv_notional / max_inv_notional
            if q_frac > 1.0:
                q_frac = 1.0
            elif q_frac < -1.0:
                q_frac = -1.0
            shift_bps = -(inv_skew_bps + inv_gamma * cur_vol) * q_frac
        else:
            q_frac = inv_notional / max_inv_notional
            if q_frac > 1.0:
                q_frac = 1.0
            elif q_frac < -1.0:
                q_frac = -1.0
            shift_bps = -(inv_skew_bps + inv_gamma * cur_vol) * q_frac + alpha_weight * cur_alpha
            if cur_alpha >= alpha_thresh:
                adverse_ask = True
            elif cur_alpha <= -alpha_thresh:
                adverse_bid = True

        # Desired passive bid price (None = pull/suppress bid)
        desired_bid: float | None
        if inv_notional >= max_inv_notional or (adverse_bid and pull_adverse):
            desired_bid = None
        else:
            bid_backoff_bps = base_half_spread_bps + (-shift_bps if shift_bps < 0.0 else 0.0)
            raw_bid = cur_bid * (1.0 - bid_backoff_bps * 1e-4)
            if adverse_bid and not pull_adverse and raw_bid > cur_bid - alpha_backoff_px:
                raw_bid = cur_bid - alpha_backoff_px
            if improve_touch and strategy_code == 2 and adverse_ask and (cur_ask - cur_bid) >= 2.0 * tick_size - 1e-9:
                raw_bid = cur_bid + tick_size
            snapped_bid = math.floor(raw_bid * tick_inv + 1e-9) * tick_size
            if snapped_bid >= cur_ask - 1e-12:
                snapped_bid = math.floor((cur_ask - tick_size) * tick_inv + 1e-9) * tick_size
            desired_bid = snapped_bid if snapped_bid > 0.0 else None

        # Desired passive ask price (None = pull/suppress ask)
        desired_ask: float | None
        if inv_notional <= -max_inv_notional or (adverse_ask and pull_adverse):
            desired_ask = None
        else:
            ask_backoff_bps = base_half_spread_bps + (shift_bps if shift_bps > 0.0 else 0.0)
            raw_ask = cur_ask * (1.0 + ask_backoff_bps * 1e-4)
            if adverse_ask and not pull_adverse and raw_ask < cur_ask + alpha_backoff_px:
                raw_ask = cur_ask + alpha_backoff_px
            if improve_touch and strategy_code == 2 and adverse_bid and (cur_ask - cur_bid) >= 2.0 * tick_size - 1e-9:
                raw_ask = cur_ask - tick_size
            snapped_ask = math.ceil(raw_ask * tick_inv - 1e-9) * tick_size
            if snapped_ask <= cur_bid + 1e-12:
                snapped_ask = math.ceil((cur_bid + tick_size) * tick_inv - 1e-9) * tick_size
            desired_ask = snapped_ask

        # Reconcile BID side (preserve queue priority if price unchanged; arm exact refresh timer if throttled)
        bid_ref_wake_ts = inf_ts
        if bid_active and not bid_cxl_flight:
            if desired_bid is None or bid_price > desired_bid + half_tick:
                cancels_sent += 1
                if adverse_bid:
                    adverse_cancels_sent += 1
                if cancel_lat == 0:
                    bid_active = False
                else:
                    bid_cxl_flight = True
                    bid_cxl_ts = ev_ts + cancel_lat
            elif bid_price < desired_bid - half_tick:
                if ev_ts - bid_last_ref_ts >= quote_refresh_ms:
                    cancels_sent += 1
                    if cancel_lat == 0:
                        bid_active = False
                    else:
                        bid_cxl_flight = True
                        bid_cxl_ts = ev_ts + cancel_lat
                else:
                    bid_ref_wake_ts = bid_last_ref_ts + quote_refresh_ms

        if bid_pend_new and (desired_bid is None or bid_pend_price > desired_bid + half_tick):
            cxl_arrival = ev_ts + cancel_lat
            if cxl_arrival < bid_pend_cxl_ts:
                bid_pend_cxl_ts = cxl_arrival
                cancels_sent += 1
                if adverse_bid:
                    adverse_cancels_sent += 1

        if desired_bid is not None and not bid_active and not bid_pend_new:
            if ev_ts - bid_last_ref_ts >= quote_refresh_ms:
                bid_room = max_inv_notional - inv_notional
                bid_order_notional = quote_notional if quote_notional < bid_room else bid_room
                qty = (
                    math.floor((bid_order_notional / desired_bid) * lot_inv + 1e-12) * lot_size
                    if bid_order_notional > 0.0
                    else 0.0
                )
                if qty > 0.0:
                    quotes_submitted += 1
                    bid_last_ref_ts = ev_ts
                    if order_lat == 0:
                        if desired_bid >= cur_ask - 1e-12:
                            post_only_rejections += 1
                        else:
                            bid_active = True
                            bid_price = desired_bid
                            bid_rem_qty = qty
                            bid_decision_ts = ev_ts
                            bid_had_fill = False
                            bid_cxl_flight = False
                            bid_cxl_ts = inf_ts
                            bid_trd_vol = 0.0
                            bid_last_raw_idx = cur_raw_idx
                            quotes_activated += 1
                            if abs(bid_price - cur_bid) <= half_tick:
                                bid_queue = cur_bq * q_scale
                                bid_last_lqty = cur_bq
                            elif bid_price > cur_bid + half_tick:
                                bid_queue = 0.0
                                bid_last_lqty = 0.0
                            else:
                                bid_queue = cur_bq * q_scale
                                bid_last_lqty = -1.0
                    else:
                        bid_pend_new = True
                        bid_pend_price = desired_bid
                        bid_pend_qty = qty
                        bid_pend_dec_ts = ev_ts
                        bid_pend_act_ts = ev_ts + order_lat
                        bid_pend_cxl_ts = inf_ts
            else:
                bid_ref_wake_ts = bid_last_ref_ts + quote_refresh_ms

        # Reconcile ASK side (preserve queue priority if price unchanged; arm exact refresh timer if throttled)
        ask_ref_wake_ts = inf_ts
        if ask_active and not ask_cxl_flight:
            if desired_ask is None or ask_price < desired_ask - half_tick:
                cancels_sent += 1
                if adverse_ask:
                    adverse_cancels_sent += 1
                if cancel_lat == 0:
                    ask_active = False
                else:
                    ask_cxl_flight = True
                    ask_cxl_ts = ev_ts + cancel_lat
            elif ask_price > desired_ask + half_tick:
                if ev_ts - ask_last_ref_ts >= quote_refresh_ms:
                    cancels_sent += 1
                    if cancel_lat == 0:
                        ask_active = False
                    else:
                        ask_cxl_flight = True
                        ask_cxl_ts = ev_ts + cancel_lat
                else:
                    ask_ref_wake_ts = ask_last_ref_ts + quote_refresh_ms

        if ask_pend_new and (desired_ask is None or ask_pend_price < desired_ask - half_tick):
            cxl_arrival = ev_ts + cancel_lat
            if cxl_arrival < ask_pend_cxl_ts:
                ask_pend_cxl_ts = cxl_arrival
                cancels_sent += 1
                if adverse_ask:
                    adverse_cancels_sent += 1

        if desired_ask is not None and not ask_active and not ask_pend_new:
            if ev_ts - ask_last_ref_ts >= quote_refresh_ms:
                ask_room = max_inv_notional + inv_notional
                ask_order_notional = quote_notional if quote_notional < ask_room else ask_room
                qty = (
                    math.floor((ask_order_notional / desired_ask) * lot_inv + 1e-12) * lot_size
                    if ask_order_notional > 0.0
                    else 0.0
                )
                if qty > 0.0:
                    quotes_submitted += 1
                    ask_last_ref_ts = ev_ts
                    if order_lat == 0:
                        if desired_ask <= cur_bid + 1e-12:
                            post_only_rejections += 1
                        else:
                            ask_active = True
                            ask_price = desired_ask
                            ask_rem_qty = qty
                            ask_decision_ts = ev_ts
                            ask_had_fill = False
                            ask_cxl_flight = False
                            ask_cxl_ts = inf_ts
                            ask_trd_vol = 0.0
                            ask_last_raw_idx = cur_raw_idx
                            quotes_activated += 1
                            if abs(ask_price - cur_ask) <= half_tick:
                                ask_queue = cur_aq * q_scale
                                ask_last_lqty = cur_aq
                            elif ask_price < cur_ask - half_tick:
                                ask_queue = 0.0
                                ask_last_lqty = 0.0
                            else:
                                ask_queue = cur_aq * q_scale
                                ask_last_lqty = -1.0
                    else:
                        ask_pend_new = True
                        ask_pend_price = desired_ask
                        ask_pend_qty = qty
                        ask_pend_dec_ts = ev_ts
                        ask_pend_act_ts = ev_ts + order_lat
                        ask_pend_cxl_ts = inf_ts
            else:
                ask_ref_wake_ts = ask_last_ref_ts + quote_refresh_ms

        # Apply any remaining dropped raw quotes sharing the exact same timestamp ev_ts.
        if timer_post_raw_idx > cur_raw_idx:
            cur_bq = float(raw_bq_arr[timer_post_raw_idx])
            cur_aq = float(raw_aq_arr[timer_post_raw_idx])
            cur_raw_idx = timer_post_raw_idx
            if bid_active and timer_post_raw_idx > bid_last_raw_idx and abs(cur_bid - bid_price) <= half_tick:
                if cancel_frac > 0.0:
                    if int(bid_zero_prefix[timer_post_raw_idx]) > int(bid_zero_prefix[bid_last_raw_idx]):
                        bid_queue = 0.0
                    else:
                        bid_queue *= math.exp(
                            float(bid_log_prefix[timer_post_raw_idx]) - float(bid_log_prefix[bid_last_raw_idx])
                        )
                bid_last_raw_idx = timer_post_raw_idx
                bid_last_lqty = cur_bq
            if ask_active and timer_post_raw_idx > ask_last_raw_idx and abs(cur_ask - ask_price) <= half_tick:
                if cancel_frac > 0.0:
                    if int(ask_zero_prefix[timer_post_raw_idx]) > int(ask_zero_prefix[ask_last_raw_idx]):
                        ask_queue = 0.0
                    else:
                        ask_queue *= math.exp(
                            float(ask_log_prefix[timer_post_raw_idx]) - float(ask_log_prefix[ask_last_raw_idx])
                        )
                ask_last_raw_idx = timer_post_raw_idx
                ask_last_lqty = cur_aq

    # --- Post-loop Accounting & Exact Microstructure Attribution ---
    final_ts = prev_ts
    session_duration_ms = max(0, final_ts - first_ts)
    mean_abs_inv = abs_inv_time_integral / session_duration_ms if session_duration_ms > 0 else abs(inv_qty * cur_mid)
    final_inv_notional = inv_qty * cur_mid

    net_mtm_pnl = cash_delta + inv_qty * cur_mid
    gross_mtm_pnl = net_mtm_pnl + total_fees
    inventory_pnl = gross_mtm_pnl - spread_pnl  # Exact identity: spread_pnl + inventory_pnl == gross_mtm_pnl

    flatten_cost = 0.0
    if config.flatten_at_end and abs(inv_qty) > 1e-12:
        flatten_price = cur_bid if inv_qty > 0.0 else cur_ask
        half_spread_slip = abs(inv_qty) * abs(cur_mid - flatten_price)
        flatten_fee = abs(inv_qty) * flatten_price * taker_fee_rate
        flatten_cost = half_spread_slip + flatten_fee
    net_flattened_pnl = net_mtm_pnl - flatten_cost

    # Close out final day & hour buckets (booking end-of-session flatten cost to the final bucket).
    final_equity = init_cap + net_flattened_pnl
    if final_equity > peak_equity:
        peak_equity = final_equity
    elif peak_equity - final_equity > max_drawdown:
        max_drawdown = peak_equity - final_equity

    daily_pnl_by_id[cur_day_id] = daily_pnl_by_id.get(cur_day_id, 0.0) + (final_equity - day_start_equity)
    hourly_pnl.append(final_equity - hour_start_equity)
    daily_pnl = {
        datetime.fromtimestamp(day_id * 86_400, tz=timezone.utc).date().isoformat(): pnl
        for day_id, pnl in sorted(daily_pnl_by_id.items())
    }

    daily_returns = [pnl / init_cap for pnl in daily_pnl.values()]
    hourly_returns = [pnl / init_cap for pnl in hourly_pnl]
    daily_sharpe = _sharpe(daily_returns, periods_per_year=config.periods_per_year)
    hourly_sharpe = _sharpe(hourly_returns, periods_per_year=24.0 * config.periods_per_year)

    gross_spread_bps = (spread_pnl / turnover * 10_000.0) if turnover > 0.0 else 0.0
    net_pnl_bps = (net_flattened_pnl / turnover * 10_000.0) if turnover > 0.0 else 0.0
    fill_rate = filled_quotes / quotes_activated if quotes_activated > 0 else 0.0

    # Vectorized Post-Fill Markout, Adverse Selection, and Realized Spread Decomposition
    fill_ts_arr = np.asarray(f_ts, dtype=np.int64)
    fill_side_arr = np.asarray(f_side, dtype=np.int8)
    fill_price_arr = np.asarray(f_price, dtype=np.float64)
    fill_qty_arr = np.asarray(f_qty, dtype=np.float64)
    fill_mid_arr = np.asarray(f_mid, dtype=np.float64)
    fill_cxl_arr = np.asarray(f_cxl_flag, dtype=np.bool_)

    (
        markout_bps,
        adverse_selection_bps,
        realized_spread_bps,
        net_realized_spread_bps,
        markout_counts,
        fill_half_spread_arr,
    ) = _compute_markout_curves(
        raw_quote_ts_ms=raw_stream.quote_ts_ms,
        raw_bid=raw_stream.bid,
        raw_ask=raw_stream.ask,
        fill_ts_ms=fill_ts_arr,
        fill_side=fill_side_arr,
        fill_price=fill_price_arr,
        fill_qty=fill_qty_arr,
        fill_mid=fill_mid_arr,
        horizons_ms=config.markout_horizons_ms,
        maker_fee_bps=config.maker_fee_bps,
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
        strategy=config.strategy,
        fills_total=fills_total,
        bid_fills=bid_fills,
        ask_fills=ask_fills,
        quotes_submitted=quotes_submitted,
        quotes_activated=quotes_activated,
        post_only_rejections=post_only_rejections,
        cancels_sent=cancels_sent,
        adverse_cancels_sent=adverse_cancels_sent,
        fills_during_cancel_flight=fills_during_cxl,
        fill_rate=fill_rate,
        turnover_notional=turnover,
        gross_spread_captured_bps=gross_spread_bps,
        maker_fee_bps=config.maker_fee_bps,
        total_fees_usd=total_fees,
        spread_pnl_usd=spread_pnl,
        inventory_pnl_usd=inventory_pnl,
        gross_mtm_pnl_usd=gross_mtm_pnl,
        net_mtm_pnl_usd=net_mtm_pnl,
        flatten_cost_usd=flatten_cost,
        net_flattened_pnl_usd=net_flattened_pnl,
        net_pnl_bps_on_turnover=net_pnl_bps,
        final_inventory_qty=inv_qty,
        final_inventory_notional=final_inv_notional,
        peak_abs_inventory_notional=peak_abs_inv_notional,
        mean_abs_inventory_notional=mean_abs_inv,
        max_drawdown_usd=max_drawdown,
        max_drawdown_bps_on_capital=max_drawdown / init_cap * 10_000.0,
        daily_pnl=daily_pnl,
        hourly_pnl=hourly_pnl,
        daily_sharpe=daily_sharpe,
        hourly_sharpe=hourly_sharpe,
        markout_bps=markout_bps,
        adverse_selection_bps=adverse_selection_bps,
        realized_spread_bps=realized_spread_bps,
        net_realized_spread_bps=net_realized_spread_bps,
        markout_counts=markout_counts,
        events_processed=events_processed,
        elapsed_seconds=time.perf_counter() - t0,
        initial_capital=init_cap,
        session_duration_ms=session_duration_ms,
        fill_records=fill_records,
    )


def compare_mm_strategies(
    stream: RawTickStream | PreparedTickStream,
    signals: AlphaSignalStream | None,
    *,
    base_config: MarketMakerConfig,
    strategies: tuple[str, ...] = ("naive_mm", "inventory_mm", "alpha_skew_mm"),
    return_fills: bool = False,
) -> dict[str, MarketMakerResult]:
    """Run clean A/B attribution across strategies on the exact same prepared tick stream."""
    prepared = (
        stream
        if isinstance(stream, PreparedTickStream)
        else prepare_tick_stream(stream, signals, coalesce_same_price=base_config.coalesce_same_price)
    )
    results: dict[str, MarketMakerResult] = {}
    for strategy in strategies:
        cfg = MarketMakerConfig(
            strategy=strategy,
            quote_notional=base_config.quote_notional,
            max_inventory_notional=base_config.max_inventory_notional,
            tick_size=base_config.tick_size,
            lot_size=base_config.lot_size,
            maker_fee_bps=base_config.maker_fee_bps,
            taker_fee_bps=base_config.taker_fee_bps,
            order_latency_ms=base_config.order_latency_ms,
            cancel_latency_ms=base_config.cancel_latency_ms,
            queue_position_scale=base_config.queue_position_scale,
            cancel_ahead_fraction=base_config.cancel_ahead_fraction,
            quote_refresh_ms=base_config.quote_refresh_ms,
            inventory_skew_bps=base_config.inventory_skew_bps,
            inventory_risk_aversion=base_config.inventory_risk_aversion,
            base_half_spread_bps=base_config.base_half_spread_bps,
            alpha_skew_weight=base_config.alpha_skew_weight,
            alpha_cancel_threshold_bps=base_config.alpha_cancel_threshold_bps,
            alpha_backoff_ticks=base_config.alpha_backoff_ticks,
            pull_adverse_quote=base_config.pull_adverse_quote,
            improve_touch_on_alpha=base_config.improve_touch_on_alpha,
            markout_horizons_ms=base_config.markout_horizons_ms,
            initial_capital=base_config.initial_capital,
            flatten_at_end=base_config.flatten_at_end,
            periods_per_year=base_config.periods_per_year,
            coalesce_same_price=base_config.coalesce_same_price,
        )
        results[strategy] = simulate_market_maker(prepared, cfg, signals=signals, return_fills=return_fills)
    return results


def reprice_with_maker_fee(
    result: MarketMakerResult,
    maker_fee_bps: float,
    *,
    periods_per_year: float = 365.0,
) -> MarketMakerResult:
    """Exact post-hoc maker fee tier repricing (quoting/fills are invariant to fee rebates).

    When `result.fill_records` is available, daily PnL buckets are adjusted by
    exact per-day fill turnover; otherwise the total fee delta is distributed
    proportionally across days.
    """
    if not math.isfinite(maker_fee_bps):
        raise ValueError("maker_fee_bps must be finite")
    delta_fee_bps = maker_fee_bps - result.maker_fee_bps
    new_total_fees = result.turnover_notional * maker_fee_bps / 10_000.0
    fee_delta_usd = new_total_fees - result.total_fees_usd

    new_net_mtm = result.gross_mtm_pnl_usd - new_total_fees
    new_net_flattened = new_net_mtm - result.flatten_cost_usd
    new_net_bps = (new_net_flattened / result.turnover_notional * 10_000.0) if result.turnover_notional > 0.0 else 0.0
    new_net_realized = {
        h: (val - maker_fee_bps if result.markout_counts.get(h, 0) > 0 else 0.0)
        for h, val in result.realized_spread_bps.items()
    }

    new_daily = dict(result.daily_pnl)
    if result.fill_records is not None and len(result.fill_records.fill_ts_ms) > 0:
        day_ids = result.fill_records.fill_ts_ms // 86_400_000
        notionals = result.fill_records.fill_qty * result.fill_records.fill_price
        for day_id in np.unique(day_ids):
            day_str = datetime.fromtimestamp(int(day_id) * 86_400, tz=timezone.utc).date().isoformat()
            day_notional = float(np.sum(notionals[day_ids == day_id]))
            new_daily[day_str] = new_daily.get(day_str, 0.0) - day_notional * delta_fee_bps / 10_000.0
    elif new_daily and fee_delta_usd != 0.0:
        per_day_delta = fee_delta_usd / len(new_daily)
        for day_str in new_daily:
            new_daily[day_str] -= per_day_delta

    new_hourly = list(result.hourly_pnl)
    if new_hourly and fee_delta_usd != 0.0:
        per_hour_delta = fee_delta_usd / len(new_hourly)
        new_hourly = [val - per_hour_delta for val in new_hourly]

    init_cap = result.initial_capital
    daily_returns = [pnl / init_cap for pnl in new_daily.values()]
    hourly_returns = [pnl / init_cap for pnl in new_hourly]

    return MarketMakerResult(
        strategy=result.strategy,
        fills_total=result.fills_total,
        bid_fills=result.bid_fills,
        ask_fills=result.ask_fills,
        quotes_submitted=result.quotes_submitted,
        quotes_activated=result.quotes_activated,
        post_only_rejections=result.post_only_rejections,
        cancels_sent=result.cancels_sent,
        adverse_cancels_sent=result.adverse_cancels_sent,
        fills_during_cancel_flight=result.fills_during_cancel_flight,
        fill_rate=result.fill_rate,
        turnover_notional=result.turnover_notional,
        gross_spread_captured_bps=result.gross_spread_captured_bps,
        maker_fee_bps=maker_fee_bps,
        total_fees_usd=new_total_fees,
        spread_pnl_usd=result.spread_pnl_usd,
        inventory_pnl_usd=result.inventory_pnl_usd,
        gross_mtm_pnl_usd=result.gross_mtm_pnl_usd,
        net_mtm_pnl_usd=new_net_mtm,
        flatten_cost_usd=result.flatten_cost_usd,
        net_flattened_pnl_usd=new_net_flattened,
        net_pnl_bps_on_turnover=new_net_bps,
        final_inventory_qty=result.final_inventory_qty,
        final_inventory_notional=result.final_inventory_notional,
        peak_abs_inventory_notional=result.peak_abs_inventory_notional,
        mean_abs_inventory_notional=result.mean_abs_inventory_notional,
        max_drawdown_usd=result.max_drawdown_usd,
        max_drawdown_bps_on_capital=result.max_drawdown_bps_on_capital,
        daily_pnl=new_daily,
        hourly_pnl=new_hourly,
        daily_sharpe=_sharpe(daily_returns, periods_per_year=periods_per_year),
        hourly_sharpe=_sharpe(hourly_returns, periods_per_year=24.0 * periods_per_year),
        markout_bps=dict(result.markout_bps),
        adverse_selection_bps=dict(result.adverse_selection_bps),
        realized_spread_bps=dict(result.realized_spread_bps),
        net_realized_spread_bps=new_net_realized,
        markout_counts=dict(result.markout_counts),
        events_processed=result.events_processed,
        elapsed_seconds=result.elapsed_seconds,
        initial_capital=init_cap,
        session_duration_ms=result.session_duration_ms,
        fill_records=result.fill_records,
    )


def aggregate_market_maker_sessions(
    sessions: list[MarketMakerResult],
    *,
    periods_per_year: float = 365.0,
) -> MarketMakerResult:
    """Combine per-day simulation results into an exact multi-day summary."""
    if not sessions:
        raise ValueError("sessions cannot be empty")
    strategy = sessions[0].strategy
    maker_fee_bps = sessions[0].maker_fee_bps
    init_cap = sessions[0].initial_capital
    if any(s.strategy != strategy for s in sessions):
        raise ValueError("all sessions must share the same strategy")

    fills_total = sum(s.fills_total for s in sessions)
    bid_fills = sum(s.bid_fills for s in sessions)
    ask_fills = sum(s.ask_fills for s in sessions)
    quotes_submitted = sum(s.quotes_submitted for s in sessions)
    quotes_activated = sum(s.quotes_activated for s in sessions)
    filled_quotes_est = sum(s.fill_rate * s.quotes_activated for s in sessions)
    fill_rate = filled_quotes_est / quotes_activated if quotes_activated > 0 else 0.0
    post_only_rejections = sum(s.post_only_rejections for s in sessions)
    cancels_sent = sum(s.cancels_sent for s in sessions)
    adverse_cancels_sent = sum(s.adverse_cancels_sent for s in sessions)
    fills_during_cxl = sum(s.fills_during_cancel_flight for s in sessions)

    turnover = sum(s.turnover_notional for s in sessions)
    total_fees = sum(s.total_fees_usd for s in sessions)
    spread_pnl = sum(s.spread_pnl_usd for s in sessions)
    inventory_pnl = sum(s.inventory_pnl_usd for s in sessions)
    gross_mtm = sum(s.gross_mtm_pnl_usd for s in sessions)
    net_mtm = sum(s.net_mtm_pnl_usd for s in sessions)
    flatten_cost = sum(s.flatten_cost_usd for s in sessions)
    net_flattened = sum(s.net_flattened_pnl_usd for s in sessions)
    gross_spread_bps = (spread_pnl / turnover * 10_000.0) if turnover > 0.0 else 0.0
    net_pnl_bps = (net_flattened / turnover * 10_000.0) if turnover > 0.0 else 0.0

    daily_pnl: dict[str, float] = {}
    hourly_pnl: list[float] = []
    for s in sessions:
        for day, pnl in s.daily_pnl.items():
            daily_pnl[day] = daily_pnl.get(day, 0.0) + pnl
        hourly_pnl.extend(s.hourly_pnl)
    daily_pnl = dict(sorted(daily_pnl.items()))

    cum = 0.0
    peak = 0.0
    dd = max(s.max_drawdown_usd for s in sessions)
    for hpnl in hourly_pnl:
        cum += hpnl
        if cum > peak:
            peak = cum
        elif peak - cum > dd:
            dd = peak - cum

    total_dur = sum(s.session_duration_ms for s in sessions)
    mean_abs_inv = (
        sum(s.mean_abs_inventory_notional * s.session_duration_ms for s in sessions) / total_dur
        if total_dur > 0
        else sum(s.mean_abs_inventory_notional for s in sessions) / len(sessions)
    )
    peak_abs_inv = max(s.peak_abs_inventory_notional for s in sessions)

    horizons = sorted({h for s in sessions for h in s.markout_bps})
    markout_bps: dict[int, float] = {}
    adverse_selection_bps: dict[int, float] = {}
    realized_spread_bps: dict[int, float] = {}
    net_realized_spread_bps: dict[int, float] = {}
    markout_counts: dict[int, int] = {}
    for h in horizons:
        total_cnt = sum(s.markout_counts.get(h, 0) for s in sessions)
        markout_counts[h] = total_cnt
        if total_cnt > 0:
            weights = [
                (s.turnover_notional * (s.markout_counts.get(h, 0) / s.fills_total)) if s.fills_total > 0 else 0.0
                for s in sessions
            ]
            w_sum = sum(weights)
            if w_sum > 0.0:
                markout_bps[h] = (
                    sum(w * s.markout_bps.get(h, 0.0) for w, s in zip(weights, sessions, strict=True)) / w_sum
                )
                adverse_selection_bps[h] = (
                    sum(w * s.adverse_selection_bps.get(h, 0.0) for w, s in zip(weights, sessions, strict=True)) / w_sum
                )
                realized_spread_bps[h] = (
                    sum(w * s.realized_spread_bps.get(h, 0.0) for w, s in zip(weights, sessions, strict=True)) / w_sum
                )
            else:
                markout_bps[h] = 0.0
                adverse_selection_bps[h] = 0.0
                realized_spread_bps[h] = 0.0
        else:
            markout_bps[h] = 0.0
            adverse_selection_bps[h] = 0.0
            realized_spread_bps[h] = 0.0
        net_realized_spread_bps[h] = realized_spread_bps[h] - maker_fee_bps if total_cnt > 0 else 0.0

    daily_returns = [pnl / init_cap for pnl in daily_pnl.values()]
    hourly_returns = [pnl / init_cap for pnl in hourly_pnl]

    return MarketMakerResult(
        strategy=strategy,
        fills_total=fills_total,
        bid_fills=bid_fills,
        ask_fills=ask_fills,
        quotes_submitted=quotes_submitted,
        quotes_activated=quotes_activated,
        post_only_rejections=post_only_rejections,
        cancels_sent=cancels_sent,
        adverse_cancels_sent=adverse_cancels_sent,
        fills_during_cancel_flight=fills_during_cxl,
        fill_rate=fill_rate,
        turnover_notional=turnover,
        gross_spread_captured_bps=gross_spread_bps,
        maker_fee_bps=maker_fee_bps,
        total_fees_usd=total_fees,
        spread_pnl_usd=spread_pnl,
        inventory_pnl_usd=inventory_pnl,
        gross_mtm_pnl_usd=gross_mtm,
        net_mtm_pnl_usd=net_mtm,
        flatten_cost_usd=flatten_cost,
        net_flattened_pnl_usd=net_flattened,
        net_pnl_bps_on_turnover=net_pnl_bps,
        final_inventory_qty=sessions[-1].final_inventory_qty,
        final_inventory_notional=sessions[-1].final_inventory_notional,
        peak_abs_inventory_notional=peak_abs_inv,
        mean_abs_inventory_notional=mean_abs_inv,
        max_drawdown_usd=dd,
        max_drawdown_bps_on_capital=dd / init_cap * 10_000.0,
        daily_pnl=daily_pnl,
        hourly_pnl=hourly_pnl,
        daily_sharpe=_sharpe(daily_returns, periods_per_year=periods_per_year),
        hourly_sharpe=_sharpe(hourly_returns, periods_per_year=24.0 * periods_per_year),
        markout_bps=markout_bps,
        adverse_selection_bps=adverse_selection_bps,
        realized_spread_bps=realized_spread_bps,
        net_realized_spread_bps=net_realized_spread_bps,
        markout_counts=markout_counts,
        events_processed=sum(s.events_processed for s in sessions),
        elapsed_seconds=sum(s.elapsed_seconds for s in sessions),
        initial_capital=init_cap,
        session_duration_ms=total_dur,
        fill_records=None,
    )


def _compute_markout_curves(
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
    # Turnover-consistent numeraire (fill_price) so weighted mean half-spread equals
    # spread_pnl_usd / turnover_notional * 1e4 AND half_spread - adverse_selection == markout == realized_spread exactly.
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
