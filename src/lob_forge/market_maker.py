from __future__ import annotations

import math
import time
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

EVENT_ALPHA_FEATURE_NAMES: tuple[str, ...] = (
    "top_imbalance",
    "microprice_dev_bps",
    "ofi_200ms",
    "ofi_1s",
    "tfi_200ms",
    "tfi_1s",
    "signed_trade_ratio_200ms",
    "ret_200ms_bps",
)

# Zero-fit causal directional heuristic prior (used only when no fitted weights are supplied).
_DEFAULT_EVENT_ALPHA_WEIGHTS: tuple[float, ...] = (
    0.20,  # top_imbalance
    0.50,  # microprice_dev_bps
    0.15,  # ofi_200ms
    0.05,  # ofi_1s
    0.15,  # tfi_200ms
    0.05,  # tfi_1s
    0.20,  # signed_trade_ratio_200ms
    0.05,  # ret_200ms_bps
)

EventOfiTransform = Literal["signed_log", "rolling_mean_depth"]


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
    strategy: str = "alpha_skew_mm"  # "naive_mm" | "inventory_mm" | "alpha_skew_mm" | "queue_preserve_mm"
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
    queue_preserve_fraction: float = 0.35
    hysteresis_override_bps: float = 0.75
    passive_offset_ticks: int = 0
    vol_spread_mult: float = 0.0
    min_spread_bps: float = 0.0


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
class MakerFeePath:
    """Maker fees along the equity path, enough to restate PnL and drawdown exactly at another maker fee.

    `hourly`, `daily` and `sampled` hold (fees paid, maker turnover). `sessions` has one array per session and one row
    per stretch between fills: fees so far, turnover so far, highest equity, lowest equity, drawdown inside the stretch.
    """

    hourly: NDArray[np.float64]
    daily: dict[str, tuple[float, float]]
    sessions: tuple[NDArray[np.float64], ...]
    sampled: NDArray[np.float64]

    def repriced(self, maker_fee_bps: float) -> MakerFeePath:
        rate = maker_fee_bps / 10_000.0

        def _rows(rows: NDArray[np.float64]) -> NDArray[np.float64]:
            out = rows.copy()
            out[:, 0] = rows[:, 1] * rate
            out[:, 2:4] += (rows[:, 0] - out[:, 0])[:, None]
            return out

        return MakerFeePath(
            hourly=_rows(self.hourly),
            daily={day: (turnover * rate, turnover) for day, (_, turnover) in self.daily.items()},
            sessions=tuple(_rows(rows) for rows in self.sessions),
            sampled=_rows(self.sampled),
        )

    def session_drawdown(self) -> float:
        """Largest peak-to-trough equity loss within any one session."""
        worst = 0.0
        for rows in self.sessions:
            worst = max(worst, float(np.max(rows[:, 4])))
            if len(rows) > 1:
                worst = max(worst, float(np.max(np.maximum.accumulate(rows[:, 2])[:-1] - rows[1:, 3])))
        return worst


def _fee_rows(rows: Sequence[tuple[float, ...]], width: int = 2) -> NDArray[np.float64]:
    return np.asarray(rows, dtype=np.float64).reshape(-1, width)


def _join_fee_paths(paths: Sequence[MakerFeePath | None]) -> MakerFeePath | None:
    """Join consecutive sessions; `sampled` stays cumulative across them."""
    kept = [path for path in paths if path is not None]
    if len(kept) != len(paths):
        return None
    daily: dict[str, tuple[float, float]] = {}
    sampled: list[NDArray[np.float64]] = []
    offset = np.zeros(2, dtype=np.float64)
    for path in kept:
        for day, (fees, turnover) in path.daily.items():
            old = daily.get(day, (0.0, 0.0))
            daily[day] = (old[0] + fees, old[1] + turnover)
        sampled.append(path.sampled + offset)
        offset = offset + path.hourly.sum(axis=0)
    return MakerFeePath(
        hourly=np.concatenate([path.hourly for path in kept]),
        daily=dict(sorted(daily.items())),
        sessions=tuple(rows for path in kept for rows in path.sessions),
        sampled=np.concatenate(sampled),
    )


def _drawdown_across_hours(session_drawdown: float, hourly_pnl: Sequence[float]) -> float:
    """Extend the worst single-session drawdown with losses that build up across sessions."""
    cum = 0.0
    peak = 0.0
    for pnl in hourly_pnl:
        cum += pnl
        if cum > peak:
            peak = cum
        elif peak - cum > session_drawdown:
            session_drawdown = peak - cum
    return session_drawdown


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
    hysteresis_holds: int = 0
    fee_path: MakerFeePath | None = field(default=None, repr=False, compare=False)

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
            "hysteresis_holds": self.hysteresis_holds,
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
    if config.strategy not in {"naive_mm", "inventory_mm", "alpha_skew_mm", "queue_preserve_mm"}:
        raise ValueError("strategy must be 'naive_mm', 'inventory_mm', 'alpha_skew_mm', or 'queue_preserve_mm'")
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
        config.hysteresis_override_bps,
        config.vol_spread_mult,
        config.min_spread_bps,
    )
    if not all(math.isfinite(v) and v >= 0.0 for v in finite_nonneg):
        raise ValueError("skew, spread, threshold, hysteresis, and taker_fee_bps parameters must be finite non-negative")
    if not math.isfinite(config.maker_fee_bps):
        raise ValueError("maker_fee_bps must be finite")
    if (
        min(
            config.order_latency_ms,
            config.cancel_latency_ms,
            config.quote_refresh_ms,
            config.alpha_backoff_ticks,
            config.passive_offset_ticks,
        )
        < 0
    ):
        raise ValueError(
            "latency, quote_refresh_ms, alpha_backoff_ticks, and passive_offset_ticks must be non-negative"
        )
    if not math.isfinite(config.queue_position_scale) or not 0.0 <= config.queue_position_scale <= 1.0:
        raise ValueError("queue_position_scale must be finite and in [0, 1]")
    if not math.isfinite(config.cancel_ahead_fraction) or not 0.0 <= config.cancel_ahead_fraction <= 1.0:
        raise ValueError("cancel_ahead_fraction must be finite and in [0, 1]")
    if not math.isfinite(config.queue_preserve_fraction) or not 0.0 <= config.queue_preserve_fraction <= 1.0:
        raise ValueError("queue_preserve_fraction must be finite and in [0, 1]")
    if any(h <= 0 for h in config.markout_horizons_ms):
        raise ValueError("markout_horizons_ms must contain positive integers")


def prepare_tick_stream(
    stream: RawTickStream,
    signals: AlphaSignalStream | None = None,
    *,
    coalesce_same_price: bool = True,
    extra_signal_ts_ms: Sequence[NDArray[np.int64]] | None = None,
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

    sig_parts: list[NDArray[np.int64]] = []
    if signals is not None and len(signals.signal_ts_ms) > 0:
        sig_parts.append(np.ascontiguousarray(signals.signal_ts_ms, dtype=np.int64))
    if extra_signal_ts_ms is not None:
        for extra in extra_signal_ts_ms:
            arr = np.ascontiguousarray(extra, dtype=np.int64)
            if len(arr) > 0:
                sig_parts.append(arr)
    if len(sig_parts) == 0:
        s_ts = np.empty(0, dtype=np.int64)
    elif len(sig_parts) == 1:
        s_ts = sig_parts[0]
    else:
        s_ts = np.unique(np.concatenate(sig_parts)).astype(np.int64)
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


_END_TS = 1 << 62  # later than any event, closes the timestamp lists


@dataclass(frozen=True)
class _SimBuffers:
    """Reusable pre-materialized buffers for repeated simulations on one PreparedTickStream."""

    prepared: PreparedTickStream
    cancel_ahead_fraction: float
    raw_q_ts: NDArray[np.int64]
    raw_bq_arr: NDArray[np.float64]
    raw_aq_arr: NDArray[np.float64]
    bid_zero_prefix: NDArray[np.int32]
    ask_zero_prefix: NDArray[np.int32]
    bid_log_prefix: NDArray[np.float64]
    ask_log_prefix: NDArray[np.float64]
    q_ts_list: list[int]
    q_bid_list: list[float]
    q_ask_list: list[float]
    q_bq_list: list[float]
    q_aq_list: list[float]
    q_is_gap_list: list[bool]
    q_kept_list: list[int]
    q_code_list: list[int]  # 0: same BBO prices, 1: same but other quotes of its millisecond were dropped, 2: new prices
    q_bid_keep_list: list[float]  # share of the bid queue left by cancellations since the previous kept quote
    q_ask_keep_list: list[float]
    t_ts_list: list[int]
    t_px_list: list[float]
    t_qty_list: list[float]
    t_sell_list: list[bool]


def _build_sim_buffers(prepared: PreparedTickStream, cancel_ahead_fraction: float) -> _SimBuffers:
    raw_stream = prepared.raw
    raw_q_ts = np.ascontiguousarray(raw_stream.quote_ts_ms, dtype=np.int64)
    raw_bq_arr = np.ascontiguousarray(raw_stream.bid_qty, dtype=np.float64)
    raw_aq_arr = np.ascontiguousarray(raw_stream.ask_qty, dtype=np.float64)
    n_raw_q = len(raw_q_ts)
    has_gaps = bool(np.any(prepared.is_coalesced_gap))
    if has_gaps and cancel_ahead_fraction > 0.0:
        bid_factor = 1.0 - cancel_ahead_fraction * prepared.raw_bid_drop_ratio
        ask_factor = 1.0 - cancel_ahead_fraction * prepared.raw_ask_drop_ratio
        bid_zero_prefix = np.cumsum(bid_factor <= 1e-15, dtype=np.int32)
        ask_zero_prefix = np.cumsum(ask_factor <= 1e-15, dtype=np.int32)
        bid_log_prefix = np.cumsum(np.log(np.where(bid_factor > 1e-15, bid_factor, 1.0)))
        ask_log_prefix = np.cumsum(np.log(np.where(ask_factor > 1e-15, ask_factor, 1.0)))
    else:
        bid_zero_prefix = np.zeros(n_raw_q, dtype=np.int32)
        ask_zero_prefix = np.zeros(n_raw_q, dtype=np.int32)
        bid_log_prefix = np.zeros(n_raw_q, dtype=np.float64)
        ask_log_prefix = np.zeros(n_raw_q, dtype=np.float64)

    kept = prepared.kept_indices
    is_gap = prepared.is_coalesced_gap
    q_code = np.zeros(len(kept), dtype=np.int64)
    q_code[1:][is_gap[1:] & (raw_q_ts[kept[1:] - 1] == raw_q_ts[kept[1:]])] = 1
    q_code[1:][(prepared.bid[1:] != prepared.bid[:-1]) | (prepared.ask[1:] != prepared.ask[:-1])] = 2
    q_code[0] = 2

    def _kept_queue_share(
        drop_ratio: NDArray[np.float64], zero_prefix: NDArray[np.int32], log_prefix: NDArray[np.float64]
    ) -> list[float]:
        share: list[float] = (1.0 - cancel_ahead_fraction * drop_ratio[kept]).tolist()
        if cancel_ahead_fraction > 0.0:
            gaps = np.flatnonzero(is_gap)
            emptied = zero_prefix[kept[gaps]] > zero_prefix[kept[gaps - 1]]
            decay = log_prefix[kept[gaps]] - log_prefix[kept[gaps - 1]]
            for i, zero, log_share in zip(gaps.tolist(), emptied.tolist(), decay.tolist(), strict=True):
                share[i] = 0.0 if zero else math.exp(log_share)
        return share

    return _SimBuffers(
        prepared=prepared,
        cancel_ahead_fraction=cancel_ahead_fraction,
        raw_q_ts=raw_q_ts,
        raw_bq_arr=raw_bq_arr,
        raw_aq_arr=raw_aq_arr,
        bid_zero_prefix=bid_zero_prefix,
        ask_zero_prefix=ask_zero_prefix,
        bid_log_prefix=bid_log_prefix,
        ask_log_prefix=ask_log_prefix,
        q_ts_list=[*prepared.quote_ts_ms.tolist(), _END_TS],
        q_bid_list=prepared.bid.tolist(),
        q_ask_list=prepared.ask.tolist(),
        q_bq_list=prepared.bid_qty.tolist(),
        q_aq_list=prepared.ask_qty.tolist(),
        q_is_gap_list=[*is_gap.tolist(), False],
        q_kept_list=kept.tolist(),
        q_code_list=q_code.tolist(),
        q_bid_keep_list=_kept_queue_share(prepared.raw_bid_drop_ratio, bid_zero_prefix, bid_log_prefix),
        q_ask_keep_list=_kept_queue_share(prepared.raw_ask_drop_ratio, ask_zero_prefix, ask_log_prefix),
        t_ts_list=[*raw_stream.trade_ts_ms.tolist(), _END_TS],
        t_px_list=raw_stream.trade_price.tolist(),
        t_qty_list=raw_stream.trade_qty.tolist(),
        t_sell_list=raw_stream.trade_is_sell.tolist(),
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
    else:
        prepared = prepare_tick_stream(stream, signals, coalesce_same_price=config.coalesce_same_price)

    buffers = _build_sim_buffers(prepared, config.cancel_ahead_fraction)
    return _simulate_with_buffers(buffers, config, signals, return_fills=return_fills, t0=t0)


def _simulate_with_buffers(
    buffers: _SimBuffers,
    config: MarketMakerConfig,
    signals: AlphaSignalStream | None = None,
    *,
    return_fills: bool = False,
    t0: float | None = None,
) -> MarketMakerResult:
    """Core FIFO passive market-making replay reusing pre-materialized tick buffers."""
    if t0 is None:
        t0 = time.perf_counter()
    validate_config(config)

    prepared = buffers.prepared
    raw_stream = prepared.raw

    if signals is not None:
        n_s = len(signals.signal_ts_ms)
        if len(signals.alpha_bps) != n_s:
            raise ValueError("signal_ts_ms and alpha_bps must have identical length")
        if signals.vol_bps is not None and len(signals.vol_bps) != n_s:
            raise ValueError("vol_bps must match signal_ts_ms length")
        if n_s > 1 and bool(np.any(signals.signal_ts_ms[1:] < signals.signal_ts_ms[:-1])):
            raise ValueError("signal_ts_ms must be non-decreasing")

    cancel_frac = config.cancel_ahead_fraction
    if abs(cancel_frac - buffers.cancel_ahead_fraction) > 1e-12:
        buffers = _build_sim_buffers(prepared, cancel_frac)

    # Memoryviews return plain Python numbers, much faster than NumPy scalar access.
    raw_q_ts = buffers.raw_q_ts.data
    raw_bq = buffers.raw_bq_arr.data
    raw_aq = buffers.raw_aq_arr.data
    bid_zero = buffers.bid_zero_prefix.data
    ask_zero = buffers.ask_zero_prefix.data
    bid_log = buffers.bid_log_prefix.data
    ask_log = buffers.ask_log_prefix.data

    q_ts_list = buffers.q_ts_list
    q_bid_list = buffers.q_bid_list
    q_ask_list = buffers.q_ask_list
    q_bq_list = buffers.q_bq_list
    q_aq_list = buffers.q_aq_list
    q_is_gap_list = buffers.q_is_gap_list
    q_kept_list = buffers.q_kept_list
    q_code_list = buffers.q_code_list
    q_bid_keep_list = buffers.q_bid_keep_list
    q_ask_keep_list = buffers.q_ask_keep_list
    n_q = len(q_kept_list)

    t_ts_list = buffers.t_ts_list
    t_px_list = buffers.t_px_list
    t_qty_list = buffers.t_qty_list
    t_sell_list = buffers.t_sell_list

    if signals is not None and len(signals.signal_ts_ms) > 0:
        s_ts_list: list[int] = [*signals.signal_ts_ms.tolist(), _END_TS]
        s_alpha_list: list[float] = signals.alpha_bps.tolist()
        s_vol_list: list[float] | None = signals.vol_bps.tolist() if signals.vol_bps is not None else None
    else:
        s_ts_list = [_END_TS]
        s_alpha_list = []
        s_vol_list = None

    # Hoist all config parameters to local variables for hot-loop speed.
    if config.strategy == "naive_mm":
        strategy_code = 0
    elif config.strategy == "inventory_mm":
        strategy_code = 1
    elif config.strategy == "alpha_skew_mm":
        strategy_code = 2
    else:
        strategy_code = 3
    quote_notional = config.quote_notional
    max_inv_notional = config.max_inventory_notional
    tick_size = config.tick_size
    # Snapped prices are ticks / tick_inv, not ticks * tick_size: 290001 / 10.0 is the 29000.1 of the
    # archive, while 290001 * 0.1 is one float above it and turns a trade at our bid into a trade-through.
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
    q_preserve_frac = config.queue_preserve_fraction
    hyst_override_bps = config.hysteresis_override_bps
    passive_offset_px = config.passive_offset_ticks * tick_size
    vol_spread_mult = config.vol_spread_mult
    min_spread_bps = config.min_spread_bps
    chase_hyst_px = 2.0 * tick_size + half_tick

    inf_ts = _END_TS

    # Market state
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
    bid_init_queue = 0.0
    bid_hyst_held = False
    bid_last_lqty = -1.0
    bid_last_raw_idx = 0
    bid_decision_ts = -inf_ts
    bid_had_fill = False
    bid_cxl_flight = False
    bid_pend_new = False
    bid_pend_price = 0.0
    bid_pend_qty = 0.0
    bid_pend_dec_ts = -inf_ts
    bid_pend_cxl_ts = inf_ts
    bid_last_ref_ts = -inf_ts
    bid_timer_ts = inf_ts  # cancel arrival if one is in flight, else order arrival if pending, else refresh wakeup
    bid_trd_vol = 0.0

    # Ask quote state
    ask_active = False
    ask_price = 0.0
    ask_rem_qty = 0.0
    ask_queue = 0.0
    ask_init_queue = 0.0
    ask_hyst_held = False
    ask_last_lqty = -1.0
    ask_last_raw_idx = 0
    ask_decision_ts = -inf_ts
    ask_had_fill = False
    ask_cxl_flight = False
    ask_pend_new = False
    ask_pend_price = 0.0
    ask_pend_qty = 0.0
    ask_pend_dec_ts = -inf_ts
    ask_pend_cxl_ts = inf_ts
    ask_last_ref_ts = -inf_ts
    ask_timer_ts = inf_ts  # cancel arrival if one is in flight, else order arrival if pending, else refresh wakeup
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
    hysteresis_holds = 0

    abs_inv_now = 0.0  # abs(inv_qty * cur_mid), kept current on every fill and price change
    peak_abs_inv_notional = 0.0
    abs_inv_time_integral = 0.0
    first_ts = q_ts_list[0]
    prev_ts = first_ts

    # Equity extremes since the last fill (maker fees are constant in between) and bucket PnL tracking
    seg_fees = 0.0
    seg_turnover = 0.0
    seg_high = init_cap
    seg_low = init_cap
    seg_drawdown = 0.0
    seg_rows: list[tuple[float, float, float, float, float]] = []
    cur_day_id = first_ts // 86_400_000
    day_start_equity = init_cap
    day_start_fees = 0.0
    day_start_turnover = 0.0
    daily_pnl_by_id: dict[int, float] = {}
    daily_fees_by_id: dict[int, tuple[float, float]] = {}
    next_hour_ts = (first_ts // 3_600_000 + 1) * 3_600_000
    hour_start_equity = init_cap
    hour_start_fees = 0.0
    hour_start_turnover = 0.0
    hourly_pnl: list[float] = []
    hourly_fees: list[tuple[float, float]] = []

    # Compact per-fill parallel lists for vectorized markout computation
    f_ts: list[int] = []
    f_side: list[int] = []
    f_price: list[float] = []
    f_qty: list[float] = []
    f_mid: list[float] = []
    f_cxl_flag: list[bool] = []

    # Signals and trades up to the first quote only set the starting forecast, as there is no market to quote yet.
    iq = 0
    it = bisect_right(t_ts_list, first_ts)
    isig = bisect_right(s_ts_list, first_ts)
    events_processed = it + isig
    if isig > 0:
        cur_alpha = s_alpha_list[isig - 1]
        if s_vol_list is not None:
            cur_vol = s_vol_list[isig - 1]

    next_q_ts = first_ts
    next_t_ts = t_ts_list[it]
    next_s_ts = s_ts_list[isig]
    restored_raw_idx = -1  # dropped quote put back into the stream because an order is waiting to fill on it

    # Signals reach the quotes through the alpha skew, or through volatility when a risk weight uses it.
    uses_signals = strategy_code >= 2 or (strategy_code == 1 and inv_gamma > 0.0) or vol_spread_mult > 0.0
    settled = False  # the last decision left nothing to redo until its inputs change or a timer is due
    while True:
        # Check explicit internal exchange/refresh timers so latency & refresh physics
        # execute at exact timestamps even inside coalesced same-price quote gaps.
        next_timer_ts = bid_timer_ts if bid_timer_ts < ask_timer_ts else ask_timer_ts

        # Fast lane. Until a timer, signal, price change, fill or new hour, the last decision still holds and events
        # only move the two queues, so replay them here without the full step below.
        stop_ts = next_timer_ts if next_timer_ts < next_s_ts else next_s_ts
        if next_hour_ts < stop_ts:
            stop_ts = next_hour_ts
        market_ts = next_t_ts if next_t_ts < next_q_ts else next_q_ts
        if market_ts < stop_ts and settled and restored_raw_idx < 0 and (
            # A zero-latency order cannot fill in its own millisecond, and may be crossed by then.
            order_lat > 0
            or (
                market_ts > prev_ts
                and not (bid_active and cur_ask <= bid_price + 1e-12)
                and not (ask_active and cur_bid >= ask_price - 1e-12)
            )
        ):
            first_iq = iq
            first_it = it
            mid_gap_iq = iq if cur_raw_idx != q_kept_list[iq - 1] else -1
            max_quote_code = 1 if (bid_active or bid_pend_new) and (ask_active or ask_pend_new) else 0
            bid_at_touch = bid_active and abs(cur_bid - bid_price) <= half_tick
            ask_at_touch = ask_active and abs(cur_ask - ask_price) <= half_tick
            # Trades beyond these prices cannot reach our orders.
            bid_reach = bid_price + 0.75 * tick_size if bid_active else 0.0
            ask_reach = ask_price - 0.75 * tick_size if ask_active else math.inf
            while True:
                if next_t_ts <= next_q_ts:
                    ev_ts = next_t_ts
                    if ev_ts >= stop_ts:
                        break
                    t_px = t_px_list[it]
                    if t_px <= bid_reach:
                        if t_px < bid_price - 1e-12 or t_px >= ask_reach:
                            break
                        if t_sell_list[it]:
                            t_qty = t_qty_list[it]
                            if t_qty > bid_queue or abs(t_px - bid_price) > half_tick:
                                break
                            bid_queue -= t_qty
                            bid_trd_vol += t_qty
                    elif t_px >= ask_reach:
                        if t_px > ask_price + 1e-12:
                            break
                        if not t_sell_list[it]:
                            t_qty = t_qty_list[it]
                            if t_qty > ask_queue or abs(t_px - ask_price) > half_tick:
                                break
                            ask_queue -= t_qty
                            ask_trd_vol += t_qty
                    it += 1
                    next_t_ts = t_ts_list[it]
                else:
                    ev_ts = next_q_ts
                    if ev_ts >= stop_ts or q_code_list[iq] > max_quote_code:
                        break
                    if bid_at_touch:
                        if iq == mid_gap_iq:
                            if cancel_frac > 0.0:
                                if bid_zero[q_kept_list[iq]] > bid_zero[bid_last_raw_idx]:
                                    bid_queue = 0.0
                                else:
                                    bid_queue *= math.exp(bid_log[q_kept_list[iq]] - bid_log[bid_last_raw_idx])
                        elif bid_trd_vol > 0.0 and not q_is_gap_list[iq]:
                            prev_lqty = q_bq_list[iq - 1]
                            non_trd_drop = (prev_lqty - q_bq_list[iq]) - bid_trd_vol
                            if non_trd_drop > 0.0 and prev_lqty > 1e-12:
                                dr = non_trd_drop / prev_lqty
                                bid_queue *= 1.0 - cancel_frac * (dr if dr < 1.0 else 1.0)
                        else:
                            bid_queue *= q_bid_keep_list[iq]
                    if ask_at_touch:
                        if iq == mid_gap_iq:
                            if cancel_frac > 0.0:
                                if ask_zero[q_kept_list[iq]] > ask_zero[ask_last_raw_idx]:
                                    ask_queue = 0.0
                                else:
                                    ask_queue *= math.exp(ask_log[q_kept_list[iq]] - ask_log[ask_last_raw_idx])
                        elif ask_trd_vol > 0.0 and not q_is_gap_list[iq]:
                            prev_lqty = q_aq_list[iq - 1]
                            non_trd_drop = (prev_lqty - q_aq_list[iq]) - ask_trd_vol
                            if non_trd_drop > 0.0 and prev_lqty > 1e-12:
                                dr = non_trd_drop / prev_lqty
                                ask_queue *= 1.0 - cancel_frac * (dr if dr < 1.0 else 1.0)
                        else:
                            ask_queue *= q_ask_keep_list[iq]
                    bid_trd_vol = 0.0
                    ask_trd_vol = 0.0
                    iq += 1
                    next_q_ts = q_ts_list[iq]
                if ev_ts > prev_ts:
                    abs_inv_time_integral += abs_inv_now * (ev_ts - prev_ts)
                    prev_ts = ev_ts
            events_processed += (iq - first_iq) + (it - first_it)
            if iq > first_iq:
                cur_raw_idx = q_kept_list[iq - 1]
                cur_bq = q_bq_list[iq - 1]
                cur_aq = q_aq_list[iq - 1]
                if bid_at_touch:
                    bid_last_lqty = cur_bq
                    bid_last_raw_idx = cur_raw_idx
                if ask_at_touch:
                    ask_last_lqty = cur_aq
                    ask_last_raw_idx = cur_raw_idx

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

        if ext_ts == inf_ts:
            break

        if next_timer_ts < ext_ts:
            ev_kind = 3
            ev_ts = next_timer_ts
        else:
            ev_kind = ext_kind
            ev_ts = ext_ts

        events_processed += 1

        if ev_ts > prev_ts:
            abs_inv_time_integral += abs_inv_now * (ev_ts - prev_ts)
            prev_ts = ev_ts

            # An hour without events still gets its own zero bucket, as it would in uncoalesced replay.
            while ev_ts >= next_hour_ts:
                eq_now = init_cap + cash_delta + inv_qty * cur_mid
                day_id = next_hour_ts // 86_400_000
                if day_id != cur_day_id:
                    daily_pnl_by_id[cur_day_id] = daily_pnl_by_id.get(cur_day_id, 0.0) + (eq_now - day_start_equity)
                    daily_fees_by_id[cur_day_id] = (total_fees - day_start_fees, turnover - day_start_turnover)
                    day_start_equity = eq_now
                    day_start_fees = total_fees
                    day_start_turnover = turnover
                    cur_day_id = day_id
                hourly_pnl.append(eq_now - hour_start_equity)
                hourly_fees.append((total_fees - hour_start_fees, turnover - hour_start_turnover))
                hour_start_equity = eq_now
                hour_start_fees = total_fees
                hour_start_turnover = turnover
                next_hour_ts += 3_600_000

        # If waking on an internal timer or unbracketed signal inside a coalesced
        # same-price quote gap, advance raw book depth and exact multiplicative
        # cancel decay to match uncoalesced quote ordering.
        timer_post_raw_idx = -1
        if (ev_kind == 3 or ev_kind == 0) and q_is_gap_list[iq]:
            lo = cur_raw_idx
            hi = q_kept_list[iq]
            if hi > lo + 1:
                if ev_kind == 0:
                    # Causal tie-break: Signal (0) precedes Trade (1) and Quote (2) at
                    # identical timestamps, so advance strictly through quotes < ev_ts.
                    target_raw_idx = bisect_left(raw_q_ts, ev_ts, lo, hi) - 1
                else:
                    r_right = bisect_right(raw_q_ts, ev_ts, lo, hi) - 1
                    if r_right >= lo and raw_q_ts[r_right] == ev_ts:
                        # One or more dropped raw quotes share exact timestamp ev_ts:
                        # activate against the first quote at ev_ts (r_left), then
                        # apply any remaining same-timestamp quote updates through r_right.
                        r_left = bisect_left(raw_q_ts, ev_ts, lo, r_right)
                        target_raw_idx = r_left
                        if r_right > r_left:
                            timer_post_raw_idx = r_right
                    else:
                        target_raw_idx = r_right
                if target_raw_idx > cur_raw_idx:
                    cur_bq = raw_bq[target_raw_idx]
                    cur_aq = raw_aq[target_raw_idx]
                    cur_raw_idx = target_raw_idx
                    if bid_active and target_raw_idx > bid_last_raw_idx and abs(cur_bid - bid_price) <= half_tick:
                        if cancel_frac > 0.0:
                            if bid_zero[target_raw_idx] > bid_zero[bid_last_raw_idx]:
                                bid_queue = 0.0
                            else:
                                bid_queue *= math.exp(
                                    bid_log[target_raw_idx] - bid_log[bid_last_raw_idx]
                                )
                        bid_last_raw_idx = target_raw_idx
                        bid_last_lqty = cur_bq
                    if ask_active and target_raw_idx > ask_last_raw_idx and abs(cur_ask - ask_price) <= half_tick:
                        if cancel_frac > 0.0:
                            if ask_zero[target_raw_idx] > ask_zero[ask_last_raw_idx]:
                                ask_queue = 0.0
                            else:
                                ask_queue *= math.exp(
                                    ask_log[target_raw_idx] - ask_log[ask_last_raw_idx]
                                )
                        ask_last_raw_idx = target_raw_idx
                        ask_last_lqty = cur_aq

        # --- Step 1: Process due exchange-side cancels & new-order activations ---
        # An order arriving with a quote update waits until after it, so the update that makes the order cross
        # rejects the order instead of filling it.
        bid_due = ev_ts >= bid_timer_ts
        ask_due = ev_ts >= ask_timer_ts
        bid_arrives = bid_due and bid_pend_new
        ask_arrives = ask_due and ask_pend_new
        if bid_due and bid_cxl_flight:
            bid_active = False
            bid_cxl_flight = False
            bid_timer_ts = inf_ts
            bid_hyst_held = False
        if ask_due and ask_cxl_flight:
            ask_active = False
            ask_cxl_flight = False
            ask_timer_ts = inf_ts
            ask_hyst_held = False

        # When an order's activation timestamp equals a quote update's timestamp,
        # defer post-only check until after the quote update so it cannot fill
        # on the very quote that makes it cross.
        if bid_arrives and ev_kind != 2:
            bid_pend_new = False
            bid_timer_ts = bid_pend_cxl_ts
            if bid_pend_cxl_ts <= ev_ts:
                bid_pend_cxl_ts = bid_timer_ts = inf_ts
            elif bid_pend_price >= cur_ask - 1e-12:
                post_only_rejections += 1
                bid_pend_cxl_ts = bid_timer_ts = inf_ts
            else:
                bid_active = True
                bid_price = bid_pend_price
                bid_rem_qty = bid_pend_qty
                bid_decision_ts = bid_pend_dec_ts
                bid_had_fill = False
                bid_hyst_held = False
                bid_cxl_flight = bid_pend_cxl_ts < inf_ts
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
                bid_init_queue = bid_queue

        if ask_arrives and ev_kind != 2:
            ask_pend_new = False
            ask_timer_ts = ask_pend_cxl_ts
            if ask_pend_cxl_ts <= ev_ts:
                ask_pend_cxl_ts = ask_timer_ts = inf_ts
            elif ask_pend_price <= cur_bid + 1e-12:
                post_only_rejections += 1
                ask_pend_cxl_ts = ask_timer_ts = inf_ts
            else:
                ask_active = True
                ask_price = ask_pend_price
                ask_rem_qty = ask_pend_qty
                ask_decision_ts = ask_pend_dec_ts
                ask_had_fill = False
                ask_hyst_held = False
                ask_cxl_flight = ask_pend_cxl_ts < inf_ts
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
                ask_init_queue = ask_queue

        # --- Step 2: Process event by kind ---
        inputs_changed = False
        if ev_kind == 0:
            cur_alpha = s_alpha_list[isig]
            if s_vol_list is not None:
                cur_vol = s_vol_list[isig]
            isig += 1
            next_s_ts = s_ts_list[isig]
            inputs_changed = uses_signals
        elif ev_kind == 1:
            t_px = t_px_list[it]
            t_qty = t_qty_list[it]
            t_sell = t_sell_list[it]
            it += 1
            next_t_ts = t_ts_list[it]

            if t_qty > 0.0:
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
                            bid_timer_ts = inf_ts
                            bid_hyst_held = False
                        abs_inv_now = abs(inv_qty * cur_mid)
                        if abs_inv_now > peak_abs_inv_notional:
                            peak_abs_inv_notional = abs_inv_now
                        eq_now = init_cap + cash_delta + inv_qty * cur_mid
                        seg_rows.append((seg_fees, seg_turnover, seg_high, seg_low, seg_drawdown))
                        seg_fees = total_fees
                        seg_turnover = turnover
                        seg_high = seg_low = eq_now
                        seg_drawdown = 0.0
                        inputs_changed = True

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
                            ask_timer_ts = inf_ts
                            ask_hyst_held = False
                        abs_inv_now = abs(inv_qty * cur_mid)
                        if abs_inv_now > peak_abs_inv_notional:
                            peak_abs_inv_notional = abs_inv_now
                        eq_now = init_cap + cash_delta + inv_qty * cur_mid
                        seg_rows.append((seg_fees, seg_turnover, seg_high, seg_low, seg_drawdown))
                        seg_fees = total_fees
                        seg_turnover = turnover
                        seg_high = seg_low = eq_now
                        seg_drawdown = 0.0
                        inputs_changed = True
        elif ev_kind == 2:
            if restored_raw_idx >= 0:
                new_bid = cur_bid
                new_ask = cur_ask
                new_bq: float = raw_bq[restored_raw_idx]
                new_aq: float = raw_aq[restored_raw_idx]
                is_gap = True
                raw_idx = restored_raw_idx
                restored_raw_idx = -1
                timer_post_raw_idx = bisect_right(raw_q_ts, ev_ts, raw_idx, q_kept_list[iq]) - 1
            else:
                new_bid = q_bid_list[iq]
                new_ask = q_ask_list[iq]
                new_bq = q_bq_list[iq]
                new_aq = q_aq_list[iq]
                is_gap = q_is_gap_list[iq]
                raw_idx = q_kept_list[iq]
                iq += 1
            next_q_ts = q_ts_list[iq]

            # Several unchanged-price quotes can share this millisecond at the end of a coalesced gap. An
            # order activating or decided now must see the first of them, as in uncoalesced replay. The rest
            # apply through timer_post_raw_idx once the decision is made.
            if (
                is_gap
                and raw_idx > cur_raw_idx + 1
                and raw_q_ts[raw_idx - 1] == ev_ts
                and (
                    bid_due
                    or ask_due
                    or (not bid_active and not bid_pend_new)
                    or (not ask_active and not ask_pend_new)
                )
            ):
                first_raw_idx = bisect_left(raw_q_ts, ev_ts, cur_raw_idx + 1, raw_idx + 1)
                if first_raw_idx < raw_idx:
                    timer_post_raw_idx = raw_idx
                    raw_idx = first_raw_idx
                    new_bq = raw_bq[first_raw_idx]
                    new_aq = raw_aq[first_raw_idx]

            price_changed = new_bid != cur_bid or new_ask != cur_ask
            cur_bid = new_bid
            cur_ask = new_ask
            cur_bq = new_bq
            cur_aq = new_aq
            cur_mid = 0.5 * (new_bid + new_ask)
            cur_raw_idx = raw_idx
            inputs_changed = price_changed

            if inv_qty != 0.0 and price_changed:
                abs_inv_now = abs(inv_qty * cur_mid)
                if abs_inv_now > peak_abs_inv_notional:
                    peak_abs_inv_notional = abs_inv_now
                eq_now = init_cap + cash_delta + inv_qty * cur_mid
                if eq_now > seg_high:
                    seg_high = eq_now
                else:
                    if seg_high - eq_now > seg_drawdown:
                        seg_drawdown = seg_high - eq_now
                    if eq_now < seg_low:
                        seg_low = eq_now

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
                    inputs_changed = True
                    bid_active = False
                    bid_cxl_flight = False
                    bid_timer_ts = inf_ts
                    bid_hyst_held = False
                    abs_inv_now = abs(inv_qty * cur_mid)
                    if abs_inv_now > peak_abs_inv_notional:
                        peak_abs_inv_notional = abs_inv_now
                    eq_now = init_cap + cash_delta + inv_qty * cur_mid
                    seg_rows.append((seg_fees, seg_turnover, seg_high, seg_low, seg_drawdown))
                    seg_fees = total_fees
                    seg_turnover = turnover
                    seg_high = seg_low = eq_now
                    seg_drawdown = 0.0
                elif raw_idx > bid_last_raw_idx:
                    if cur_bid < bid_price - half_tick:
                        bid_queue = 0.0
                        bid_last_lqty = 0.0
                        bid_last_raw_idx = raw_idx
                    elif abs(cur_bid - bid_price) <= half_tick:
                        if is_gap:
                            if cancel_frac > 0.0:
                                if bid_zero[raw_idx] > bid_zero[bid_last_raw_idx]:
                                    bid_queue = 0.0
                                else:
                                    bid_queue *= math.exp(
                                        bid_log[raw_idx] - bid_log[bid_last_raw_idx]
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
                    inputs_changed = True
                    ask_active = False
                    ask_cxl_flight = False
                    ask_timer_ts = inf_ts
                    ask_hyst_held = False
                    abs_inv_now = abs(inv_qty * cur_mid)
                    if abs_inv_now > peak_abs_inv_notional:
                        peak_abs_inv_notional = abs_inv_now
                    eq_now = init_cap + cash_delta + inv_qty * cur_mid
                    seg_rows.append((seg_fees, seg_turnover, seg_high, seg_low, seg_drawdown))
                    seg_fees = total_fees
                    seg_turnover = turnover
                    seg_high = seg_low = eq_now
                    seg_drawdown = 0.0
                elif raw_idx > ask_last_raw_idx:
                    if cur_ask > ask_price + half_tick:
                        ask_queue = 0.0
                        ask_last_lqty = 0.0
                        ask_last_raw_idx = raw_idx
                    elif abs(cur_ask - ask_price) <= half_tick:
                        if is_gap:
                            if cancel_frac > 0.0:
                                if ask_zero[raw_idx] > ask_zero[ask_last_raw_idx]:
                                    ask_queue = 0.0
                                else:
                                    ask_queue *= math.exp(
                                        ask_log[raw_idx] - ask_log[ask_last_raw_idx]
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
            if bid_arrives:
                bid_pend_new = False
                bid_timer_ts = bid_pend_cxl_ts
                if bid_pend_cxl_ts <= ev_ts:
                    bid_pend_cxl_ts = bid_timer_ts = inf_ts
                elif bid_pend_price >= cur_ask - 1e-12:
                    post_only_rejections += 1
                    bid_pend_cxl_ts = bid_timer_ts = inf_ts
                else:
                    bid_active = True
                    bid_price = bid_pend_price
                    bid_rem_qty = bid_pend_qty
                    bid_decision_ts = bid_pend_dec_ts
                    bid_had_fill = False
                    bid_hyst_held = False
                    bid_cxl_flight = bid_pend_cxl_ts < inf_ts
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
                    bid_init_queue = bid_queue

            if ask_arrives:
                ask_pend_new = False
                ask_timer_ts = ask_pend_cxl_ts
                if ask_pend_cxl_ts <= ev_ts:
                    ask_pend_cxl_ts = ask_timer_ts = inf_ts
                elif ask_pend_price <= cur_bid + 1e-12:
                    post_only_rejections += 1
                    ask_pend_cxl_ts = ask_timer_ts = inf_ts
                else:
                    ask_active = True
                    ask_price = ask_pend_price
                    ask_rem_qty = ask_pend_qty
                    ask_decision_ts = ask_pend_dec_ts
                    ask_had_fill = False
                    ask_hyst_held = False
                    ask_cxl_flight = ask_pend_cxl_ts < inf_ts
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
                    ask_init_queue = ask_queue

        # --- Step 3: Strategy Quoting & Adverse-Selection Cancel/Replace Decision ---
        # A decision depends only on price, inventory and signals, so repeating it with the same inputs changes nothing.
        # Without new inputs, only the side whose timer is due needs one.
        if inputs_changed or (not settled and (bid_due or ask_due or ev_kind != 1)):
            bid_due = ask_due = settled = True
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

            # Dynamic Avellaneda-Stoikov volatility-scaled half-spread buffer.
            eff_half_spread_bps = base_half_spread_bps
            if vol_spread_mult > 0.0:
                vol_buf = vol_spread_mult * cur_vol
                if vol_buf > eff_half_spread_bps:
                    eff_half_spread_bps = vol_buf

            # Optional regime spread gate: quote when market spread or favorable side edge clears threshold
            # (always permitting inventory-reducing quotes so positions never get trapped).
            bid_spread_ok = True
            ask_spread_ok = True
            if min_spread_bps > 0.0:
                mkt_spread_bps = 10_000.0 * (cur_ask - cur_bid) / cur_mid if cur_mid > 0.0 else 0.0
                if mkt_spread_bps < min_spread_bps:
                    side_alpha = cur_alpha if strategy_code >= 2 else 0.0
                    bid_spread_ok = (0.5 * mkt_spread_bps + side_alpha >= min_spread_bps) or (inv_notional < -1e-9)
                    ask_spread_ok = (0.5 * mkt_spread_bps - side_alpha >= min_spread_bps) or (inv_notional > 1e-9)
        elif not (bid_due or ask_due) and (
            ev_kind != 2 or ((bid_active or bid_pend_new) and (ask_active or ask_pend_new))
        ):
            continue

        # A side whose cancel is on its way has nothing to decide until it arrives.
        if bid_due and not bid_cxl_flight and bid_pend_cxl_ts == inf_ts:
            # Desired passive bid price (None = pull/suppress bid)
            desired_bid: float | None
            if inv_notional >= max_inv_notional or (adverse_bid and pull_adverse) or not bid_spread_ok:
                desired_bid = None
            else:
                bid_backoff_bps = eff_half_spread_bps + (-shift_bps if shift_bps < 0.0 else 0.0)
                raw_bid = cur_bid * (1.0 - bid_backoff_bps * 1e-4) - passive_offset_px
                if adverse_bid and not pull_adverse and raw_bid > cur_bid - alpha_backoff_px:
                    raw_bid = cur_bid - alpha_backoff_px
                if (
                    improve_touch
                    and strategy_code >= 2
                    and passive_offset_px == 0.0
                    and adverse_ask
                    and (cur_ask - cur_bid) >= 2.0 * tick_size - 1e-9
                ):
                    raw_bid = cur_bid + tick_size
                snapped_bid = math.floor(raw_bid * tick_inv + 1e-9) / tick_inv
                if snapped_bid >= cur_ask - 1e-12:
                    snapped_bid = math.floor((cur_ask - tick_size) * tick_inv + 1e-9) / tick_inv
                desired_bid = snapped_bid if snapped_bid > 0.0 else None

            # Reconcile BID side (preserve queue priority if price unchanged or front-of-queue hysteresis active)
            if not bid_pend_new:
                bid_timer_ts = inf_ts
            if bid_active and not bid_cxl_flight:
                bid_front_protected = (
                    strategy_code == 3
                    and q_preserve_frac > 0.0
                    and (bid_queue <= q_preserve_frac * bid_init_queue + 1e-12)
                )
                if desired_bid is None or bid_price > desired_bid + half_tick:
                    bid_severe_adverse = (-cur_alpha) >= hyst_override_bps
                    bid_must_cancel = (
                        (not bid_front_protected)
                        or (inv_notional >= max_inv_notional)
                        or bid_severe_adverse
                        or (bid_price > cur_bid + half_tick)
                    )
                    if bid_must_cancel:
                        cancels_sent += 1
                        bid_hyst_held = False
                        if adverse_bid or (strategy_code == 3 and bid_severe_adverse):
                            adverse_cancels_sent += 1
                        if cancel_lat == 0:
                            bid_active = False
                        else:
                            bid_cxl_flight = True
                            bid_timer_ts = ev_ts + cancel_lat
                    elif not bid_hyst_held:
                        hysteresis_holds += 1
                        bid_hyst_held = True
                elif bid_price < desired_bid - half_tick:
                    if ev_ts - bid_last_ref_ts >= quote_refresh_ms:
                        if bid_front_protected and (desired_bid - bid_price) <= chase_hyst_px:
                            if not bid_hyst_held:
                                hysteresis_holds += 1
                                bid_hyst_held = True
                        else:
                            cancels_sent += 1
                            bid_hyst_held = False
                            if cancel_lat == 0:
                                bid_active = False
                            else:
                                bid_cxl_flight = True
                                bid_timer_ts = ev_ts + cancel_lat
                    else:
                        bid_timer_ts = bid_last_ref_ts + quote_refresh_ms
                else:
                    bid_hyst_held = False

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
                                settled = False
                            else:
                                bid_active = True
                                bid_price = desired_bid
                                bid_rem_qty = qty
                                bid_decision_ts = ev_ts
                                bid_had_fill = False
                                bid_hyst_held = False
                                bid_cxl_flight = False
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
                                bid_init_queue = bid_queue
                        else:
                            bid_pend_new = True
                            bid_pend_price = desired_bid
                            bid_pend_qty = qty
                            bid_pend_dec_ts = ev_ts
                            bid_timer_ts = ev_ts + order_lat
                            bid_pend_cxl_ts = inf_ts
                else:
                    bid_timer_ts = bid_last_ref_ts + quote_refresh_ms

        if ask_due and not ask_cxl_flight and ask_pend_cxl_ts == inf_ts:
            # Desired passive ask price (None = pull/suppress ask)
            desired_ask: float | None
            if inv_notional <= -max_inv_notional or (adverse_ask and pull_adverse) or not ask_spread_ok:
                desired_ask = None
            else:
                ask_backoff_bps = eff_half_spread_bps + (shift_bps if shift_bps > 0.0 else 0.0)
                raw_ask = cur_ask * (1.0 + ask_backoff_bps * 1e-4) + passive_offset_px
                if adverse_ask and not pull_adverse and raw_ask < cur_ask + alpha_backoff_px:
                    raw_ask = cur_ask + alpha_backoff_px
                if (
                    improve_touch
                    and strategy_code >= 2
                    and passive_offset_px == 0.0
                    and adverse_bid
                    and (cur_ask - cur_bid) >= 2.0 * tick_size - 1e-9
                ):
                    raw_ask = cur_ask - tick_size
                snapped_ask = math.ceil(raw_ask * tick_inv - 1e-9) / tick_inv
                if snapped_ask <= cur_bid + 1e-12:
                    snapped_ask = math.ceil((cur_bid + tick_size) * tick_inv - 1e-9) / tick_inv
                desired_ask = snapped_ask

            # Reconcile ASK side (preserve queue priority if price unchanged or front-of-queue hysteresis active)
            if not ask_pend_new:
                ask_timer_ts = inf_ts
            if ask_active and not ask_cxl_flight:
                ask_front_protected = (
                    strategy_code == 3
                    and q_preserve_frac > 0.0
                    and (ask_queue <= q_preserve_frac * ask_init_queue + 1e-12)
                )
                if desired_ask is None or ask_price < desired_ask - half_tick:
                    ask_severe_adverse = cur_alpha >= hyst_override_bps
                    ask_must_cancel = (
                        (not ask_front_protected)
                        or (inv_notional <= -max_inv_notional)
                        or ask_severe_adverse
                        or (ask_price < cur_ask - half_tick)
                    )
                    if ask_must_cancel:
                        cancels_sent += 1
                        ask_hyst_held = False
                        if adverse_ask or (strategy_code == 3 and ask_severe_adverse):
                            adverse_cancels_sent += 1
                        if cancel_lat == 0:
                            ask_active = False
                        else:
                            ask_cxl_flight = True
                            ask_timer_ts = ev_ts + cancel_lat
                    elif not ask_hyst_held:
                        hysteresis_holds += 1
                        ask_hyst_held = True
                elif ask_price > desired_ask + half_tick:
                    if ev_ts - ask_last_ref_ts >= quote_refresh_ms:
                        if ask_front_protected and (ask_price - desired_ask) <= chase_hyst_px:
                            if not ask_hyst_held:
                                hysteresis_holds += 1
                                ask_hyst_held = True
                        else:
                            cancels_sent += 1
                            ask_hyst_held = False
                            if cancel_lat == 0:
                                ask_active = False
                            else:
                                ask_cxl_flight = True
                                ask_timer_ts = ev_ts + cancel_lat
                    else:
                        ask_timer_ts = ask_last_ref_ts + quote_refresh_ms
                else:
                    ask_hyst_held = False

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
                                settled = False
                            else:
                                ask_active = True
                                ask_price = desired_ask
                                ask_rem_qty = qty
                                ask_decision_ts = ev_ts
                                ask_had_fill = False
                                ask_hyst_held = False
                                ask_cxl_flight = False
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
                                ask_init_queue = ask_queue
                        else:
                            ask_pend_new = True
                            ask_pend_price = desired_ask
                            ask_pend_qty = qty
                            ask_pend_dec_ts = ev_ts
                            ask_timer_ts = ev_ts + order_lat
                            ask_pend_cxl_ts = inf_ts
                else:
                    ask_timer_ts = ask_last_ref_ts + quote_refresh_ms

        # Apply any remaining dropped raw quotes sharing the exact same timestamp ev_ts.
        if timer_post_raw_idx > cur_raw_idx:
            cur_bq = raw_bq[timer_post_raw_idx]
            cur_aq = raw_aq[timer_post_raw_idx]
            cur_raw_idx = timer_post_raw_idx
            if bid_active and timer_post_raw_idx > bid_last_raw_idx and abs(cur_bid - bid_price) <= half_tick:
                if cancel_frac > 0.0:
                    if bid_zero[timer_post_raw_idx] > bid_zero[bid_last_raw_idx]:
                        bid_queue = 0.0
                    else:
                        bid_queue *= math.exp(
                            bid_log[timer_post_raw_idx] - bid_log[bid_last_raw_idx]
                        )
                bid_last_raw_idx = timer_post_raw_idx
                bid_last_lqty = cur_bq
            if ask_active and timer_post_raw_idx > ask_last_raw_idx and abs(cur_ask - ask_price) <= half_tick:
                if cancel_frac > 0.0:
                    if ask_zero[timer_post_raw_idx] > ask_zero[ask_last_raw_idx]:
                        ask_queue = 0.0
                    else:
                        ask_queue *= math.exp(
                            ask_log[timer_post_raw_idx] - ask_log[ask_last_raw_idx]
                        )
                ask_last_raw_idx = timer_post_raw_idx
                ask_last_lqty = cur_aq

        # A zero-latency order can be crossed by a later quote in its own millisecond. It fills on the next quote
        # after that millisecond, even one that repeats the price, so put that quote back if it was dropped.
        if (
            order_lat == 0
            and ev_kind == 2
            and iq < n_q
            and q_is_gap_list[iq]
            and ((bid_active and cur_ask <= bid_price + 1e-12) or (ask_active and cur_bid >= ask_price - 1e-12))
        ):
            next_kept = q_kept_list[iq]
            first_later = bisect_right(raw_q_ts, ev_ts, cur_raw_idx + 1, next_kept)
            if first_later < next_kept:
                restored_raw_idx = first_later
                next_q_ts = raw_q_ts[first_later]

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
    seg_drawdown = max(seg_drawdown, seg_high - final_equity)
    seg_rows.append((seg_fees, seg_turnover, max(seg_high, final_equity), min(seg_low, final_equity), seg_drawdown))

    daily_pnl_by_id[cur_day_id] = daily_pnl_by_id.get(cur_day_id, 0.0) + (final_equity - day_start_equity)
    hourly_pnl.append(final_equity - hour_start_equity)
    daily_fees_by_id[cur_day_id] = (total_fees - day_start_fees, turnover - day_start_turnover)
    hourly_fees.append((total_fees - hour_start_fees, turnover - hour_start_turnover))
    fee_path = MakerFeePath(
        hourly=_fee_rows(hourly_fees),
        daily={
            datetime.fromtimestamp(day_id * 86_400, tz=timezone.utc).date().isoformat(): booked
            for day_id, booked in sorted(daily_fees_by_id.items())
        },
        sessions=(_fee_rows(seg_rows, 5),),
        sampled=_fee_rows([]),
    )
    max_drawdown = fee_path.session_drawdown()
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
        hysteresis_holds=hysteresis_holds,
        fee_path=fee_path,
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
    buffers = _build_sim_buffers(prepared, base_config.cancel_ahead_fraction)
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
            queue_preserve_fraction=base_config.queue_preserve_fraction,
            hysteresis_override_bps=base_config.hysteresis_override_bps,
            passive_offset_ticks=base_config.passive_offset_ticks,
            vol_spread_mult=base_config.vol_spread_mult,
            min_spread_bps=base_config.min_spread_bps,
        )
        results[strategy] = _simulate_with_buffers(buffers, cfg, signals=signals, return_fills=return_fills)
    return results


def reprice_with_maker_fee(
    result: MarketMakerResult,
    maker_fee_bps: float,
    *,
    periods_per_year: float = 365.0,
) -> MarketMakerResult:
    """Exact post-hoc maker fee tier repricing (quoting/fills are invariant to fee rebates).

    Every hour, day and drawdown is restated from the fees and turnover booked in it, so the result equals a full
    re-simulation at `maker_fee_bps`.
    """
    if not math.isfinite(maker_fee_bps):
        raise ValueError("maker_fee_bps must be finite")
    old_path = result.fee_path
    if old_path is None:
        raise ValueError("result has no fee_path; reprice results returned by the simulators")
    fee_path = old_path.repriced(maker_fee_bps)
    new_total_fees = result.turnover_notional * maker_fee_bps / 10_000.0

    new_net_mtm = result.gross_mtm_pnl_usd - new_total_fees
    new_net_flattened = new_net_mtm - result.flatten_cost_usd
    new_net_bps = (new_net_flattened / result.turnover_notional * 10_000.0) if result.turnover_notional > 0.0 else 0.0
    new_net_realized = {
        h: (val - maker_fee_bps if result.markout_counts.get(h, 0) > 0 else 0.0)
        for h, val in result.realized_spread_bps.items()
    }

    new_daily = {day: pnl + old_path.daily[day][0] - fee_path.daily[day][0] for day, pnl in result.daily_pnl.items()}
    new_hourly = (np.asarray(result.hourly_pnl) + old_path.hourly[:, 0] - fee_path.hourly[:, 0]).tolist()
    drawdown = fee_path.session_drawdown()
    if len(fee_path.sessions) > 1:
        drawdown = _drawdown_across_hours(drawdown, new_hourly)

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
        max_drawdown_usd=drawdown,
        max_drawdown_bps_on_capital=drawdown / init_cap * 10_000.0,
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
        hysteresis_holds=result.hysteresis_holds,
        fee_path=fee_path,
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

    dd = _drawdown_across_hours(max(s.max_drawdown_usd for s in sessions), hourly_pnl)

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
        hysteresis_holds=sum(s.hysteresis_holds for s in sessions),
        fee_path=_join_fee_paths([s.fee_path for s in sessions]),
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


# ---------------------------------------------------------------------------
# Event-Driven Sub-Second Causal Alpha Stream
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventDrivenAlphaWeights:
    """Out-of-sample fitted linear weights for strictly causal event-driven alpha."""

    feature_names: tuple[str, ...]
    feature_mean: NDArray[np.float64]
    feature_std: NDArray[np.float64]
    coef: NDArray[np.float64]
    intercept: float
    horizon_ms: int
    latency_ms: int
    ridge_alpha: float
    min_interval_ms: int
    trade_burst_notional: float
    trade_burst_count: int
    quote_burst_count: int
    heartbeat_ms: int
    depth_window_ms: int
    vol_window_ms: int
    max_quote_age_ms: int
    ofi_transform: EventOfiTransform
    n_train_samples: int
    train_r2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "feature_mean": [float(v) for v in self.feature_mean.tolist()],
            "feature_std": [float(v) for v in self.feature_std.tolist()],
            "coef": [float(v) for v in self.coef.tolist()],
            "intercept": float(self.intercept),
            "horizon_ms": self.horizon_ms,
            "latency_ms": self.latency_ms,
            "ridge_alpha": float(self.ridge_alpha),
            "min_interval_ms": self.min_interval_ms,
            "trade_burst_notional": float(self.trade_burst_notional),
            "trade_burst_count": self.trade_burst_count,
            "quote_burst_count": self.quote_burst_count,
            "heartbeat_ms": self.heartbeat_ms,
            "depth_window_ms": self.depth_window_ms,
            "vol_window_ms": self.vol_window_ms,
            "max_quote_age_ms": self.max_quote_age_ms,
            "ofi_transform": self.ofi_transform,
            "n_train_samples": self.n_train_samples,
            "train_r2": float(self.train_r2),
        }


def _unwrap_raw_stream(stream: RawTickStream | PreparedTickStream) -> RawTickStream:
    return stream.raw if isinstance(stream, PreparedTickStream) else stream


def _transform_event_flow(raw_norm: NDArray[np.float64], mode: EventOfiTransform) -> NDArray[np.float64]:
    if mode == "signed_log":
        return np.asarray(np.sign(raw_norm) * np.log1p(np.abs(raw_norm)), dtype=np.float64)
    if mode == "rolling_mean_depth":
        return np.asarray(raw_norm, dtype=np.float64)
    raise ValueError(f"Unsupported ofi_transform mode: {mode!r}")


def _select_event_trigger_timestamps(
    stream: RawTickStream,
    *,
    min_interval_ms: int,
    trade_burst_notional: float,
    trade_burst_count: int,
    quote_burst_count: int,
    heartbeat_ms: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Select strictly prefix-causal signal timestamps (`t_trigger < signal_ts_ms`).

    Every trigger generated by an event at timestamp `t_e` emits candidate timestamp
    `t_e + 1` ms so the triggering event strictly precedes `signal_ts_ms` and mutating
    any quote/trade at `t >= T` never alters any emitted timestamp `<= T`.
    Returns `(signal_ts_ms, price_change_idx)` where `price_change_idx` indexes
    transitions `k -> k + 1` with changed BBO price.
    """
    q_ts = stream.quote_ts_ms
    n_q = len(q_ts)
    if n_q == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    if n_q > 1:
        price_changed = (stream.bid[1:] != stream.bid[:-1]) | (stream.ask[1:] != stream.ask[:-1])
        chg_idx = np.flatnonzero(price_changed).astype(np.int64)
    else:
        chg_idx = np.empty(0, dtype=np.int64)

    parts: list[NDArray[np.int64]] = []
    if len(chg_idx) > 0:
        parts.append(q_ts[chg_idx + 1] + np.int64(1))

    if quote_burst_count > 0 and n_q > quote_burst_count:
        parts.append(q_ts[quote_burst_count::quote_burst_count] + np.int64(1))

    t_ts = stream.trade_ts_ms
    n_t = len(t_ts)
    if n_t > 0:
        if trade_burst_count > 0 and n_t >= trade_burst_count:
            parts.append(t_ts[trade_burst_count - 1 :: trade_burst_count] + np.int64(1))
        if trade_burst_notional > 0.0:
            cum_notional = np.cumsum(stream.trade_price * stream.trade_qty, dtype=np.float64)
            buckets = np.floor(cum_notional / trade_burst_notional).astype(np.int64)
            burst_mask = np.empty(n_t, dtype=np.bool_)
            burst_mask[0] = buckets[0] >= 1
            if n_t > 1:
                burst_mask[1:] = buckets[1:] > buckets[:-1]
            if bool(np.any(burst_mask)):
                parts.append(t_ts[burst_mask] + np.int64(1))

    first_q_ts = int(q_ts[0])
    last_q_ts = int(q_ts[-1])
    if heartbeat_ms > 0:
        hb_start = ((first_q_ts // heartbeat_ms) + 1) * heartbeat_ms
        hb_end = (last_q_ts // heartbeat_ms) * heartbeat_ms
        if hb_end >= hb_start:
            parts.append(np.arange(hb_start, hb_end + 1, heartbeat_ms, dtype=np.int64))

    if not parts:
        return np.empty(0, dtype=np.int64), chg_idx

    cand = np.unique(np.concatenate(parts)).astype(np.int64)
    # Require strictly at least one prior quote (`q_ts[0] < d`).
    cand = cand[cand > first_q_ts]
    if len(cand) == 0:
        return cand, chg_idx

    if min_interval_ms > 0 and len(cand) > 1:
        kept: list[int] = []
        last_kept = -(1 << 62)
        for ts_val in cand.tolist():
            if ts_val - last_kept >= min_interval_ms:
                kept.append(ts_val)
                last_kept = ts_val
        cand = np.asarray(kept, dtype=np.int64)

    return cand, chg_idx


def _extract_event_alpha_features(
    stream: RawTickStream,
    *,
    min_interval_ms: int,
    trade_burst_notional: float,
    trade_burst_count: int,
    quote_burst_count: int,
    heartbeat_ms: int,
    depth_window_ms: int,
    vol_window_ms: int,
    max_quote_age_ms: int,
    ofi_transform: EventOfiTransform,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute strictly causal (`t < d`) event-driven feature matrix and short-horizon vol."""
    validate_tick_stream(stream)
    if min_interval_ms < 0:
        raise ValueError("min_interval_ms must be non-negative")
    if trade_burst_notional < 0.0 or not math.isfinite(trade_burst_notional):
        raise ValueError("trade_burst_notional must be finite and non-negative")
    if trade_burst_count < 0 or quote_burst_count < 0 or heartbeat_ms < 0:
        raise ValueError("burst counts and heartbeat_ms must be non-negative")
    if depth_window_ms <= 0 or vol_window_ms <= 0 or max_quote_age_ms <= 0:
        raise ValueError("depth_window_ms, vol_window_ms, and max_quote_age_ms must be positive")

    d_ts, chg_idx = _select_event_trigger_timestamps(
        stream,
        min_interval_ms=min_interval_ms,
        trade_burst_notional=trade_burst_notional,
        trade_burst_count=trade_burst_count,
        quote_burst_count=quote_burst_count,
        heartbeat_ms=heartbeat_ms,
    )
    n_d = len(d_ts)
    n_feat = len(EVENT_ALPHA_FEATURE_NAMES)
    if n_d == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, n_feat), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    q_ts = stream.quote_ts_ms
    bid = stream.bid
    ask = stream.ask
    bid_qty = stream.bid_qty
    ask_qty = stream.ask_qty
    n_q = len(q_ts)

    # Strict causality: searchsorted(side="left") counts quotes strictly satisfying q_ts < d.
    q_end = np.searchsorted(q_ts, d_ts, side="left")
    has_q = q_end > 0
    last_q = np.maximum(q_end - 1, 0)

    cur_bid = bid[last_q]
    cur_ask = ask[last_q]
    cur_bq = bid_qty[last_q]
    cur_aq = ask_qty[last_q]
    cur_mid = 0.5 * (cur_bid + cur_ask)
    depth_sum = cur_bq + cur_aq
    safe_depth_sum = np.where(depth_sum > 0.0, depth_sum, 1.0)
    safe_mid = np.where(cur_mid > 0.0, cur_mid, 1.0)

    top_imbalance = np.where(has_q & (depth_sum > 0.0), (cur_bq - cur_aq) / safe_depth_sum, 0.0)
    microprice = np.where(depth_sum > 0.0, (cur_bid * cur_aq + cur_ask * cur_bq) / safe_depth_sum, cur_mid)
    microprice_dev_bps = np.where(has_q & (cur_mid > 0.0), 10_000.0 * (microprice - cur_mid) / safe_mid, 0.0)

    # Cont-Kukanov-Stoikov raw event OFI over every BBO transition.
    raw_ofi = np.zeros(n_q, dtype=np.float64)
    if n_q > 1:
        b_prev = bid[:-1]
        b_curr = bid[1:]
        bq_prev = bid_qty[:-1]
        bq_curr = bid_qty[1:]
        a_prev = ask[:-1]
        a_curr = ask[1:]
        aq_prev = ask_qty[:-1]
        aq_curr = ask_qty[1:]
        e_bid = np.where(b_curr > b_prev, bq_curr, np.where(b_curr == b_prev, bq_curr - bq_prev, -bq_prev))
        e_ask = np.where(a_curr > a_prev, -aq_prev, np.where(a_curr == a_prev, aq_curr - aq_prev, aq_curr))
        raw_ofi[1:] = e_bid - e_ask

    cum_ofi = np.empty(n_q + 1, dtype=np.float64)
    cum_ofi[0] = 0.0
    np.cumsum(raw_ofi, out=cum_ofi[1:])

    tob_depth = 0.5 * (bid_qty + ask_qty)
    cum_depth = np.empty(n_q + 1, dtype=np.float64)
    cum_depth[0] = 0.0
    np.cumsum(tob_depth, out=cum_depth[1:])

    q_start_depth = np.searchsorted(q_ts, d_ts - depth_window_ms, side="left")
    depth_counts = q_end - q_start_depth
    depth_mean = np.where(
        depth_counts > 0,
        (cum_depth[q_end] - cum_depth[q_start_depth]) / np.maximum(depth_counts, 1),
        tob_depth[last_q],
    )
    ref_depth = np.maximum(depth_mean, 1e-9)

    q_start_200 = np.searchsorted(q_ts, d_ts - 200, side="left")
    q_start_1s = np.searchsorted(q_ts, d_ts - 1_000, side="left")
    ofi_200ms = np.where(
        has_q,
        _transform_event_flow((cum_ofi[q_end] - cum_ofi[q_start_200]) / ref_depth, ofi_transform),
        0.0,
    )
    ofi_1s = np.where(
        has_q,
        _transform_event_flow((cum_ofi[q_end] - cum_ofi[q_start_1s]) / ref_depth, ofi_transform),
        0.0,
    )

    # Aggressive signed trade flow over strictly causal [d - W, d).
    t_ts = stream.trade_ts_ms
    n_t = len(t_ts)
    if n_t > 0:
        t_qty = stream.trade_qty
        t_signed = np.where(stream.trade_is_sell, -t_qty, t_qty)
        cum_t_signed = np.empty(n_t + 1, dtype=np.float64)
        cum_t_signed[0] = 0.0
        np.cumsum(t_signed, out=cum_t_signed[1:])

        cum_t_abs = np.empty(n_t + 1, dtype=np.float64)
        cum_t_abs[0] = 0.0
        np.cumsum(t_qty, out=cum_t_abs[1:])

        t_end = np.searchsorted(t_ts, d_ts, side="left")
        t_start_200 = np.searchsorted(t_ts, d_ts - 200, side="left")
        t_start_1s = np.searchsorted(t_ts, d_ts - 1_000, side="left")
        signed_200 = cum_t_signed[t_end] - cum_t_signed[t_start_200]
        signed_1s = cum_t_signed[t_end] - cum_t_signed[t_start_1s]
        abs_200 = cum_t_abs[t_end] - cum_t_abs[t_start_200]

        tfi_200ms = np.where(has_q, _transform_event_flow(signed_200 / ref_depth, ofi_transform), 0.0)
        tfi_1s = np.where(has_q, _transform_event_flow(signed_1s / ref_depth, ofi_transform), 0.0)
        signed_trade_ratio_200ms = np.where(
            abs_200 > 0.0,
            signed_200 / np.where(abs_200 > 0.0, abs_200, 1.0),
            0.0,
        )
    else:
        tfi_200ms = np.zeros(n_d, dtype=np.float64)
        tfi_1s = np.zeros(n_d, dtype=np.float64)
        signed_trade_ratio_200ms = np.zeros(n_d, dtype=np.float64)

    # Short-horizon trailing mid return over [d - 200ms, d) with gap guard.
    past_target = d_ts - 200
    past_q = np.searchsorted(q_ts, past_target, side="left") - 1
    has_past = past_q >= 0
    safe_past = np.maximum(past_q, 0)
    past_age = past_target - q_ts[safe_past]
    quote_age = d_ts - q_ts[last_q]
    past_mid = 0.5 * (bid[safe_past] + ask[safe_past])
    safe_past_mid = np.where(past_mid > 0.0, past_mid, 1.0)
    fresh_ret = (
        has_q
        & has_past
        & (quote_age <= max_quote_age_ms)
        & (past_age <= max_quote_age_ms)
        & (past_mid > 0.0)
    )
    ret_200ms_bps = np.where(fresh_ret, 10_000.0 * (cur_mid - past_mid) / safe_past_mid, 0.0)

    # Short-horizon causal realized volatility over BBO price transitions in [d - vol_window_ms, d).
    if len(chg_idx) > 0:
        chg_ts = q_ts[chg_idx + 1]
        dt_c = chg_ts - q_ts[chg_idx]
        m0 = 0.5 * (bid[chg_idx] + ask[chg_idx])
        m1 = 0.5 * (bid[chg_idx + 1] + ask[chg_idx + 1])
        safe_m0 = np.where(m0 > 0.0, m0, 1.0)
        step_ret = np.where((dt_c <= max_quote_age_ms) & (m0 > 0.0), 10_000.0 * (m1 - m0) / safe_m0, 0.0)
        cum_r2 = np.empty(len(chg_idx) + 1, dtype=np.float64)
        cum_r2[0] = 0.0
        np.cumsum(step_ret * step_ret, out=cum_r2[1:])

        c_end = np.searchsorted(chg_ts, d_ts, side="left")
        c_start = np.searchsorted(chg_ts, d_ts - vol_window_ms, side="left")
        vol_bps = np.where(
            has_q & (quote_age <= max_quote_age_ms),
            np.sqrt(np.maximum(cum_r2[c_end] - cum_r2[c_start], 0.0)),
            0.0,
        )
    else:
        vol_bps = np.zeros(n_d, dtype=np.float64)

    features = np.empty((n_d, n_feat), dtype=np.float64)
    features[:, 0] = top_imbalance
    features[:, 1] = microprice_dev_bps
    features[:, 2] = ofi_200ms
    features[:, 3] = ofi_1s
    features[:, 4] = tfi_200ms
    features[:, 5] = tfi_1s
    features[:, 6] = signed_trade_ratio_200ms
    features[:, 7] = ret_200ms_bps
    return d_ts, features, np.ascontiguousarray(vol_bps, dtype=np.float64)


def fit_event_driven_alpha_weights(
    train_stream: RawTickStream | PreparedTickStream | Sequence[RawTickStream | PreparedTickStream],
    *,
    horizon_ms: int = 1_000,
    latency_ms: int = 25,
    ridge_alpha: float = 100.0,
    min_interval_ms: int = 50,
    trade_burst_notional: float = 50_000.0,
    trade_burst_count: int = 20,
    quote_burst_count: int = 250,
    heartbeat_ms: int = 1_000,
    depth_window_ms: int = 60_000,
    vol_window_ms: int = 5_000,
    max_quote_age_ms: int = 5_000,
    ofi_transform: EventOfiTransform = "signed_log",
    purge_tail_ms: int = 0,
) -> EventDrivenAlphaWeights:
    """Fit standardized Ridge weights for event-driven alpha strictly on training stream(s).

    Supports either a single `RawTickStream`/`PreparedTickStream` or a chronological sequence
    of daily dev streams. Targets use strictly forward mid-returns over
    `[d + latency_ms, d + latency_ms + horizon_ms]` within each stream so no cross-day
    or holdout leakage can occur.
    """
    if horizon_ms <= 0:
        raise ValueError("horizon_ms must be positive")
    if latency_ms < 0:
        raise ValueError("latency_ms must be non-negative")
    if not math.isfinite(ridge_alpha) or ridge_alpha < 0.0:
        raise ValueError("ridge_alpha must be finite and non-negative")
    if purge_tail_ms < 0:
        raise ValueError("purge_tail_ms must be non-negative")

    streams: list[RawTickStream]
    if isinstance(train_stream, (RawTickStream, PreparedTickStream)):
        streams = [_unwrap_raw_stream(train_stream)]
    else:
        streams = [_unwrap_raw_stream(s) for s in train_stream]
    if not streams:
        raise ValueError("train_stream cannot be empty")

    p = len(EVENT_ALPHA_FEATURE_NAMES)
    n_total = 0
    mean_x = np.zeros(p, dtype=np.float64)
    mean_y = 0.0
    s_xx = np.zeros((p, p), dtype=np.float64)
    s_xy = np.zeros(p, dtype=np.float64)
    s_yy = 0.0

    for stream_idx, raw in enumerate(streams):
        d_ts, x_mat, _ = _extract_event_alpha_features(
            raw,
            min_interval_ms=min_interval_ms,
            trade_burst_notional=trade_burst_notional,
            trade_burst_count=trade_burst_count,
            quote_burst_count=quote_burst_count,
            heartbeat_ms=heartbeat_ms,
            depth_window_ms=depth_window_ms,
            vol_window_ms=vol_window_ms,
            max_quote_age_ms=max_quote_age_ms,
            ofi_transform=ofi_transform,
        )
        if len(d_ts) == 0:
            continue

        q_ts = raw.quote_ts_ms
        n_q = len(q_ts)
        last_q_ts = int(q_ts[-1])
        tail_cutoff = last_q_ts - (purge_tail_ms if stream_idx == len(streams) - 1 else 0)

        entry_ts = d_ts + np.int64(latency_ms)
        exit_ts = entry_ts + np.int64(horizon_ms)
        idx_entry = np.searchsorted(q_ts, entry_ts, side="right") - 1
        idx_exit = np.searchsorted(q_ts, exit_ts, side="right") - 1

        in_bounds = (idx_entry >= 0) & (idx_exit >= 0) & (exit_ts <= tail_cutoff)
        safe_e = np.clip(idx_entry, 0, n_q - 1)
        safe_x = np.clip(idx_exit, 0, n_q - 1)
        fresh = (
            in_bounds
            & ((entry_ts - q_ts[safe_e]) <= max_quote_age_ms)
            & ((exit_ts - q_ts[safe_x]) <= max_quote_age_ms)
        )
        mid_e = 0.5 * (raw.bid[safe_e] + raw.ask[safe_e])
        mid_x = 0.5 * (raw.bid[safe_x] + raw.ask[safe_x])
        safe_mid_e = np.where(mid_e > 0.0, mid_e, 1.0)
        y_all = np.where(fresh & (mid_e > 0.0), 10_000.0 * (mid_x - mid_e) / safe_mid_e, np.nan)

        valid = fresh & np.isfinite(y_all) & np.all(np.isfinite(x_mat), axis=1)
        n_b = int(np.sum(valid))
        if n_b == 0:
            continue

        x_b = x_mat[valid]
        y_b = y_all[valid]
        mean_x_b = np.mean(x_b, axis=0)
        mean_y_b = float(np.mean(y_b))
        dx_b = x_b - mean_x_b
        dy_b = y_b - mean_y_b
        s_xx_b = dx_b.T @ dx_b
        s_xy_b = dx_b.T @ dy_b
        s_yy_b = float(np.dot(dy_b, dy_b))

        # Chan's exact parallel covariance merge across days/batches.
        if n_total == 0:
            n_total = n_b
            mean_x = mean_x_b
            mean_y = mean_y_b
            s_xx = s_xx_b
            s_xy = s_xy_b
            s_yy = s_yy_b
        else:
            n_new = n_total + n_b
            delta_x = mean_x_b - mean_x
            delta_y = mean_y_b - mean_y
            w_merge = (n_total * n_b) / float(n_new)
            s_xx = s_xx + s_xx_b + w_merge * np.outer(delta_x, delta_x)
            s_xy = s_xy + s_xy_b + w_merge * delta_x * delta_y
            s_yy = s_yy + s_yy_b + w_merge * (delta_y * delta_y)
            mean_x = mean_x + delta_x * (n_b / float(n_new))
            mean_y = mean_y + delta_y * (n_b / float(n_new))
            n_total = n_new

    if n_total < 2:
        return EventDrivenAlphaWeights(
            feature_names=EVENT_ALPHA_FEATURE_NAMES,
            feature_mean=np.zeros(p, dtype=np.float64),
            feature_std=np.ones(p, dtype=np.float64),
            coef=np.zeros(p, dtype=np.float64),
            intercept=float(mean_y) if n_total == 1 else 0.0,
            horizon_ms=horizon_ms,
            latency_ms=latency_ms,
            ridge_alpha=ridge_alpha,
            min_interval_ms=min_interval_ms,
            trade_burst_notional=trade_burst_notional,
            trade_burst_count=trade_burst_count,
            quote_burst_count=quote_burst_count,
            heartbeat_ms=heartbeat_ms,
            depth_window_ms=depth_window_ms,
            vol_window_ms=vol_window_ms,
            max_quote_age_ms=max_quote_age_ms,
            ofi_transform=ofi_transform,
            n_train_samples=n_total,
            train_r2=0.0,
        )

    var_x = np.maximum(np.diag(s_xx) / float(n_total), 0.0)
    std_x = np.where(var_x > 1e-24, np.sqrt(var_x), 1.0)
    inv_std = 1.0 / std_x
    z_t_z = s_xx * np.outer(inv_std, inv_std)
    z_t_y = s_xy * inv_std

    reg_mat = z_t_z + ridge_alpha * np.eye(p, dtype=np.float64)
    if ridge_alpha > 0.0:
        coef = np.asarray(np.linalg.solve(reg_mat, z_t_y), dtype=np.float64)
    else:
        coef = np.asarray(np.linalg.lstsq(reg_mat, z_t_y, rcond=None)[0], dtype=np.float64)

    sse = s_yy - 2.0 * float(np.dot(coef, z_t_y)) + float(coef @ z_t_z @ coef)
    train_r2 = (1.0 - sse / s_yy) if s_yy > 1e-18 else 0.0

    return EventDrivenAlphaWeights(
        feature_names=EVENT_ALPHA_FEATURE_NAMES,
        feature_mean=np.ascontiguousarray(mean_x, dtype=np.float64),
        feature_std=np.ascontiguousarray(std_x, dtype=np.float64),
        coef=np.ascontiguousarray(coef, dtype=np.float64),
        intercept=float(mean_y),
        horizon_ms=horizon_ms,
        latency_ms=latency_ms,
        ridge_alpha=ridge_alpha,
        min_interval_ms=min_interval_ms,
        trade_burst_notional=trade_burst_notional,
        trade_burst_count=trade_burst_count,
        quote_burst_count=quote_burst_count,
        heartbeat_ms=heartbeat_ms,
        depth_window_ms=depth_window_ms,
        vol_window_ms=vol_window_ms,
        max_quote_age_ms=max_quote_age_ms,
        ofi_transform=ofi_transform,
        n_train_samples=n_total,
        train_r2=float(train_r2),
    )


def predict_event_driven_alpha(
    eval_stream: RawTickStream | PreparedTickStream,
    weights: EventDrivenAlphaWeights,
    *,
    min_interval_ms: int | None = None,
    trade_burst_notional: float | None = None,
    trade_burst_count: int | None = None,
    quote_burst_count: int | None = None,
    heartbeat_ms: int | None = None,
    max_quote_age_ms: int | None = None,
) -> AlphaSignalStream:
    """Predict strictly causal (`t < signal_ts_ms`) event-driven alpha using fitted weights."""
    raw = _unwrap_raw_stream(eval_stream)
    d_ts, x_mat, vol_bps = _extract_event_alpha_features(
        raw,
        min_interval_ms=weights.min_interval_ms if min_interval_ms is None else min_interval_ms,
        trade_burst_notional=(
            weights.trade_burst_notional if trade_burst_notional is None else trade_burst_notional
        ),
        trade_burst_count=weights.trade_burst_count if trade_burst_count is None else trade_burst_count,
        quote_burst_count=weights.quote_burst_count if quote_burst_count is None else quote_burst_count,
        heartbeat_ms=weights.heartbeat_ms if heartbeat_ms is None else heartbeat_ms,
        depth_window_ms=weights.depth_window_ms,
        vol_window_ms=weights.vol_window_ms,
        max_quote_age_ms=weights.max_quote_age_ms if max_quote_age_ms is None else max_quote_age_ms,
        ofi_transform=weights.ofi_transform,
    )
    if len(d_ts) == 0:
        return AlphaSignalStream(
            signal_ts_ms=np.empty(0, dtype=np.int64),
            alpha_bps=np.empty(0, dtype=np.float64),
            vol_bps=np.empty(0, dtype=np.float64),
        )

    z = (x_mat - weights.feature_mean) / weights.feature_std
    alpha = weights.intercept + z @ weights.coef
    alpha = np.where(np.isfinite(alpha), alpha, 0.0)
    return AlphaSignalStream(
        signal_ts_ms=np.ascontiguousarray(d_ts, dtype=np.int64),
        alpha_bps=np.ascontiguousarray(alpha, dtype=np.float64),
        vol_bps=np.ascontiguousarray(vol_bps, dtype=np.float64),
    )


def build_event_driven_alpha_stream(
    stream: RawTickStream | PreparedTickStream,
    weights: EventDrivenAlphaWeights | NDArray[np.float64] | Sequence[float] | None = None,
    *,
    min_interval_ms: int | None = None,
    trade_burst_notional: float | None = None,
    trade_burst_count: int | None = None,
    quote_burst_count: int | None = None,
    heartbeat_ms: int | None = None,
    depth_window_ms: int = 60_000,
    vol_window_ms: int = 5_000,
    max_quote_age_ms: int | None = None,
    ofi_transform: EventOfiTransform = "signed_log",
    intercept: float = 0.0,
) -> AlphaSignalStream:
    """Build a fast, strictly causal (`t < signal_ts_ms`) event-driven sub-second alpha stream.

    - When `weights` is an `EventDrivenAlphaWeights` (from `fit_event_driven_alpha_weights`),
      applies standardized out-of-sample Ridge predictions.
    - When `weights` is a 1D coefficient vector of length `len(EVENT_ALPHA_FEATURE_NAMES)`,
      applies `intercept + X @ weights` directly on the causal event features.
    - When `weights` is `None`, applies a fixed zero-fit directional microstructure prior
      (never fits on `stream`, guaranteeing zero in-sample leakage).
    """
    if isinstance(weights, EventDrivenAlphaWeights):
        return predict_event_driven_alpha(
            stream,
            weights,
            min_interval_ms=min_interval_ms,
            trade_burst_notional=trade_burst_notional,
            trade_burst_count=trade_burst_count,
            quote_burst_count=quote_burst_count,
            heartbeat_ms=heartbeat_ms,
            max_quote_age_ms=max_quote_age_ms,
        )

    raw = _unwrap_raw_stream(stream)
    d_ts, x_mat, vol_bps = _extract_event_alpha_features(
        raw,
        min_interval_ms=50 if min_interval_ms is None else min_interval_ms,
        trade_burst_notional=50_000.0 if trade_burst_notional is None else trade_burst_notional,
        trade_burst_count=20 if trade_burst_count is None else trade_burst_count,
        quote_burst_count=250 if quote_burst_count is None else quote_burst_count,
        heartbeat_ms=1_000 if heartbeat_ms is None else heartbeat_ms,
        depth_window_ms=depth_window_ms,
        vol_window_ms=vol_window_ms,
        max_quote_age_ms=5_000 if max_quote_age_ms is None else max_quote_age_ms,
        ofi_transform=ofi_transform,
    )
    if len(d_ts) == 0:
        return AlphaSignalStream(
            signal_ts_ms=np.empty(0, dtype=np.int64),
            alpha_bps=np.empty(0, dtype=np.float64),
            vol_bps=np.empty(0, dtype=np.float64),
        )

    if weights is None:
        w_vec = np.asarray(_DEFAULT_EVENT_ALPHA_WEIGHTS, dtype=np.float64)
    else:
        w_vec = np.asarray(weights, dtype=np.float64)
        if w_vec.ndim != 1 or len(w_vec) != len(EVENT_ALPHA_FEATURE_NAMES):
            raise ValueError(
                f"weights vector must be 1D with length {len(EVENT_ALPHA_FEATURE_NAMES)}, got shape {w_vec.shape}"
            )
    if not math.isfinite(intercept):
        raise ValueError("intercept must be finite")

    alpha = intercept + x_mat @ w_vec
    alpha = np.where(np.isfinite(alpha), alpha, 0.0)
    return AlphaSignalStream(
        signal_ts_ms=np.ascontiguousarray(d_ts, dtype=np.int64),
        alpha_bps=np.ascontiguousarray(alpha, dtype=np.float64),
        vol_bps=np.ascontiguousarray(vol_bps, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Latency Breakeven & Realized-Spread vs Turnover Pareto Frontier Sweep
# ---------------------------------------------------------------------------


def _fee_key(fee_bps: float) -> str:
    return f"{fee_bps:.2f}"


def rebate_fee_key(fee_bps: float) -> str:
    """Label a maker tier with one decimal when that is exact, and with every digit otherwise."""
    return f"{fee_bps:+.1f}" if math.isclose(round(fee_bps, 1), fee_bps, abs_tol=1e-12) else f"{fee_bps:+.10g}"


def _clone_config(
    base: MarketMakerConfig,
    *,
    strategy: str | None = None,
    maker_fee_bps: float | None = None,
    order_latency_ms: int | None = None,
    cancel_latency_ms: int | None = None,
    queue_preserve_fraction: float | None = None,
    passive_offset_ticks: int | None = None,
    vol_spread_mult: float | None = None,
    markout_horizons_ms: tuple[int, ...] | None = None,
) -> MarketMakerConfig:
    return MarketMakerConfig(
        strategy=base.strategy if strategy is None else strategy,
        quote_notional=base.quote_notional,
        max_inventory_notional=base.max_inventory_notional,
        tick_size=base.tick_size,
        lot_size=base.lot_size,
        maker_fee_bps=base.maker_fee_bps if maker_fee_bps is None else maker_fee_bps,
        taker_fee_bps=base.taker_fee_bps,
        order_latency_ms=base.order_latency_ms if order_latency_ms is None else order_latency_ms,
        cancel_latency_ms=base.cancel_latency_ms if cancel_latency_ms is None else cancel_latency_ms,
        queue_position_scale=base.queue_position_scale,
        cancel_ahead_fraction=base.cancel_ahead_fraction,
        quote_refresh_ms=base.quote_refresh_ms,
        inventory_skew_bps=base.inventory_skew_bps,
        inventory_risk_aversion=base.inventory_risk_aversion,
        base_half_spread_bps=base.base_half_spread_bps,
        alpha_skew_weight=base.alpha_skew_weight,
        alpha_cancel_threshold_bps=base.alpha_cancel_threshold_bps,
        alpha_backoff_ticks=base.alpha_backoff_ticks,
        pull_adverse_quote=base.pull_adverse_quote,
        improve_touch_on_alpha=base.improve_touch_on_alpha,
        markout_horizons_ms=base.markout_horizons_ms if markout_horizons_ms is None else markout_horizons_ms,
        initial_capital=base.initial_capital,
        flatten_at_end=base.flatten_at_end,
        periods_per_year=base.periods_per_year,
        coalesce_same_price=base.coalesce_same_price,
        queue_preserve_fraction=(
            base.queue_preserve_fraction if queue_preserve_fraction is None else queue_preserve_fraction
        ),
        hysteresis_override_bps=base.hysteresis_override_bps,
        passive_offset_ticks=base.passive_offset_ticks if passive_offset_ticks is None else passive_offset_ticks,
        vol_spread_mult=base.vol_spread_mult if vol_spread_mult is None else vol_spread_mult,
        min_spread_bps=base.min_spread_bps,
    )


@dataclass(frozen=True)
class MMLatencyPoint:
    strategy_label: str
    strategy: str
    signal_mode: str
    latency_ms: int
    fills_total: int
    quotes_activated: int
    fill_rate: float
    turnover_notional: float
    cancels_sent: int
    adverse_cancels_sent: int
    fills_during_cancel_flight: int
    cancel_flight_fill_pct: float
    hysteresis_holds: int
    gross_spread_captured_bps: float
    adverse_selection_bps: float
    realized_spread_bps: float
    markout_count: int
    net_pnl_usd_by_fee: dict[str, float]
    net_pnl_bps_by_fee: dict[str, float]
    net_realized_spread_bps_by_fee: dict[str, float]
    daily_sharpe_by_fee: dict[str, float]
    peak_abs_inventory_notional: float
    max_drawdown_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_label": self.strategy_label,
            "strategy": self.strategy,
            "signal_mode": self.signal_mode,
            "latency_ms": self.latency_ms,
            "fills_total": self.fills_total,
            "quotes_activated": self.quotes_activated,
            "fill_rate": self.fill_rate,
            "turnover_notional": self.turnover_notional,
            "cancels_sent": self.cancels_sent,
            "adverse_cancels_sent": self.adverse_cancels_sent,
            "fills_during_cancel_flight": self.fills_during_cancel_flight,
            "cancel_flight_fill_pct": self.cancel_flight_fill_pct,
            "hysteresis_holds": self.hysteresis_holds,
            "gross_spread_captured_bps": self.gross_spread_captured_bps,
            "adverse_selection_bps": self.adverse_selection_bps,
            "realized_spread_bps": self.realized_spread_bps,
            "markout_count": self.markout_count,
            "net_pnl_usd_by_fee": dict(self.net_pnl_usd_by_fee),
            "net_pnl_bps_by_fee": dict(self.net_pnl_bps_by_fee),
            "net_realized_spread_bps_by_fee": dict(self.net_realized_spread_bps_by_fee),
            "daily_sharpe_by_fee": dict(self.daily_sharpe_by_fee),
            "peak_abs_inventory_notional": self.peak_abs_inventory_notional,
            "max_drawdown_usd": self.max_drawdown_usd,
        }


@dataclass(frozen=True)
class MMParetoPoint:
    passive_offset_ticks: int
    vol_spread_mult: float
    queue_preserve_fraction: float
    latency_ms: int
    fills_total: int
    quotes_activated: int
    fill_rate: float
    turnover_notional: float
    cancels_sent: int
    adverse_cancels_sent: int
    fills_during_cancel_flight: int
    cancel_flight_fill_pct: float
    hysteresis_holds: int
    gross_spread_captured_bps: float
    adverse_selection_bps: float
    realized_spread_bps: float
    markout_count: int
    net_pnl_usd_by_fee: dict[str, float]
    net_pnl_bps_by_fee: dict[str, float]
    net_realized_spread_bps_by_fee: dict[str, float]
    peak_abs_inventory_notional: float
    is_pareto_optimal: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "passive_offset_ticks": self.passive_offset_ticks,
            "vol_spread_mult": self.vol_spread_mult,
            "queue_preserve_fraction": self.queue_preserve_fraction,
            "latency_ms": self.latency_ms,
            "fills_total": self.fills_total,
            "quotes_activated": self.quotes_activated,
            "fill_rate": self.fill_rate,
            "turnover_notional": self.turnover_notional,
            "cancels_sent": self.cancels_sent,
            "adverse_cancels_sent": self.adverse_cancels_sent,
            "fills_during_cancel_flight": self.fills_during_cancel_flight,
            "cancel_flight_fill_pct": self.cancel_flight_fill_pct,
            "hysteresis_holds": self.hysteresis_holds,
            "gross_spread_captured_bps": self.gross_spread_captured_bps,
            "adverse_selection_bps": self.adverse_selection_bps,
            "realized_spread_bps": self.realized_spread_bps,
            "markout_count": self.markout_count,
            "net_pnl_usd_by_fee": dict(self.net_pnl_usd_by_fee),
            "net_pnl_bps_by_fee": dict(self.net_pnl_bps_by_fee),
            "net_realized_spread_bps_by_fee": dict(self.net_realized_spread_bps_by_fee),
            "peak_abs_inventory_notional": self.peak_abs_inventory_notional,
            "is_pareto_optimal": self.is_pareto_optimal,
        }


@dataclass(frozen=True)
class MMLatencyParetoSweepResult:
    latencies_ms: tuple[int, ...]
    pareto_latency_ms: int
    markout_horizon_ms: int
    maker_fee_tiers_bps: tuple[float, ...]
    latency_curve: list[MMLatencyPoint]
    breakeven_latency_ms: dict[str, dict[str, float | None]]
    realized_spread_breakeven_latency_ms: dict[str, dict[str, float | None]]
    pareto_grid: list[MMParetoPoint]
    pareto_frontier: list[MMParetoPoint]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "latencies_ms": list(self.latencies_ms),
            "pareto_latency_ms": self.pareto_latency_ms,
            "markout_horizon_ms": self.markout_horizon_ms,
            "maker_fee_tiers_bps": list(self.maker_fee_tiers_bps),
            "latency_curve": [pt.to_dict() for pt in self.latency_curve],
            "breakeven_latency_ms": {
                strat: dict(fees) for strat, fees in self.breakeven_latency_ms.items()
            },
            "realized_spread_breakeven_latency_ms": {
                strat: dict(fees) for strat, fees in self.realized_spread_breakeven_latency_ms.items()
            },
            "pareto_grid": [pt.to_dict() for pt in self.pareto_grid],
            "pareto_frontier": [pt.to_dict() for pt in self.pareto_frontier],
            "elapsed_seconds": self.elapsed_seconds,
        }


def _estimate_breakeven_latency(pairs: Sequence[tuple[int, float]]) -> float | None:
    """Estimate highest latency (ms) where performance >= 0 via piecewise-linear interpolation.

    Returns `None` if performance is negative at every tested latency, `float(max_lat)` if
    non-negative across the entire grid, or the linearly interpolated crossing latency.
    """
    if not pairs:
        return None
    ordered = sorted(pairs, key=lambda item: item[0])
    nonneg_indices = [i for i, (_, val) in enumerate(ordered) if val >= 0.0]
    if not nonneg_indices:
        return None
    last_pos = nonneg_indices[-1]
    if last_pos == len(ordered) - 1:
        return float(ordered[last_pos][0])
    l0, y0 = ordered[last_pos]
    l1, y1 = ordered[last_pos + 1]
    denom = y0 - y1
    if denom <= 1e-18:
        return float(l0)
    return float(l0 + (l1 - l0) * (y0 / denom))


def _compute_breakeven_maps(
    latency_curve: Sequence[MMLatencyPoint],
    maker_fee_tiers_bps: Sequence[float],
) -> tuple[dict[str, dict[str, float | None]], dict[str, dict[str, float | None]]]:
    labels: list[str] = []
    for pt in latency_curve:
        if pt.strategy_label not in labels:
            labels.append(pt.strategy_label)
    pnl_be: dict[str, dict[str, float | None]] = {}
    rs_be: dict[str, dict[str, float | None]] = {}
    for label in labels:
        pts = [pt for pt in latency_curve if pt.strategy_label == label]
        pnl_be[label] = {}
        rs_be[label] = {}
        for fee in maker_fee_tiers_bps:
            fkey = _fee_key(fee)
            pnl_pairs = [(pt.latency_ms, pt.net_pnl_bps_by_fee[fkey]) for pt in pts if pt.fills_total > 0]
            rs_pairs = [(pt.latency_ms, pt.net_realized_spread_bps_by_fee[fkey]) for pt in pts if pt.markout_count > 0]
            pnl_be[label][fkey] = _estimate_breakeven_latency(pnl_pairs)
            rs_be[label][fkey] = _estimate_breakeven_latency(rs_pairs)
    return pnl_be, rs_be


def _mark_pareto_frontier(points: Sequence[MMParetoPoint]) -> tuple[list[MMParetoPoint], list[MMParetoPoint]]:
    """Mark active points non-dominated in `(realized_spread_bps, turnover_notional)`."""
    n = len(points)
    is_opt = [False] * n
    for i, a in enumerate(points):
        if a.fills_total <= 0 or a.turnover_notional <= 0.0:
            continue
        dominated = False
        for j, b in enumerate(points):
            if i == j or b.fills_total <= 0 or b.turnover_notional <= 0.0:
                continue
            if (
                b.realized_spread_bps >= a.realized_spread_bps - 1e-12
                and b.turnover_notional >= a.turnover_notional - 1e-9
                and (
                    b.realized_spread_bps > a.realized_spread_bps + 1e-12
                    or b.turnover_notional > a.turnover_notional + 1e-9
                )
            ):
                dominated = True
                break
        if not dominated:
            is_opt[i] = True

    updated: list[MMParetoPoint] = []
    frontier: list[MMParetoPoint] = []
    for pt, opt in zip(points, is_opt, strict=True):
        new_pt = MMParetoPoint(
            passive_offset_ticks=pt.passive_offset_ticks,
            vol_spread_mult=pt.vol_spread_mult,
            queue_preserve_fraction=pt.queue_preserve_fraction,
            latency_ms=pt.latency_ms,
            fills_total=pt.fills_total,
            quotes_activated=pt.quotes_activated,
            fill_rate=pt.fill_rate,
            turnover_notional=pt.turnover_notional,
            cancels_sent=pt.cancels_sent,
            adverse_cancels_sent=pt.adverse_cancels_sent,
            fills_during_cancel_flight=pt.fills_during_cancel_flight,
            cancel_flight_fill_pct=pt.cancel_flight_fill_pct,
            hysteresis_holds=pt.hysteresis_holds,
            gross_spread_captured_bps=pt.gross_spread_captured_bps,
            adverse_selection_bps=pt.adverse_selection_bps,
            realized_spread_bps=pt.realized_spread_bps,
            markout_count=pt.markout_count,
            net_pnl_usd_by_fee=dict(pt.net_pnl_usd_by_fee),
            net_pnl_bps_by_fee=dict(pt.net_pnl_bps_by_fee),
            net_realized_spread_bps_by_fee=dict(pt.net_realized_spread_bps_by_fee),
            peak_abs_inventory_notional=pt.peak_abs_inventory_notional,
            is_pareto_optimal=opt,
        )
        updated.append(new_pt)
        if opt:
            frontier.append(new_pt)

    frontier.sort(key=lambda item: (item.turnover_notional, -item.realized_spread_bps))
    return updated, frontier


def run_mm_latency_pareto_sweep(
    stream: RawTickStream | PreparedTickStream,
    *,
    base_config: MarketMakerConfig,
    signals_1hz: AlphaSignalStream | None = None,
    signals_event: AlphaSignalStream | None = None,
    event_weights: EventDrivenAlphaWeights | None = None,
    latencies_ms: Sequence[int] = (0, 1, 2, 5, 10, 25, 100),
    passive_offset_grid: Sequence[int] = (0, 1, 2),
    vol_spread_grid: Sequence[float] = (0.0, 0.25, 0.5),
    queue_preserve_grid: Sequence[float] = (0.0, 0.35, 0.7),
    maker_fee_tiers_bps: Sequence[float] = (-0.2, 0.0),
    pareto_latency_ms: int | None = None,
    markout_horizon_ms: int = 1_000,
    run_latency_curve: bool = True,
    run_pareto: bool = True,
) -> MMLatencyParetoSweepResult:
    """Prepare the tick stream ONCE and sweep (a) latency breakeven curves and (b) Pareto frontier."""
    t0 = time.perf_counter()
    validate_config(base_config)
    if markout_horizon_ms <= 0:
        raise ValueError("markout_horizon_ms must be positive")
    if any(lat < 0 for lat in latencies_ms):
        raise ValueError("latencies_ms must be non-negative")
    if any(off < 0 for off in passive_offset_grid):
        raise ValueError("passive_offset_grid must be non-negative")
    if any(not math.isfinite(v) or v < 0.0 for v in vol_spread_grid):
        raise ValueError("vol_spread_grid must be finite and non-negative")
    if any(not math.isfinite(q) or not 0.0 <= q <= 1.0 for q in queue_preserve_grid):
        raise ValueError("queue_preserve_grid must be finite and in [0, 1]")
    if not maker_fee_tiers_bps:
        raise ValueError("maker_fee_tiers_bps cannot be empty")

    raw_stream = _unwrap_raw_stream(stream)
    if signals_event is not None:
        sig_ev = signals_event
    elif event_weights is not None:
        sig_ev = predict_event_driven_alpha(raw_stream, event_weights)
    else:
        sig_ev = build_event_driven_alpha_stream(raw_stream)

    extra_ts: list[NDArray[np.int64]] = []
    if signals_1hz is not None and len(signals_1hz.signal_ts_ms) > 0:
        extra_ts.append(signals_1hz.signal_ts_ms)
    if isinstance(stream, PreparedTickStream):
        prepared = stream
    else:
        prepared = prepare_tick_stream(
            raw_stream,
            sig_ev,
            coalesce_same_price=base_config.coalesce_same_price,
            extra_signal_ts_ms=extra_ts if extra_ts else None,
        )

    buffers = _build_sim_buffers(prepared, base_config.cancel_ahead_fraction)
    horizons = (
        base_config.markout_horizons_ms
        if markout_horizon_ms in base_config.markout_horizons_ms
        else tuple(sorted((*base_config.markout_horizons_ms, markout_horizon_ms)))
    )
    fee_tiers = tuple(float(f) for f in maker_fee_tiers_bps)
    lat_tuple = tuple(int(lat) for lat in latencies_ms)
    p_lat = base_config.order_latency_ms if pareto_latency_ms is None else int(pareto_latency_ms)
    if p_lat < 0:
        raise ValueError("pareto_latency_ms must be non-negative")

    latency_curve: list[MMLatencyPoint] = []
    if run_latency_curve:
        specs: list[tuple[str, str, str, AlphaSignalStream | None]] = [
            ("naive_mm", "naive_mm", "none", None),
            ("inventory_mm", "inventory_mm", "none", None),
        ]
        if signals_1hz is not None:
            specs.append(("alpha_skew_mm_1hz", "alpha_skew_mm", "1hz", signals_1hz))
        specs.append(("alpha_skew_mm_event", "alpha_skew_mm", "event_driven", sig_ev))
        specs.append(("queue_preserve_mm", "queue_preserve_mm", "event_driven", sig_ev))

        for lat in lat_tuple:
            for label, strat, sig_mode, sig_stream in specs:
                cfg = _clone_config(
                    base_config,
                    strategy=strat,
                    maker_fee_bps=0.0,
                    order_latency_ms=lat,
                    cancel_latency_ms=lat,
                    markout_horizons_ms=horizons,
                )
                base_res = _simulate_with_buffers(buffers, cfg, signals=sig_stream, return_fills=True)
                pnl_usd_map: dict[str, float] = {}
                pnl_bps_map: dict[str, float] = {}
                net_rs_map: dict[str, float] = {}
                sharpe_map: dict[str, float] = {}
                for fee in fee_tiers:
                    fkey = _fee_key(fee)
                    rep = (
                        base_res
                        if abs(fee) <= 1e-12
                        else reprice_with_maker_fee(base_res, fee, periods_per_year=base_config.periods_per_year)
                    )
                    pnl_usd_map[fkey] = rep.net_flattened_pnl_usd
                    pnl_bps_map[fkey] = rep.net_pnl_bps_on_turnover
                    net_rs_map[fkey] = rep.net_realized_spread_bps.get(markout_horizon_ms, 0.0)
                    sharpe_map[fkey] = rep.daily_sharpe

                cxl_flight_pct = (
                    100.0 * base_res.fills_during_cancel_flight / base_res.fills_total
                    if base_res.fills_total > 0
                    else 0.0
                )
                latency_curve.append(
                    MMLatencyPoint(
                        strategy_label=label,
                        strategy=strat,
                        signal_mode=sig_mode,
                        latency_ms=lat,
                        fills_total=base_res.fills_total,
                        quotes_activated=base_res.quotes_activated,
                        fill_rate=base_res.fill_rate,
                        turnover_notional=base_res.turnover_notional,
                        cancels_sent=base_res.cancels_sent,
                        adverse_cancels_sent=base_res.adverse_cancels_sent,
                        fills_during_cancel_flight=base_res.fills_during_cancel_flight,
                        cancel_flight_fill_pct=cxl_flight_pct,
                        hysteresis_holds=base_res.hysteresis_holds,
                        gross_spread_captured_bps=base_res.gross_spread_captured_bps,
                        adverse_selection_bps=base_res.adverse_selection_bps.get(markout_horizon_ms, 0.0),
                        realized_spread_bps=base_res.realized_spread_bps.get(markout_horizon_ms, 0.0),
                        markout_count=base_res.markout_counts.get(markout_horizon_ms, 0),
                        net_pnl_usd_by_fee=pnl_usd_map,
                        net_pnl_bps_by_fee=pnl_bps_map,
                        net_realized_spread_bps_by_fee=net_rs_map,
                        daily_sharpe_by_fee=sharpe_map,
                        peak_abs_inventory_notional=base_res.peak_abs_inventory_notional,
                        max_drawdown_usd=base_res.max_drawdown_usd,
                    )
                )

    pnl_be, rs_be = _compute_breakeven_maps(latency_curve, fee_tiers)

    raw_pareto: list[MMParetoPoint] = []
    if run_pareto:
        for offset in passive_offset_grid:
            for vmult in vol_spread_grid:
                for qpf in queue_preserve_grid:
                    cfg = _clone_config(
                        base_config,
                        strategy="queue_preserve_mm",
                        maker_fee_bps=0.0,
                        order_latency_ms=p_lat,
                        cancel_latency_ms=p_lat,
                        passive_offset_ticks=int(offset),
                        vol_spread_mult=float(vmult),
                        queue_preserve_fraction=float(qpf),
                        markout_horizons_ms=horizons,
                    )
                    base_res = _simulate_with_buffers(buffers, cfg, signals=sig_ev, return_fills=False)
                    pnl_usd_map = {}
                    pnl_bps_map = {}
                    net_rs_map = {}
                    for fee in fee_tiers:
                        fkey = _fee_key(fee)
                        rep = (
                            base_res
                            if abs(fee) <= 1e-12
                            else reprice_with_maker_fee(base_res, fee, periods_per_year=base_config.periods_per_year)
                        )
                        pnl_usd_map[fkey] = rep.net_flattened_pnl_usd
                        pnl_bps_map[fkey] = rep.net_pnl_bps_on_turnover
                        net_rs_map[fkey] = rep.net_realized_spread_bps.get(markout_horizon_ms, 0.0)

                    cxl_flight_pct = (
                        100.0 * base_res.fills_during_cancel_flight / base_res.fills_total
                        if base_res.fills_total > 0
                        else 0.0
                    )
                    raw_pareto.append(
                        MMParetoPoint(
                            passive_offset_ticks=int(offset),
                            vol_spread_mult=float(vmult),
                            queue_preserve_fraction=float(qpf),
                            latency_ms=p_lat,
                            fills_total=base_res.fills_total,
                            quotes_activated=base_res.quotes_activated,
                            fill_rate=base_res.fill_rate,
                            turnover_notional=base_res.turnover_notional,
                            cancels_sent=base_res.cancels_sent,
                            adverse_cancels_sent=base_res.adverse_cancels_sent,
                            fills_during_cancel_flight=base_res.fills_during_cancel_flight,
                            cancel_flight_fill_pct=cxl_flight_pct,
                            hysteresis_holds=base_res.hysteresis_holds,
                            gross_spread_captured_bps=base_res.gross_spread_captured_bps,
                            adverse_selection_bps=base_res.adverse_selection_bps.get(markout_horizon_ms, 0.0),
                            realized_spread_bps=base_res.realized_spread_bps.get(markout_horizon_ms, 0.0),
                            markout_count=base_res.markout_counts.get(markout_horizon_ms, 0),
                            net_pnl_usd_by_fee=pnl_usd_map,
                            net_pnl_bps_by_fee=pnl_bps_map,
                            net_realized_spread_bps_by_fee=net_rs_map,
                            peak_abs_inventory_notional=base_res.peak_abs_inventory_notional,
                            is_pareto_optimal=False,
                        )
                    )

    pareto_grid, pareto_frontier = _mark_pareto_frontier(raw_pareto)

    return MMLatencyParetoSweepResult(
        latencies_ms=lat_tuple,
        pareto_latency_ms=p_lat,
        markout_horizon_ms=markout_horizon_ms,
        maker_fee_tiers_bps=fee_tiers,
        latency_curve=latency_curve,
        breakeven_latency_ms=pnl_be,
        realized_spread_breakeven_latency_ms=rs_be,
        pareto_grid=pareto_grid,
        pareto_frontier=pareto_frontier,
        elapsed_seconds=time.perf_counter() - t0,
    )


def aggregate_mm_latency_pareto_sweeps(
    sweeps: Sequence[MMLatencyParetoSweepResult],
) -> MMLatencyParetoSweepResult:
    """Aggregate multiple daily `MMLatencyParetoSweepResult` runs into one multi-day summary."""
    if not sweeps:
        raise ValueError("sweeps cannot be empty")
    ref = sweeps[0]
    fee_tiers = ref.maker_fee_tiers_bps
    fee_keys = [_fee_key(f) for f in fee_tiers]

    # Aggregate latency curve points by (latency_ms, strategy_label) preserving insertion order.
    lat_groups: dict[tuple[int, str], list[MMLatencyPoint]] = {}
    for sw in sweeps:
        for pt in sw.latency_curve:
            lat_groups.setdefault((pt.latency_ms, pt.strategy_label), []).append(pt)

    agg_latency: list[MMLatencyPoint] = []
    for pts in lat_groups.values():
        p0 = pts[0]
        fills_total = sum(p.fills_total for p in pts)
        quotes_activated = sum(p.quotes_activated for p in pts)
        filled_quotes_est = sum(p.fill_rate * p.quotes_activated for p in pts)
        fill_rate = filled_quotes_est / quotes_activated if quotes_activated > 0 else 0.0
        turnover = sum(p.turnover_notional for p in pts)
        cancels = sum(p.cancels_sent for p in pts)
        adv_cancels = sum(p.adverse_cancels_sent for p in pts)
        cxl_fills = sum(p.fills_during_cancel_flight for p in pts)
        cxl_pct = 100.0 * cxl_fills / fills_total if fills_total > 0 else 0.0
        hyst_holds = sum(p.hysteresis_holds for p in pts)
        mk_cnt = sum(p.markout_count for p in pts)

        gross_sp = (
            sum(p.gross_spread_captured_bps * p.turnover_notional for p in pts) / turnover
            if turnover > 0.0
            else 0.0
        )
        mk_weights = [
            (p.turnover_notional * (p.markout_count / p.fills_total)) if p.fills_total > 0 else 0.0
            for p in pts
        ]
        mw_sum = sum(mk_weights)
        adv_sel = (
            sum(w * p.adverse_selection_bps for w, p in zip(mk_weights, pts, strict=True)) / mw_sum
            if mw_sum > 0.0
            else 0.0
        )
        real_sp = (
            sum(w * p.realized_spread_bps for w, p in zip(mk_weights, pts, strict=True)) / mw_sum
            if mw_sum > 0.0
            else 0.0
        )

        pnl_usd_map: dict[str, float] = {}
        pnl_bps_map: dict[str, float] = {}
        net_rs_map: dict[str, float] = {}
        sharpe_map: dict[str, float] = {}
        for fee, fkey in zip(fee_tiers, fee_keys, strict=True):
            total_usd = sum(p.net_pnl_usd_by_fee.get(fkey, 0.0) for p in pts)
            pnl_usd_map[fkey] = total_usd
            pnl_bps_map[fkey] = (total_usd / turnover * 10_000.0) if turnover > 0.0 else 0.0
            net_rs_map[fkey] = (real_sp - fee) if mk_cnt > 0 else 0.0
            sharpe_map[fkey] = _sharpe([p.net_pnl_usd_by_fee.get(fkey, 0.0) for p in pts])

        agg_latency.append(
            MMLatencyPoint(
                strategy_label=p0.strategy_label,
                strategy=p0.strategy,
                signal_mode=p0.signal_mode,
                latency_ms=p0.latency_ms,
                fills_total=fills_total,
                quotes_activated=quotes_activated,
                fill_rate=fill_rate,
                turnover_notional=turnover,
                cancels_sent=cancels,
                adverse_cancels_sent=adv_cancels,
                fills_during_cancel_flight=cxl_fills,
                cancel_flight_fill_pct=cxl_pct,
                hysteresis_holds=hyst_holds,
                gross_spread_captured_bps=gross_sp,
                adverse_selection_bps=adv_sel,
                realized_spread_bps=real_sp,
                markout_count=mk_cnt,
                net_pnl_usd_by_fee=pnl_usd_map,
                net_pnl_bps_by_fee=pnl_bps_map,
                net_realized_spread_bps_by_fee=net_rs_map,
                daily_sharpe_by_fee=sharpe_map,
                peak_abs_inventory_notional=max(p.peak_abs_inventory_notional for p in pts),
                max_drawdown_usd=max(p.max_drawdown_usd for p in pts),
            )
        )

    pnl_be, rs_be = _compute_breakeven_maps(agg_latency, fee_tiers)

    pareto_groups: dict[tuple[int, float, float], list[MMParetoPoint]] = {}
    for sw in sweeps:
        for p_pt in sw.pareto_grid:
            pareto_groups.setdefault(
                (p_pt.passive_offset_ticks, p_pt.vol_spread_mult, p_pt.queue_preserve_fraction), []
            ).append(p_pt)

    raw_pareto: list[MMParetoPoint] = []
    for p_pts in pareto_groups.values():
        pp0 = p_pts[0]
        fills_total = sum(p.fills_total for p in p_pts)
        quotes_activated = sum(p.quotes_activated for p in p_pts)
        filled_quotes_est = sum(p.fill_rate * p.quotes_activated for p in p_pts)
        fill_rate = filled_quotes_est / quotes_activated if quotes_activated > 0 else 0.0
        turnover = sum(p.turnover_notional for p in p_pts)
        cancels = sum(p.cancels_sent for p in p_pts)
        adv_cancels = sum(p.adverse_cancels_sent for p in p_pts)
        cxl_fills = sum(p.fills_during_cancel_flight for p in p_pts)
        cxl_pct = 100.0 * cxl_fills / fills_total if fills_total > 0 else 0.0
        hyst_holds = sum(p.hysteresis_holds for p in p_pts)
        mk_cnt = sum(p.markout_count for p in p_pts)

        gross_sp = (
            sum(p.gross_spread_captured_bps * p.turnover_notional for p in p_pts) / turnover
            if turnover > 0.0
            else 0.0
        )
        mk_weights = [
            (p.turnover_notional * (p.markout_count / p.fills_total)) if p.fills_total > 0 else 0.0
            for p in p_pts
        ]
        mw_sum = sum(mk_weights)
        adv_sel = (
            sum(w * p.adverse_selection_bps for w, p in zip(mk_weights, p_pts, strict=True)) / mw_sum
            if mw_sum > 0.0
            else 0.0
        )
        real_sp = (
            sum(w * p.realized_spread_bps for w, p in zip(mk_weights, p_pts, strict=True)) / mw_sum
            if mw_sum > 0.0
            else 0.0
        )
        pnl_usd_map = {}
        pnl_bps_map = {}
        net_rs_map = {}
        for fee, fkey in zip(fee_tiers, fee_keys, strict=True):
            total_usd = sum(p.net_pnl_usd_by_fee.get(fkey, 0.0) for p in p_pts)
            pnl_usd_map[fkey] = total_usd
            pnl_bps_map[fkey] = (total_usd / turnover * 10_000.0) if turnover > 0.0 else 0.0
            net_rs_map[fkey] = (real_sp - fee) if mk_cnt > 0 else 0.0

        raw_pareto.append(
            MMParetoPoint(
                passive_offset_ticks=pp0.passive_offset_ticks,
                vol_spread_mult=pp0.vol_spread_mult,
                queue_preserve_fraction=pp0.queue_preserve_fraction,
                latency_ms=pp0.latency_ms,
                fills_total=fills_total,
                quotes_activated=quotes_activated,
                fill_rate=fill_rate,
                turnover_notional=turnover,
                cancels_sent=cancels,
                adverse_cancels_sent=adv_cancels,
                fills_during_cancel_flight=cxl_fills,
                cancel_flight_fill_pct=cxl_pct,
                hysteresis_holds=hyst_holds,
                gross_spread_captured_bps=gross_sp,
                adverse_selection_bps=adv_sel,
                realized_spread_bps=real_sp,
                markout_count=mk_cnt,
                net_pnl_usd_by_fee=pnl_usd_map,
                net_pnl_bps_by_fee=pnl_bps_map,
                net_realized_spread_bps_by_fee=net_rs_map,
                peak_abs_inventory_notional=max(p.peak_abs_inventory_notional for p in p_pts),
                is_pareto_optimal=False,
            )
        )

    pareto_grid, pareto_frontier = _mark_pareto_frontier(raw_pareto)
    return MMLatencyParetoSweepResult(
        latencies_ms=ref.latencies_ms,
        pareto_latency_ms=ref.pareto_latency_ms,
        markout_horizon_ms=ref.markout_horizon_ms,
        maker_fee_tiers_bps=fee_tiers,
        latency_curve=agg_latency,
        breakeven_latency_ms=pnl_be,
        realized_spread_breakeven_latency_ms=rs_be,
        pareto_grid=pareto_grid,
        pareto_frontier=pareto_frontier,
        elapsed_seconds=sum(sw.elapsed_seconds for sw in sweeps),
    )


@dataclass(frozen=True)
class MMQueueRebatePoint:
    """Single point on the passive MM queue-priority vs. maker-rebate profitability boundary."""

    queue_position_scale: float
    latency_ms: int
    fills_total: int
    turnover_notional: float
    gross_spread_captured_bps: float
    adverse_selection_bps: float
    realized_spread_bps: float
    markout_count: int
    net_pnl_usd_by_fee: dict[str, float]
    net_pnl_bps_by_fee: dict[str, float]
    breakeven_maker_fee_bps: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "queue_position_scale": float(self.queue_position_scale),
            "latency_ms": int(self.latency_ms),
            "fills_total": int(self.fills_total),
            "turnover_notional": float(self.turnover_notional),
            "gross_spread_captured_bps": float(self.gross_spread_captured_bps),
            "adverse_selection_bps": float(self.adverse_selection_bps),
            "realized_spread_bps": float(self.realized_spread_bps),
            "markout_count": int(self.markout_count),
            "net_pnl_usd_by_fee": {k: float(v) for k, v in self.net_pnl_usd_by_fee.items()},
            "net_pnl_bps_by_fee": {k: float(v) for k, v in self.net_pnl_bps_by_fee.items()},
            "breakeven_maker_fee_bps": float(self.breakeven_maker_fee_bps),
        }


@dataclass(frozen=True)
class MMQueueRebateFrontierResult:
    """Passive MM profitability map across queue priority and maker fee/rebate tiers."""

    queue_scales: tuple[float, ...]
    maker_fee_tiers_bps: tuple[float, ...]
    latency_ms: int
    markout_horizon_ms: int
    points: list[MMQueueRebatePoint]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "queue_scales": [float(q) for q in self.queue_scales],
            "maker_fee_tiers_bps": [float(f) for f in self.maker_fee_tiers_bps],
            "latency_ms": int(self.latency_ms),
            "markout_horizon_ms": int(self.markout_horizon_ms),
            "points": [pt.to_dict() for pt in self.points],
            "elapsed_seconds": float(self.elapsed_seconds),
        }


def run_mm_queue_rebate_frontier(
    stream: RawTickStream | PreparedTickStream,
    *,
    base_config: MarketMakerConfig,
    signals: AlphaSignalStream | None = None,
    queue_scales: Sequence[float] = (0.0, 0.25, 0.5, 1.0),
    maker_fee_tiers_bps: Sequence[float] = (0.0, -0.1, -0.2, -0.3, -0.4, -0.5),
    markout_horizon_ms: int = 1_000,
) -> MMQueueRebateFrontierResult:
    """Sweep queue-priority scales and maker rebate tiers to locate passive MM breakeven."""
    t0 = time.perf_counter()
    q_scales = tuple(float(q) for q in queue_scales)
    fee_tiers = tuple(float(f) for f in maker_fee_tiers_bps)
    if not q_scales:
        raise ValueError("queue_scales must be non-empty")
    if not fee_tiers:
        raise ValueError("maker_fee_tiers_bps must be non-empty")
    for qs in q_scales:
        if not (0.0 <= qs <= 1.0):
            raise ValueError(f"queue_position_scale must be in [0, 1], got {qs}")

    prepared = (
        stream
        if isinstance(stream, PreparedTickStream)
        else prepare_tick_stream(stream, signals, coalesce_same_price=base_config.coalesce_same_price)
    )
    buffers = _build_sim_buffers(prepared, base_config.cancel_ahead_fraction)
    fee_keys = [rebate_fee_key(f) for f in fee_tiers]

    points: list[MMQueueRebatePoint] = []
    for qs in q_scales:
        cfg_zero = replace(
            base_config,
            queue_position_scale=qs,
            maker_fee_bps=0.0,
        )
        res0 = _simulate_with_buffers(buffers, cfg_zero, signals)
        pnl_usd_map: dict[str, float] = {}
        pnl_bps_map: dict[str, float] = {}
        for fee, fkey in zip(fee_tiers, fee_keys, strict=True):
            r_fee = reprice_with_maker_fee(res0, fee)
            pnl_usd_map[fkey] = float(r_fee.net_flattened_pnl_usd)
            pnl_bps_map[fkey] = float(r_fee.net_pnl_bps_on_turnover)
        # Positive maker_fee_bps is a cost; negative is a rebate.
        # Net PnL_bps(fee) = Net PnL_bps(0) - fee => breaks even when fee = Net PnL_bps(0).
        be_fee = float(res0.net_pnl_bps_on_turnover)
        points.append(
            MMQueueRebatePoint(
                queue_position_scale=qs,
                latency_ms=int(base_config.order_latency_ms),
                fills_total=int(res0.fills_total),
                turnover_notional=float(res0.turnover_notional),
                gross_spread_captured_bps=float(res0.gross_spread_captured_bps),
                adverse_selection_bps=float(res0.adverse_selection_bps.get(markout_horizon_ms, 0.0)),
                realized_spread_bps=float(res0.realized_spread_bps.get(markout_horizon_ms, 0.0)),
                markout_count=int(res0.markout_counts.get(markout_horizon_ms, 0)),
                net_pnl_usd_by_fee=pnl_usd_map,
                net_pnl_bps_by_fee=pnl_bps_map,
                breakeven_maker_fee_bps=be_fee,
            )
        )

    return MMQueueRebateFrontierResult(
        queue_scales=q_scales,
        maker_fee_tiers_bps=fee_tiers,
        latency_ms=int(base_config.order_latency_ms),
        markout_horizon_ms=int(markout_horizon_ms),
        points=points,
        elapsed_seconds=float(time.perf_counter() - t0),
    )


def aggregate_mm_queue_rebate_frontiers(
    frontiers: Sequence[MMQueueRebateFrontierResult],
) -> MMQueueRebateFrontierResult:
    """Aggregate per-day MMQueueRebateFrontierResult objects across multi-day holdout sessions."""
    if not frontiers:
        raise ValueError("frontiers must be non-empty")
    ref = frontiers[0]
    fee_tiers = ref.maker_fee_tiers_bps
    fee_keys = [rebate_fee_key(f) for f in fee_tiers]

    grouped: dict[float, list[MMQueueRebatePoint]] = {}
    for fr in frontiers:
        for pt in fr.points:
            grouped.setdefault(pt.queue_position_scale, []).append(pt)

    agg_points: list[MMQueueRebatePoint] = []
    for qs in ref.queue_scales:
        pts = grouped[qs]
        fills_total = sum(p.fills_total for p in pts)
        turnover = sum(p.turnover_notional for p in pts)
        mk_cnt = sum(p.markout_count for p in pts)
        gross_sp = (
            sum(p.gross_spread_captured_bps * p.turnover_notional for p in pts) / turnover
            if turnover > 0.0
            else 0.0
        )
        mk_weights = [
            (p.turnover_notional * (p.markout_count / p.fills_total)) if p.fills_total > 0 else 0.0
            for p in pts
        ]
        mw_sum = sum(mk_weights)
        adv_sel = (
            sum(w * p.adverse_selection_bps for w, p in zip(mk_weights, pts, strict=True)) / mw_sum
            if mw_sum > 0.0
            else 0.0
        )
        real_sp = (
            sum(w * p.realized_spread_bps for w, p in zip(mk_weights, pts, strict=True)) / mw_sum
            if mw_sum > 0.0
            else 0.0
        )
        pnl_usd_map: dict[str, float] = {}
        pnl_bps_map: dict[str, float] = {}
        for fkey in fee_keys:
            tot_u = sum(p.net_pnl_usd_by_fee.get(fkey, 0.0) for p in pts)
            pnl_usd_map[fkey] = tot_u
            pnl_bps_map[fkey] = (tot_u / turnover * 10_000.0) if turnover > 0.0 else 0.0

        # Exact turnover-weighted zero-fee PnL bps = breakeven maker fee
        zero_key = rebate_fee_key(0.0)
        if zero_key in pnl_bps_map:
            be_fee = pnl_bps_map[zero_key]
        else:
            be_fee = (
                sum(p.breakeven_maker_fee_bps * p.turnover_notional for p in pts) / turnover
                if turnover > 0.0
                else 0.0
            )

        agg_points.append(
            MMQueueRebatePoint(
                queue_position_scale=qs,
                latency_ms=ref.latency_ms,
                fills_total=fills_total,
                turnover_notional=turnover,
                gross_spread_captured_bps=gross_sp,
                adverse_selection_bps=adv_sel,
                realized_spread_bps=real_sp,
                markout_count=mk_cnt,
                net_pnl_usd_by_fee=pnl_usd_map,
                net_pnl_bps_by_fee=pnl_bps_map,
                breakeven_maker_fee_bps=be_fee,
            )
        )

    return MMQueueRebateFrontierResult(
        queue_scales=ref.queue_scales,
        maker_fee_tiers_bps=fee_tiers,
        latency_ms=ref.latency_ms,
        markout_horizon_ms=ref.markout_horizon_ms,
        points=agg_points,
        elapsed_seconds=sum(fr.elapsed_seconds for fr in frontiers),
    )
