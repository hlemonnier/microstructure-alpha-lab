from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from lob_forge.market_maker import (
    EVENT_ALPHA_FEATURE_NAMES,
    AlphaSignalStream,
    MarketMakerConfig,
    MarketMakerResult,
    RawTickStream,
    _estimate_breakeven_latency,
    aggregate_market_maker_sessions,
    aggregate_mm_latency_pareto_sweeps,
    aggregate_mm_queue_rebate_frontiers,
    build_event_driven_alpha_stream,
    compare_mm_strategies,
    fit_event_driven_alpha_weights,
    predict_event_driven_alpha,
    prepare_tick_stream,
    reprice_with_maker_fee,
    run_mm_latency_pareto_sweep,
    run_mm_queue_rebate_frontier,
    simulate_market_maker,
)


def _make_stream(
    quotes: list[tuple[int, float, float, float, float]],
    trades: list[tuple[int, float, float, bool]] | None = None,
) -> RawTickStream:
    q_ts = np.array([q[0] for q in quotes], dtype=np.int64)
    bid = np.array([q[1] for q in quotes], dtype=np.float64)
    ask = np.array([q[2] for q in quotes], dtype=np.float64)
    bid_qty = np.array([q[3] for q in quotes], dtype=np.float64)
    ask_qty = np.array([q[4] for q in quotes], dtype=np.float64)
    if trades:
        t_ts = np.array([t[0] for t in trades], dtype=np.int64)
        t_px = np.array([t[1] for t in trades], dtype=np.float64)
        t_qty = np.array([t[2] for t in trades], dtype=np.float64)
        t_sell = np.array([t[3] for t in trades], dtype=np.bool_)
    else:
        t_ts = np.empty(0, dtype=np.int64)
        t_px = np.empty(0, dtype=np.float64)
        t_qty = np.empty(0, dtype=np.float64)
        t_sell = np.empty(0, dtype=np.bool_)
    return RawTickStream(
        quote_ts_ms=q_ts,
        bid=bid,
        ask=ask,
        bid_qty=bid_qty,
        ask_qty=ask_qty,
        trade_ts_ms=t_ts,
        trade_price=t_px,
        trade_qty=t_qty,
        trade_is_sell=t_sell,
    )


def test_zero_same_timestamp_self_fill_even_at_zero_latency() -> None:
    stream = _make_stream(
        quotes=[
            (1000, 100.0, 100.2, 0.0, 0.0),
            (1100, 100.0, 100.2, 0.0, 0.0),
        ],
        trades=[
            # Same timestamp as quote placement -> MUST NOT fill!
            (1000, 100.0, 50.0, True),
            (1000, 100.2, 50.0, False),
        ],
    )
    cfg = MarketMakerConfig(
        strategy="naive_mm",
        quote_notional=100.0,
        max_inventory_notional=1000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=0,
        cancel_latency_ms=0,
        quote_refresh_ms=0,
    )
    res = simulate_market_maker(stream, cfg)
    assert res.fills_total == 0
    assert res.quotes_activated == 2


def test_post_only_rejects_crossing_quote_on_arrival() -> None:
    # At t=0: bid=100.0, ask=100.2. Naive MM submits bid@100.0 and ask@100.2 with order_latency_ms=50.
    # At t=50: market jumps down to bid=99.6, ask=99.8 -> arriving bid@100.0 crosses ask=99.8 and MUST be rejected!
    stream = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 1.0, 1.0),
            (50, 99.6, 99.8, 1.0, 1.0),
            (100, 99.6, 99.8, 1.0, 1.0),
        ],
        trades=[],
    )
    cfg = MarketMakerConfig(
        strategy="naive_mm",
        quote_notional=100.0,
        max_inventory_notional=1000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=50,
        cancel_latency_ms=0,
        quote_refresh_ms=500,
    )
    res = simulate_market_maker(stream, cfg)
    assert res.post_only_rejections >= 1
    assert res.fills_total == 0


def test_fifo_back_of_queue_depletion_and_queue_position_scale() -> None:
    # Bid displayed depth = 10.0 at price 100.0.
    # A sell trade of 7.0 hits 100.0:
    # - queue_position_scale=1.0 (queue_ahead=10.0) -> 0 fill (only 7.0 depleted!)
    # - queue_position_scale=0.5 (queue_ahead=5.0)  -> fills 1.0 (quote qty = 100/100 = 1.0)!
    stream = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 10.0, 10.0),
            (100, 100.0, 100.2, 3.0, 10.0),
            (1000, 100.0, 100.2, 3.0, 10.0),
        ],
        trades=[(100, 100.0, 7.0, True)],
    )
    base = dict(
        strategy="naive_mm",
        quote_notional=100.0,
        max_inventory_notional=1000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=0,
        cancel_latency_ms=0,
        quote_refresh_ms=500,
    )
    back = simulate_market_maker(stream, MarketMakerConfig(queue_position_scale=1.0, **base))  # type: ignore[arg-type]
    mid = simulate_market_maker(stream, MarketMakerConfig(queue_position_scale=0.5, **base))  # type: ignore[arg-type]
    assert back.fills_total == 0
    assert mid.bid_fills == 1
    assert mid.final_inventory_qty == pytest.approx(1.0)


def test_book_size_cancellation_queue_evolution_and_no_trade_double_count() -> None:
    # At t=0: bid_qty=10.0, queue_ahead=10.0.
    # At t=100: bid_qty drops to 2.0 (80% canceled with zero trades).
    # At t=200: sell trade of 3.0 hits 100.0:
    # - cancel_ahead_fraction=1.0 -> queue_ahead=2.0 -> fills 1.0
    # - cancel_ahead_fraction=0.5 -> queue_ahead=6.0 -> fills 0.0
    stream = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 10.0, 10.0),
            (100, 100.0, 100.2, 2.0, 10.0),
            (200, 100.0, 100.2, 2.0, 10.0),
        ],
        trades=[(200, 100.0, 3.0, True)],
    )
    base_cfg = MarketMakerConfig(
        strategy="naive_mm",
        quote_notional=100.0,
        max_inventory_notional=1000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=0,
        cancel_latency_ms=0,
        queue_position_scale=1.0,
        cancel_ahead_fraction=1.0,
    )
    pro_rata = simulate_market_maker(stream, base_cfg)
    conservative = simulate_market_maker(
        stream,
        MarketMakerConfig(
            strategy="naive_mm",
            quote_notional=100.0,
            max_inventory_notional=1000.0,
            tick_size=0.1,
            lot_size=0.01,
            order_latency_ms=0,
            cancel_latency_ms=0,
            queue_position_scale=1.0,
            cancel_ahead_fraction=0.5,
        ),
    )
    assert pro_rata.bid_fills == 1
    assert conservative.bid_fills == 0

    # Verify trade volume is NOT double-counted as cancellations when quote drops by exact trade size.
    stream_exact_trade = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 10.0, 10.0),
            # Trade of 4.0 at t=100 reduces bid_qty from 10.0 to 6.0 (0 cancellations!).
            (100, 100.0, 100.2, 6.0, 10.0),
            # Second trade of 5.0 at t=200 -> total trade 9.0 < 10.0 -> MUST NOT fill!
            (200, 100.0, 100.2, 1.0, 10.0),
        ],
        trades=[
            (100, 100.0, 4.0, True),
            (200, 100.0, 5.0, True),
        ],
    )
    no_double = simulate_market_maker(stream_exact_trade, base_cfg)
    assert no_double.fills_total == 0


def test_trade_through_and_opposite_touch_cross_fill_guarantees() -> None:
    stream_tt = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 500.0, 500.0),
            (100, 99.8, 100.1, 500.0, 500.0),
        ],
        # Trade strictly below our bid=100.0 -> guaranteed full fill despite queue_ahead=500!
        trades=[(100, 99.9, 0.01, True)],
    )
    cfg = MarketMakerConfig(
        strategy="naive_mm",
        quote_notional=100.0,
        max_inventory_notional=1000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=0,
        cancel_latency_ms=0,
    )
    res_tt = simulate_market_maker(stream_tt, cfg)
    assert res_tt.bid_fills == 1
    assert res_tt.final_inventory_qty == pytest.approx(1.0)

    # Opposite touch crossing (ask <= our bid) with zero trade also fills completely.
    stream_cross = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 500.0, 500.0),
            (100, 99.8, 100.0, 500.0, 500.0),
        ],
        trades=[],
    )
    res_cross = simulate_market_maker(stream_cross, cfg)
    assert res_cross.bid_fills == 1
    assert res_cross.final_inventory_qty == pytest.approx(1.0)


@pytest.mark.parametrize("first_tick", [290_000, 415_000, 600_000, 700_000])
def test_small_trades_at_bitcoin_prices_wait_behind_the_queue(first_tick: int) -> None:
    # Prices are read like those of the archives ("29000.1"). An order price that is one float away from
    # them makes a trade at our price look like a trade through it, which fills us ahead of the queue.
    cfg = MarketMakerConfig(
        strategy="naive_mm",
        quote_notional=100.0,
        max_inventory_notional=1_000.0,
        tick_size=0.1,
        lot_size=0.001,
        order_latency_ms=0,
        cancel_latency_ms=0,
    )
    for tick in range(first_tick, first_tick + 40):
        below, bid, ask, above = (float(f"{t // 10}.{t % 10}") for t in range(tick - 1, tick + 3))
        quotes = [(ts, bid, ask, 100.0, 100.0) for ts in (0, 100, 200)]

        def _fills(price: float, is_sell: bool, quotes: list[tuple[int, float, float, float, float]] = quotes) -> tuple[int, int]:
            res = simulate_market_maker(_make_stream(quotes, [(100, price, 0.001, is_sell)]), cfg)
            assert res.post_only_rejections == 0
            return res.bid_fills, res.ask_fills

        assert (_fills(bid, True), _fills(ask, False)) == ((0, 0), (0, 0)), bid
        assert (_fills(below, True), _fills(above, False)) == ((1, 0), (0, 1)), bid


def test_cancel_latency_allows_adverse_pickoff_during_flight_window() -> None:
    # Resting ask at 100.2 placed at t=0 (queue=0 for clarity).
    # At t=100: causal bullish alpha=+5.0 bps triggers urgent ask cancel!
    # At t=120: toxic buyer lifts ask=100.2, price jumps to 101.0 by t=200.
    # - cancel_latency_ms=50 (arrives at 150) -> PICKED OFF at 120! fills_during_cancel_flight == 1.
    # - cancel_latency_ms=10 (arrives at 110) -> PROTECTED! fills_total == 0.
    stream = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 0.0, 0.0),
            (100, 100.0, 100.2, 0.0, 0.0),
            (120, 100.0, 100.2, 0.0, 0.0),
            (200, 100.9, 101.1, 1.0, 1.0),
            (2000, 100.9, 101.1, 1.0, 1.0),
        ],
        trades=[(120, 100.2, 5.0, False)],
    )
    signals = AlphaSignalStream(
        signal_ts_ms=np.array([100], dtype=np.int64),
        alpha_bps=np.array([5.0], dtype=np.float64),
    )

    slow_cxl = simulate_market_maker(
        stream,
        MarketMakerConfig(
            strategy="alpha_skew_mm",
            quote_notional=100.0,
            max_inventory_notional=1000.0,
            tick_size=0.1,
            lot_size=0.01,
            order_latency_ms=0,
            cancel_latency_ms=50,
            alpha_cancel_threshold_bps=1.0,
            markout_horizons_ms=(100, 1000),
        ),
        signals=signals,
        return_fills=True,
    )
    assert slow_cxl.ask_fills == 1
    assert slow_cxl.adverse_cancels_sent >= 1
    assert slow_cxl.fills_during_cancel_flight == 1
    assert slow_cxl.adverse_selection_bps[1000] > 50.0  # Price jumped +0.9 against our short!
    assert slow_cxl.fill_records is not None
    assert bool(slow_cxl.fill_records.fill_during_cancel_flight[0])

    fast_cxl = simulate_market_maker(
        stream,
        MarketMakerConfig(
            strategy="alpha_skew_mm",
            quote_notional=100.0,
            max_inventory_notional=1000.0,
            tick_size=0.1,
            lot_size=0.01,
            order_latency_ms=0,
            cancel_latency_ms=10,
            alpha_cancel_threshold_bps=1.0,
            markout_horizons_ms=(100, 1000),
        ),
        signals=signals,
    )
    assert fast_cxl.fills_total == 0
    assert fast_cxl.adverse_cancels_sent >= 1
    assert fast_cxl.fills_during_cancel_flight == 0


def test_exact_microstructure_accounting_markout_identities_and_fee_repricing() -> None:
    # Deterministic two-fill round trip + open ending inventory to verify EVERY accounting identity.
    stream = _make_stream(
        quotes=[
            (0, 99.9, 100.1, 0.0, 0.0),
            (100, 99.9, 100.1, 0.0, 0.0),
            (200, 100.1, 100.3, 0.0, 0.0),
            (500, 100.2, 100.4, 0.0, 0.0),
            (1000, 100.0, 100.2, 0.0, 0.0),
            (2000, 100.4, 100.6, 0.0, 0.0),
            (5000, 100.3, 100.5, 0.0, 0.0),
        ],
        trades=[
            (100, 99.9, 2.0, True),   # Bid fill @ 99.9 (mid=100.0, half-spread=+10bps)
            (500, 100.4, 1.0, False),  # Ask fill @ 100.4 (mid=100.3)
            (1000, 100.0, 2.0, True),  # Bid fill @ 100.0 (mid=100.1)
        ],
    )
    cfg = MarketMakerConfig(
        strategy="naive_mm",
        quote_notional=100.0,
        max_inventory_notional=1000.0,
        tick_size=0.1,
        lot_size=0.01,
        maker_fee_bps=-0.2,  # VIP maker rebate!
        taker_fee_bps=2.0,
        order_latency_ms=0,
        cancel_latency_ms=0,
        quote_refresh_ms=0,
        markout_horizons_ms=(100, 500, 1000, 5000),
        flatten_at_end=True,
    )
    res = simulate_market_maker(stream, cfg, return_fills=True)
    assert res.fills_total >= 2
    assert res.total_fees_usd < 0.0  # Rebate pays us!

    # Exact PnL decomposition identities
    assert res.spread_pnl_usd + res.inventory_pnl_usd == pytest.approx(res.gross_mtm_pnl_usd, abs=1e-9)
    assert res.gross_mtm_pnl_usd - res.total_fees_usd == pytest.approx(res.net_mtm_pnl_usd, abs=1e-9)
    assert res.net_mtm_pnl_usd - res.flatten_cost_usd == pytest.approx(res.net_flattened_pnl_usd, abs=1e-9)
    assert sum(res.daily_pnl.values()) == pytest.approx(res.net_flattened_pnl_usd, abs=1e-9)
    assert res.gross_spread_captured_bps == pytest.approx(res.spread_pnl_usd / res.turnover_notional * 1e4, abs=1e-9)

    # Exact markout identity on full-valid horizon (h=1000 covers all fills since last trade is at 1000 and end is 5000)
    assert res.markout_counts[1000] == res.fills_total
    assert res.realized_spread_bps[1000] == pytest.approx(
        res.gross_spread_captured_bps - res.adverse_selection_bps[1000], abs=1e-6
    )
    assert res.net_realized_spread_bps[1000] == pytest.approx(
        res.realized_spread_bps[1000] - cfg.maker_fee_bps, abs=1e-9
    )

    # Repricing to +1.0 bps maker fee MUST match full re-simulation identically!
    repriced = reprice_with_maker_fee(res, 1.0)
    resim = simulate_market_maker(
        stream,
        MarketMakerConfig(
            strategy="naive_mm",
            quote_notional=100.0,
            max_inventory_notional=1000.0,
            tick_size=0.1,
            lot_size=0.01,
            maker_fee_bps=1.0,
            taker_fee_bps=2.0,
            order_latency_ms=0,
            cancel_latency_ms=0,
            quote_refresh_ms=0,
            markout_horizons_ms=(100, 500, 1000, 5000),
            flatten_at_end=True,
        ),
    )
    assert repriced.total_fees_usd == pytest.approx(resim.total_fees_usd, abs=1e-9)
    assert repriced.net_mtm_pnl_usd == pytest.approx(resim.net_mtm_pnl_usd, abs=1e-9)
    assert repriced.net_flattened_pnl_usd == pytest.approx(resim.net_flattened_pnl_usd, abs=1e-9)
    assert repriced.net_realized_spread_bps == pytest.approx(resim.net_realized_spread_bps, abs=1e-9)
    assert repriced.daily_pnl == pytest.approx(resim.daily_pnl, abs=1e-9)


def _generate_toxic_flow_synthetic_stream(
    n_steps: int = 1200,
    seed: int = 7,
    start_ts_ms: int = 1_711_000_000_000,
) -> tuple[RawTickStream, AlphaSignalStream]:
    """Synthetic microstructure stream with benign noise flow + periodic informed toxic sweeps."""
    rng = np.random.default_rng(seed)
    q_ts: list[int] = []
    bid: list[float] = []
    ask: list[float] = []
    bq: list[float] = []
    aq: list[float] = []

    t_ts: list[int] = []
    t_px: list[float] = []
    t_qty: list[float] = []
    t_sell: list[bool] = []

    s_ts: list[int] = []
    s_alpha: list[float] = []

    mid = 1000.0
    half_spread = 0.2  # 4 bps full spread (tick=0.1)
    ts = start_ts_ms
    for i in range(n_steps):
        ts += 200
        # Every 10 steps, generate a permanent informed directional shock preceded by a causal alpha signal 60ms earlier.
        is_toxic = i % 10 == 5
        shock_dir = 1 if rng.random() < 0.5 else -1

        if is_toxic:
            # Causal signal arrives at ts - 60ms predicting a permanent +15/-15 bps shock.
            s_ts.append(ts - 60)
            s_alpha.append(15.0 * shock_dir)
            # Pre-shock quote
            b_px = round((mid - half_spread) * 10) / 10
            a_px = round((mid + half_spread) * 10) / 10
            q_ts.append(ts - 50)
            bid.append(b_px)
            ask.append(a_px)
            bq.append(1.0)
            aq.append(1.0)
            # Toxic sweep hits the vulnerable side at ts
            if shock_dir == 1:
                t_ts.append(ts)
                t_px.append(a_px)
                t_qty.append(3.0)
                t_sell.append(False)
            else:
                t_ts.append(ts)
                t_px.append(b_px)
                t_qty.append(3.0)
                t_sell.append(True)
            # Permanent informed price impact 40ms later
            mid += 1.5 * shock_dir
            b_new = round((mid - half_spread) * 10) / 10
            a_new = round((mid + half_spread) * 10) / 10
            q_ts.append(ts + 40)
            bid.append(b_new)
            ask.append(a_new)
            bq.append(1.0)
            aq.append(1.0)
        else:
            s_ts.append(ts - 60)
            s_alpha.append(0.0)
            b_px = round((mid - half_spread) * 10) / 10
            a_px = round((mid + half_spread) * 10) / 10
            # Include repeated same-price size updates to exercise quote coalescing
            q_ts.append(ts - 40)
            bid.append(b_px)
            ask.append(a_px)
            bq.append(2.0)
            aq.append(2.0)
            q_ts.append(ts - 20)
            bid.append(b_px)
            ask.append(a_px)
            bq.append(1.5)
            aq.append(1.5)
            # Benign two-sided noise trade
            if rng.random() < 0.6:
                is_sell = bool(rng.random() < 0.5)
                t_ts.append(ts)
                t_px.append(b_px if is_sell else a_px)
                t_qty.append(2.5)
                t_sell.append(is_sell)
            q_ts.append(ts + 10)
            bid.append(b_px)
            ask.append(a_px)
            bq.append(2.0)
            aq.append(2.0)

    stream = RawTickStream(
        quote_ts_ms=np.asarray(q_ts, dtype=np.int64),
        bid=np.asarray(bid, dtype=np.float64),
        ask=np.asarray(ask, dtype=np.float64),
        bid_qty=np.asarray(bq, dtype=np.float64),
        ask_qty=np.asarray(aq, dtype=np.float64),
        trade_ts_ms=np.asarray(t_ts, dtype=np.int64),
        trade_price=np.asarray(t_px, dtype=np.float64),
        trade_qty=np.asarray(t_qty, dtype=np.float64),
        trade_is_sell=np.asarray(t_sell, dtype=np.bool_),
    )
    signals = AlphaSignalStream(
        signal_ts_ms=np.asarray(s_ts, dtype=np.int64),
        alpha_bps=np.asarray(s_alpha, dtype=np.float64),
    )
    return stream, signals


def test_ab_strategy_attribution_alpha_skew_reduces_adverse_selection() -> None:
    stream, signals = _generate_toxic_flow_synthetic_stream(n_steps=600)
    base_cfg = MarketMakerConfig(
        quote_notional=1_000.0,
        max_inventory_notional=5_000.0,
        tick_size=0.1,
        lot_size=0.01,
        maker_fee_bps=0.0,
        order_latency_ms=10,
        cancel_latency_ms=20,  # Faster than 60ms warning -> cancels before toxic sweep!
        queue_position_scale=1.0,
        cancel_ahead_fraction=0.5,
        quote_refresh_ms=50,
        inventory_skew_bps=3.0,
        alpha_skew_weight=1.0,
        alpha_cancel_threshold_bps=2.0,
        markout_horizons_ms=(100, 500, 1000, 5000),
    )
    results = compare_mm_strategies(stream, signals, base_config=base_cfg)
    naive = results["naive_mm"]
    inv = results["inventory_mm"]
    alpha = results["alpha_skew_mm"]

    assert naive.fills_total > 20
    assert inv.fills_total > 20
    assert alpha.fills_total > 20
    # Alpha skew genuinely sends adverse cancels and strictly cuts adverse selection!
    assert alpha.adverse_cancels_sent > 20
    assert alpha.adverse_selection_bps[1000] < naive.adverse_selection_bps[1000]
    assert alpha.realized_spread_bps[1000] > naive.realized_spread_bps[1000]
    assert alpha.net_flattened_pnl_usd > naive.net_flattened_pnl_usd
    assert inv.mean_abs_inventory_notional <= naive.mean_abs_inventory_notional + 1e-6
    assert inv.peak_abs_inventory_notional <= base_cfg.max_inventory_notional * 1.02
    assert alpha.peak_abs_inventory_notional <= base_cfg.max_inventory_notional * 1.02
    # JSON-serializable summary
    payload = alpha.to_dict()
    assert payload["strategy"] == "alpha_skew_mm"
    assert "1000" in payload["adverse_selection_bps"]


@pytest.mark.parametrize("strategy", ["naive_mm", "inventory_mm", "alpha_skew_mm"])
@pytest.mark.parametrize(
    ("order_lat", "cancel_lat", "refresh_ms", "cancel_frac"),
    [
        (0, 0, 50, 0.5),
        (25, 25, 250, 0.5),
        (25, 25, 250, 1.0),
        (10, 40, 100, 0.0),
    ],
)
def test_lossless_quote_coalescing_matches_uncoalesced_replay(
    strategy: str,
    order_lat: int,
    cancel_lat: int,
    refresh_ms: int,
    cancel_frac: float,
) -> None:
    # Build a dense multi-thousand-quote stream with long same-price size-update runs
    # and duplicate-timestamp quotes to stress internal timer wakeups and gap decay.
    rng = np.random.default_rng(99)
    n_q = 4_000
    ts_steps = rng.choice([0, 1, 2, 5, 10], size=n_q, p=[0.15, 0.35, 0.25, 0.15, 0.10])
    q_ts = 1_711_000_000_000 + np.cumsum(ts_steps).astype(np.int64)
    p_steps = np.zeros(n_q, dtype=np.float64)
    p_steps[::40] = rng.choice([-0.1, 0.0, 0.1], size=n_q // 40)
    bid = np.round(1000.0 + np.cumsum(p_steps), 1)
    ask = np.round(bid + 0.1, 1)
    bq = rng.uniform(0.2, 5.0, size=n_q)
    aq = rng.uniform(0.2, 5.0, size=n_q)

    t_idx = np.sort(rng.integers(5, n_q - 5, size=250))
    t_ts = q_ts[t_idx]
    t_sell = rng.random(len(t_idx)) < 0.5
    t_px = np.where(t_sell, bid[t_idx], ask[t_idx])
    t_qty = rng.uniform(0.5, 4.0, size=len(t_idx))

    s_ts = np.arange(int(q_ts[0]) + 500, int(q_ts[-1]), 500, dtype=np.int64)
    signals = AlphaSignalStream(signal_ts_ms=s_ts, alpha_bps=rng.normal(0.0, 1.5, size=len(s_ts)))
    stream = RawTickStream(
        quote_ts_ms=q_ts,
        bid=bid,
        ask=ask,
        bid_qty=bq,
        ask_qty=aq,
        trade_ts_ms=t_ts,
        trade_price=t_px,
        trade_qty=t_qty,
        trade_is_sell=t_sell,
    )

    cfg_coal = MarketMakerConfig(
        strategy=strategy,
        quote_notional=1_000.0,
        max_inventory_notional=5_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=order_lat,
        cancel_latency_ms=cancel_lat,
        quote_refresh_ms=refresh_ms,
        cancel_ahead_fraction=cancel_frac,
        coalesce_same_price=True,
    )
    cfg_raw = MarketMakerConfig(
        strategy=strategy,
        quote_notional=1_000.0,
        max_inventory_notional=5_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=order_lat,
        cancel_latency_ms=cancel_lat,
        quote_refresh_ms=refresh_ms,
        cancel_ahead_fraction=cancel_frac,
        coalesce_same_price=False,
    )
    r_coal = simulate_market_maker(stream, cfg_coal, signals=signals)
    r_raw = simulate_market_maker(stream, cfg_raw, signals=signals)
    assert r_coal.fills_total == r_raw.fills_total
    assert r_coal.quotes_submitted == r_raw.quotes_submitted
    assert r_coal.quotes_activated == r_raw.quotes_activated
    assert r_coal.cancels_sent == r_raw.cancels_sent
    assert r_coal.fills_during_cancel_flight == r_raw.fills_during_cancel_flight
    assert r_coal.turnover_notional == pytest.approx(r_raw.turnover_notional, abs=1e-9)
    assert r_coal.net_flattened_pnl_usd == pytest.approx(r_raw.net_flattened_pnl_usd, abs=1e-9)
    assert r_coal.adverse_selection_bps[1000] == pytest.approx(r_raw.adverse_selection_bps[1000], abs=1e-9)


def test_multi_day_session_aggregation_and_duck_typed_constructors() -> None:
    day_ms = 86_400_000
    s1, sig1 = _generate_toxic_flow_synthetic_stream(n_steps=150, seed=1, start_ts_ms=1_711_000_000_000)
    s2, sig2 = _generate_toxic_flow_synthetic_stream(n_steps=150, seed=2, start_ts_ms=1_711_000_000_000 + day_ms)
    s3, sig3 = _generate_toxic_flow_synthetic_stream(n_steps=150, seed=3, start_ts_ms=1_711_000_000_000 + 2 * day_ms)

    # Test RawTickStream.from_raw_dict & AlphaSignalStream.from_tuple adapters
    s1_from_dict = RawTickStream.from_raw_dict(
        {
            "ts": s1.quote_ts_ms,
            "bid": s1.bid,
            "ask": s1.ask,
            "bid_qty": s1.bid_qty,
            "ask_qty": s1.ask_qty,
            "trade_ts": s1.trade_ts_ms,
            "trade_price": s1.trade_price,
            "trade_qty": s1.trade_qty,
            "trade_is_sell": s1.trade_is_sell,
        }
    )
    sig1_from_tuple = AlphaSignalStream.from_tuple((sig1.signal_ts_ms, sig1.alpha_bps, None))

    cfg = MarketMakerConfig(strategy="alpha_skew_mm", quote_notional=1000.0, tick_size=0.1, lot_size=0.01)
    r1 = simulate_market_maker(s1_from_dict, cfg, signals=sig1_from_tuple)
    r2 = simulate_market_maker(s2, cfg, signals=sig2)
    r3 = simulate_market_maker(s3, cfg, signals=sig3)
    combined = aggregate_market_maker_sessions([r1, r2, r3])

    assert combined.fills_total == r1.fills_total + r2.fills_total + r3.fills_total
    assert combined.turnover_notional == pytest.approx(r1.turnover_notional + r2.turnover_notional + r3.turnover_notional)
    assert combined.net_flattened_pnl_usd == pytest.approx(
        r1.net_flattened_pnl_usd + r2.net_flattened_pnl_usd + r3.net_flattened_pnl_usd
    )
    assert len(combined.daily_pnl) == 3
    assert combined.daily_sharpe != 0.0


def test_market_maker_throughput_on_large_coalesced_stream() -> None:
    # 200,000 raw quotes (mostly size updates at unchanged BBO) + 20,000 trades must run well under 1s.
    rng = np.random.default_rng(123)
    n_q = 200_000
    n_t = 20_000
    q_ts = np.arange(n_q, dtype=np.int64) * 5
    # Price steps every ~100 quotes
    steps = np.zeros(n_q, dtype=np.float64)
    steps[::100] = rng.choice([-0.1, 0.0, 0.1], size=n_q // 100)
    bid = np.round(50_000.0 + np.cumsum(steps), 1)
    ask = np.round(bid + 0.1, 1)
    bq = rng.uniform(0.5, 5.0, size=n_q)
    aq = rng.uniform(0.5, 5.0, size=n_q)

    t_idx = np.sort(rng.integers(10, n_q - 10, size=n_t))
    t_ts = q_ts[t_idx]
    t_sell = rng.random(n_t) < 0.5
    t_px = np.where(t_sell, bid[t_idx], ask[t_idx])
    t_qty = rng.uniform(0.05, 1.5, size=n_t)

    stream = RawTickStream(
        quote_ts_ms=q_ts,
        bid=bid,
        ask=ask,
        bid_qty=bq,
        ask_qty=aq,
        trade_ts_ms=t_ts,
        trade_price=t_px,
        trade_qty=t_qty,
        trade_is_sell=t_sell,
    )
    prep = prepare_tick_stream(stream, coalesce_same_price=True)
    assert len(prep.quote_ts_ms) < n_q
    res = simulate_market_maker(
        prep,
        MarketMakerConfig(strategy="inventory_mm", quote_notional=1000.0, tick_size=0.1, lot_size=0.001),
    )
    assert res.fills_total > 0
    assert res.elapsed_seconds < 2.0


def _generate_predictive_microstructure_stream(
    n_steps: int = 800,
    seed: int = 17,
    start_ts_ms: int = 1_711_000_000_000,
) -> RawTickStream:
    """Synthetic raw tick stream where causal OFI/imbalance/trade flow predicts forward mid returns."""
    rng = np.random.default_rng(seed)
    q_ts: list[int] = []
    bid: list[float] = []
    ask: list[float] = []
    bq: list[float] = []
    aq: list[float] = []
    t_ts: list[int] = []
    t_px: list[float] = []
    t_qty: list[float] = []
    t_sell: list[bool] = []

    mid = 1000.0
    ts = start_ts_ms
    pending_drift = 0.0
    for i in range(n_steps):
        ts += int(rng.choice([20, 40, 80, 150]))
        # Apply lagged drift from previous step's informed order flow.
        mid = max(100.0, mid + pending_drift + float(rng.normal(0.0, 0.05)))
        b_px = round((mid - 0.1) * 10.0) / 10.0
        a_px = round((mid + 0.1) * 10.0) / 10.0

        # Generate informed buy/sell imbalance pressure that predicts the next move.
        signal_dir = 1.0 if (i % 7 < 3) else (-1.0 if (i % 7 < 6) else 0.0)
        if rng.random() < 0.25:
            signal_dir = -signal_dir
        b_size = float(max(0.2, 2.0 + 1.5 * signal_dir + rng.uniform(0.0, 0.5)))
        a_size = float(max(0.2, 2.0 - 1.5 * signal_dir + rng.uniform(0.0, 0.5)))
        q_ts.append(ts)
        bid.append(b_px)
        ask.append(a_px)
        bq.append(b_size)
        aq.append(a_size)

        if rng.random() < 0.65:
            is_sell = signal_dir < 0.0 if signal_dir != 0.0 else bool(rng.random() < 0.5)
            t_ts.append(ts + 5)
            t_px.append(b_px if is_sell else a_px)
            t_qty.append(float(rng.uniform(0.3, 2.5)))
            t_sell.append(is_sell)

        pending_drift = 0.25 * signal_dir

    return RawTickStream(
        quote_ts_ms=np.asarray(q_ts, dtype=np.int64),
        bid=np.asarray(bid, dtype=np.float64),
        ask=np.asarray(ask, dtype=np.float64),
        bid_qty=np.asarray(bq, dtype=np.float64),
        ask_qty=np.asarray(aq, dtype=np.float64),
        trade_ts_ms=np.asarray(t_ts, dtype=np.int64),
        trade_price=np.asarray(t_px, dtype=np.float64),
        trade_qty=np.asarray(t_qty, dtype=np.float64),
        trade_is_sell=np.asarray(t_sell, dtype=np.bool_),
    )


def test_event_driven_alpha_strict_prefix_causality_under_future_mutation() -> None:
    base_stream = _generate_predictive_microstructure_stream(n_steps=600, seed=41)
    train_stream = _generate_predictive_microstructure_stream(
        n_steps=400, seed=40, start_ts_ms=1_710_900_000_000
    )
    fitted = fit_event_driven_alpha_weights(
        train_stream,
        horizon_ms=500,
        latency_ms=25,
        ridge_alpha=10.0,
        min_interval_ms=50,
        trade_burst_notional=1_500.0,
        trade_burst_count=5,
        quote_burst_count=20,
    )

    # Choose cutoff timestamp T in the middle of the stream and wildly mutate all quotes/trades at t >= T.
    cutoff_ts = int(base_stream.quote_ts_ms[len(base_stream.quote_ts_ms) // 2])
    q_mut = base_stream.quote_ts_ms >= cutoff_ts
    t_mut = base_stream.trade_ts_ms >= cutoff_ts
    assert bool(np.any(q_mut)) and bool(np.any(t_mut))

    mut_bid = base_stream.bid.copy()
    mut_ask = base_stream.ask.copy()
    mut_bq = base_stream.bid_qty.copy()
    mut_aq = base_stream.ask_qty.copy()
    mut_bid[q_mut] *= 2.5
    mut_ask[q_mut] = mut_bid[q_mut] + 5.0
    mut_bq[q_mut] = 999.0
    mut_aq[q_mut] = 0.01

    mut_tpx = base_stream.trade_price.copy()
    mut_tqty = base_stream.trade_qty.copy()
    mut_tsell = base_stream.trade_is_sell.copy()
    mut_tpx[t_mut] *= 2.5
    mut_tqty[t_mut] = 500.0
    mut_tsell[t_mut] = ~mut_tsell[t_mut]

    mut_stream = RawTickStream(
        quote_ts_ms=base_stream.quote_ts_ms.copy(),
        bid=mut_bid,
        ask=mut_ask,
        bid_qty=mut_bq,
        ask_qty=mut_aq,
        trade_ts_ms=base_stream.trade_ts_ms.copy(),
        trade_price=mut_tpx,
        trade_qty=mut_tqty,
        trade_is_sell=mut_tsell,
    )

    custom_vec = np.linspace(0.1, 0.8, len(EVENT_ALPHA_FEATURE_NAMES), dtype=np.float64)
    pairs = [
        (
            build_event_driven_alpha_stream(
                base_stream, min_interval_ms=50, trade_burst_notional=1_500.0, trade_burst_count=5, quote_burst_count=20
            ),
            build_event_driven_alpha_stream(
                mut_stream, min_interval_ms=50, trade_burst_notional=1_500.0, trade_burst_count=5, quote_burst_count=20
            ),
        ),
        (
            predict_event_driven_alpha(base_stream, fitted),
            predict_event_driven_alpha(mut_stream, fitted),
        ),
        (
            build_event_driven_alpha_stream(
                base_stream, custom_vec, min_interval_ms=50, trade_burst_notional=1_500.0
            ),
            build_event_driven_alpha_stream(
                mut_stream, custom_vec, min_interval_ms=50, trade_burst_notional=1_500.0
            ),
        ),
    ]
    for sig_base, sig_mut in pairs:
        m_base = sig_base.signal_ts_ms <= cutoff_ts
        m_mut = sig_mut.signal_ts_ms <= cutoff_ts
        assert int(np.sum(m_base)) > 20
        assert np.array_equal(sig_base.signal_ts_ms[m_base], sig_mut.signal_ts_ms[m_mut])
        assert np.array_equal(sig_base.alpha_bps[m_base], sig_mut.alpha_bps[m_mut])
        assert sig_base.vol_bps is not None and sig_mut.vol_bps is not None
        assert np.array_equal(sig_base.vol_bps[m_base], sig_mut.vol_bps[m_mut])

    # Verify downstream MM fills strictly before cutoff_ts are also bit-for-bit identical!
    sig_b = predict_event_driven_alpha(base_stream, fitted)
    sig_m = predict_event_driven_alpha(mut_stream, fitted)
    cfg = MarketMakerConfig(
        strategy="queue_preserve_mm",
        quote_notional=1_000.0,
        max_inventory_notional=5_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=10,
        cancel_latency_ms=10,
        queue_preserve_fraction=0.35,
        hysteresis_override_bps=0.75,
        passive_offset_ticks=0,
        vol_spread_mult=0.25,
    )
    res_b = simulate_market_maker(base_stream, cfg, sig_b, return_fills=True)
    res_m = simulate_market_maker(mut_stream, cfg, sig_m, return_fills=True)
    assert res_b.fill_records is not None and res_m.fill_records is not None
    fb = res_b.fill_records.fill_ts_ms < cutoff_ts
    fm = res_m.fill_records.fill_ts_ms < cutoff_ts
    assert int(np.sum(fb)) > 0
    assert np.array_equal(res_b.fill_records.fill_ts_ms[fb], res_m.fill_records.fill_ts_ms[fm])
    assert np.array_equal(res_b.fill_records.fill_side[fb], res_m.fill_records.fill_side[fm])
    assert np.array_equal(res_b.fill_records.fill_price[fb], res_m.fill_records.fill_price[fm])
    assert np.array_equal(res_b.fill_records.fill_qty[fb], res_m.fill_records.fill_qty[fm])


def test_event_driven_alpha_oos_fit_multiday_and_purge_tail() -> None:
    s1 = _generate_predictive_microstructure_stream(n_steps=400, seed=101, start_ts_ms=1_711_000_000_000)
    s2 = _generate_predictive_microstructure_stream(
        n_steps=400, seed=102, start_ts_ms=1_711_000_000_000 + 86_400_000
    )
    eval_s = _generate_predictive_microstructure_stream(
        n_steps=400, seed=103, start_ts_ms=1_711_000_000_000 + 2 * 86_400_000
    )

    w_multi = fit_event_driven_alpha_weights(
        [s1, s2],
        horizon_ms=400,
        latency_ms=25,
        ridge_alpha=25.0,
        min_interval_ms=50,
    )
    w_purged = fit_event_driven_alpha_weights(
        [s1, s2],
        horizon_ms=400,
        latency_ms=25,
        ridge_alpha=25.0,
        min_interval_ms=50,
        purge_tail_ms=5_000,
    )
    assert w_multi.n_train_samples > w_purged.n_train_samples > 100
    assert w_multi.train_r2 > 0.05
    assert json.loads(json.dumps(w_multi.to_dict()))["n_train_samples"] == w_multi.n_train_samples

    # Verify OOS predictions have genuine positive correlation with forward mid returns on unseen day.
    sig_eval = predict_event_driven_alpha(eval_s, w_multi)
    assert len(sig_eval.signal_ts_ms) > 50
    e_ts = sig_eval.signal_ts_ms + 25
    x_ts = e_ts + 400
    ie = np.searchsorted(eval_s.quote_ts_ms, e_ts, side="right") - 1
    ix = np.searchsorted(eval_s.quote_ts_ms, x_ts, side="right") - 1
    valid = (ie >= 0) & (ix >= 0) & (x_ts <= eval_s.quote_ts_ms[-1])
    me = 0.5 * (eval_s.bid[ie[valid]] + eval_s.ask[ie[valid]])
    mx = 0.5 * (eval_s.bid[ix[valid]] + eval_s.ask[ix[valid]])
    y_oos = 10_000.0 * (mx - me) / me
    corr = float(np.corrcoef(sig_eval.alpha_bps[valid], y_oos)[0, 1])
    assert corr > 0.2

    # Delegating through build_event_driven_alpha_stream(eval_s, w_multi) must match predict_event_driven_alpha identically.
    sig_alias = build_event_driven_alpha_stream(eval_s, w_multi)
    assert np.array_equal(sig_alias.signal_ts_ms, sig_eval.signal_ts_ms)
    assert np.array_equal(sig_alias.alpha_bps, sig_eval.alpha_bps)


def test_queue_preserve_mm_preserves_front_of_queue_and_overrides_on_severe_alpha() -> None:
    # At t=0: bid=100.0 (qty=10.0), ask=100.2 (qty=10.0). Both strategies join back of bid queue (queue_ahead=10.0).
    # At t=100: benign sell trade of 8.0 depletes bid queue_ahead down to 2.0 (<= 0.35 * 10.0 -> front-protected!).
    # At t=200: mild negative alpha (-0.6 bps: exceeds alpha_cancel_threshold=0.5, below hysteresis_override=0.75).
    #   - alpha_skew_mm cancels bid@100.0 -> misses the benign fill at t=250!
    #   - queue_preserve_mm holds front-of-queue bid@100.0 -> fills cleanly at t=250!
    stream_hold = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 10.0, 10.0),
            (100, 100.0, 100.2, 2.0, 10.0),
            (200, 100.0, 100.2, 2.0, 10.0),
            (250, 100.0, 100.2, 2.0, 10.0),
            (500, 100.0, 100.2, 10.0, 10.0),
        ],
        trades=[
            (100, 100.0, 8.0, True),
            (250, 100.0, 3.0, True),
        ],
    )
    sig_mild = AlphaSignalStream(
        signal_ts_ms=np.array([200], dtype=np.int64),
        alpha_bps=np.array([-0.6], dtype=np.float64),
    )
    common = dict(
        quote_notional=100.0,
        max_inventory_notional=1_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=0,
        cancel_latency_ms=0,
        quote_refresh_ms=50,
        queue_position_scale=1.0,
        alpha_cancel_threshold_bps=0.5,
        queue_preserve_fraction=0.35,
        hysteresis_override_bps=0.75,
    )
    res_alpha = simulate_market_maker(
        stream_hold, MarketMakerConfig(strategy="alpha_skew_mm", **common), signals=sig_mild  # type: ignore[arg-type]
    )
    res_qpres = simulate_market_maker(
        stream_hold, MarketMakerConfig(strategy="queue_preserve_mm", **common), signals=sig_mild  # type: ignore[arg-type]
    )
    assert res_alpha.bid_fills == 0
    assert res_alpha.adverse_cancels_sent >= 1
    assert res_qpres.bid_fills == 1
    assert res_qpres.hysteresis_holds >= 1
    assert res_qpres.cancels_sent < res_alpha.cancels_sent

    # Now send SEVERE toxic alpha (-1.2 bps >= hysteresis_override_bps=0.75) at t=200 before a crash sweep at t=250:
    # queue_preserve_mm MUST override hysteresis and cancel immediately to avoid toxic pick-off!
    sig_severe = AlphaSignalStream(
        signal_ts_ms=np.array([200], dtype=np.int64),
        alpha_bps=np.array([-1.2], dtype=np.float64),
    )
    res_override = simulate_market_maker(
        stream_hold, MarketMakerConfig(strategy="queue_preserve_mm", **common), signals=sig_severe  # type: ignore[arg-type]
    )
    assert res_override.bid_fills == 0
    assert res_override.adverse_cancels_sent >= 1
    assert res_override.hysteresis_holds == 0


def test_passive_offset_ticks_vol_spread_mult_and_min_spread_gate() -> None:
    # 1. passive_offset_ticks=2 quotes at 99.8 (2 ticks behind bid=100.0) and avoids touch trade at 100.0,
    #    filling only when price sweeps through 99.8!
    stream_off = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 0.0, 0.0),
            (100, 100.0, 100.2, 0.0, 0.0),
            (200, 99.8, 100.0, 0.0, 0.0),
            (500, 99.8, 100.0, 0.0, 0.0),
        ],
        trades=[(100, 100.0, 2.0, True)],
    )
    cfg_touch = MarketMakerConfig(
        strategy="queue_preserve_mm",
        quote_notional=100.0,
        max_inventory_notional=1_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=0,
        cancel_latency_ms=0,
        passive_offset_ticks=0,
    )
    cfg_deep = MarketMakerConfig(
        strategy="queue_preserve_mm",
        quote_notional=100.0,
        max_inventory_notional=1_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=0,
        cancel_latency_ms=0,
        passive_offset_ticks=2,
    )
    r_touch = simulate_market_maker(stream_off, cfg_touch, return_fills=True)
    r_deep = simulate_market_maker(stream_off, cfg_deep, return_fills=True)
    assert r_touch.fill_records is not None and r_touch.bid_fills >= 1
    assert r_touch.fill_records.fill_price[0] == pytest.approx(100.0)
    assert r_deep.bid_fills == 0  # Touch sell at 100.0 never reached our passive bid at 99.8!

    # 2. vol_spread_mult widens quotes behind touch during a high-vol burst.
    sig_vol = AlphaSignalStream(
        signal_ts_ms=np.array([50], dtype=np.int64),
        alpha_bps=np.array([0.0], dtype=np.float64),
        vol_bps=np.array([40.0], dtype=np.float64),  # 0.5 * 40 = 20 bps -> 0.20 behind 100.0!
    )
    r_novol = simulate_market_maker(
        stream_off,
        MarketMakerConfig(
            strategy="queue_preserve_mm",
            quote_notional=100.0,
            max_inventory_notional=1_000.0,
            tick_size=0.1,
            lot_size=0.01,
            order_latency_ms=0,
            cancel_latency_ms=0,
            vol_spread_mult=0.0,
            queue_preserve_fraction=0.0,
        ),
        signals=sig_vol,
    )
    r_vol = simulate_market_maker(
        stream_off,
        MarketMakerConfig(
            strategy="queue_preserve_mm",
            quote_notional=100.0,
            max_inventory_notional=1_000.0,
            tick_size=0.1,
            lot_size=0.01,
            order_latency_ms=0,
            cancel_latency_ms=0,
            vol_spread_mult=0.5,
            queue_preserve_fraction=0.0,
        ),
        signals=sig_vol,
    )
    assert r_novol.bid_fills >= 1
    assert r_vol.bid_fills == 0

    # 3. min_spread_bps gates off quoting when spread is too tight, and enables quoting when spread is wide enough.
    stream_tight = _make_stream(
        quotes=[
            (0, 100.0, 100.01, 1.0, 1.0),  # 1.0 bps full spread
            (500, 100.0, 100.01, 1.0, 1.0),
        ],
        trades=[],
    )
    r_gated = simulate_market_maker(
        stream_tight,
        MarketMakerConfig(
            strategy="queue_preserve_mm",
            quote_notional=100.0,
            tick_size=0.01,
            lot_size=0.01,
            min_spread_bps=5.0,
        ),
    )
    r_open = simulate_market_maker(
        stream_tight,
        MarketMakerConfig(
            strategy="queue_preserve_mm",
            quote_notional=100.0,
            tick_size=0.01,
            lot_size=0.01,
            min_spread_bps=0.5,
        ),
    )
    assert r_gated.quotes_submitted == 0
    assert r_open.quotes_submitted == 2


@pytest.mark.parametrize(
    ("order_lat", "cancel_lat", "offset", "vol_mult", "qpf", "min_sp"),
    [
        (0, 0, 0, 0.0, 0.35, 0.0),
        (1, 1, 0, 0.25, 0.35, 0.0),
        (5, 5, 1, 0.25, 0.70, 0.0),
        (25, 25, 0, 0.25, 0.35, 0.0),
        (25, 25, 1, 0.50, 0.35, 0.0),
        (25, 25, 2, 0.50, 0.70, 0.0),
        (10, 40, 1, 0.25, 0.50, 1.5),
    ],
)
def test_lossless_coalescing_exact_parity_for_queue_preserve_mm(
    order_lat: int,
    cancel_lat: int,
    offset: int,
    vol_mult: float,
    qpf: float,
    min_sp: float,
) -> None:
    rng = np.random.default_rng(314)
    n_q = 4_000
    ts_steps = rng.choice([0, 1, 2, 5, 10], size=n_q, p=[0.15, 0.35, 0.25, 0.15, 0.10])
    q_ts = 1_711_000_000_000 + np.cumsum(ts_steps).astype(np.int64)
    p_steps = np.zeros(n_q, dtype=np.float64)
    p_steps[::35] = rng.choice([-0.1, 0.0, 0.1], size=len(p_steps[::35]))
    bid = np.round(1000.0 + np.cumsum(p_steps), 1)
    spread_ticks = rng.choice([1, 2], size=n_q, p=[0.7, 0.3])
    ask = np.round(bid + spread_ticks * 0.1, 1)
    bq = rng.uniform(0.2, 6.0, size=n_q)
    aq = rng.uniform(0.2, 6.0, size=n_q)

    t_idx = np.sort(rng.integers(5, n_q - 5, size=300))
    t_ts = q_ts[t_idx]
    t_sell = rng.random(len(t_idx)) < 0.5
    t_px = np.where(t_sell, bid[t_idx], ask[t_idx])
    t_qty = rng.uniform(0.5, 4.5, size=len(t_idx))

    stream = RawTickStream(
        quote_ts_ms=q_ts,
        bid=bid,
        ask=ask,
        bid_qty=bq,
        ask_qty=aq,
        trade_ts_ms=t_ts,
        trade_price=t_px,
        trade_qty=t_qty,
        trade_is_sell=t_sell,
    )
    signals = build_event_driven_alpha_stream(stream, min_interval_ms=80, trade_burst_count=10, quote_burst_count=80)

    common = dict(
        strategy="queue_preserve_mm",
        quote_notional=1_000.0,
        max_inventory_notional=5_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=order_lat,
        cancel_latency_ms=cancel_lat,
        quote_refresh_ms=100,
        cancel_ahead_fraction=0.5,
        alpha_cancel_threshold_bps=0.35,
        hysteresis_override_bps=0.75,
        queue_preserve_fraction=qpf,
        passive_offset_ticks=offset,
        vol_spread_mult=vol_mult,
        min_spread_bps=min_sp,
    )
    r_coal = simulate_market_maker(
        stream, MarketMakerConfig(coalesce_same_price=True, **common), signals=signals  # type: ignore[arg-type]
    )
    r_raw = simulate_market_maker(
        stream, MarketMakerConfig(coalesce_same_price=False, **common), signals=signals  # type: ignore[arg-type]
    )
    assert r_coal.fills_total == r_raw.fills_total
    assert r_coal.quotes_submitted == r_raw.quotes_submitted
    assert r_coal.quotes_activated == r_raw.quotes_activated
    assert r_coal.cancels_sent == r_raw.cancels_sent
    assert r_coal.adverse_cancels_sent == r_raw.adverse_cancels_sent
    assert r_coal.fills_during_cancel_flight == r_raw.fills_during_cancel_flight
    assert r_coal.hysteresis_holds == r_raw.hysteresis_holds
    assert r_coal.turnover_notional == pytest.approx(r_raw.turnover_notional, abs=1e-9)
    assert r_coal.net_flattened_pnl_usd == pytest.approx(r_raw.net_flattened_pnl_usd, abs=1e-9)
    assert r_coal.adverse_selection_bps[1000] == pytest.approx(r_raw.adverse_selection_bps[1000], abs=1e-9)


def test_queue_preserve_mm_exact_accounting_and_latency_pareto_sweep() -> None:
    stream_d1, sig_1hz_d1 = _generate_toxic_flow_synthetic_stream(
        n_steps=300, seed=51, start_ts_ms=1_711_000_000_000
    )
    stream_d2, sig_1hz_d2 = _generate_toxic_flow_synthetic_stream(
        n_steps=300, seed=52, start_ts_ms=1_711_000_000_000 + 86_400_000
    )
    train_s = _generate_predictive_microstructure_stream(
        n_steps=300, seed=50, start_ts_ms=1_710_900_000_000
    )
    weights = fit_event_driven_alpha_weights(train_s, horizon_ms=500, latency_ms=25, ridge_alpha=10.0)

    base_cfg = MarketMakerConfig(
        strategy="queue_preserve_mm",
        quote_notional=1_000.0,
        max_inventory_notional=5_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=10,
        cancel_latency_ms=10,
        quote_refresh_ms=50,
        alpha_cancel_threshold_bps=0.5,
        hysteresis_override_bps=1.0,
        queue_preserve_fraction=0.35,
        passive_offset_ticks=1,
        vol_spread_mult=0.25,
        markout_horizons_ms=(100, 500, 1000),
    )

    # Verify exact accounting identities on queue_preserve_mm.
    ev_sig = predict_event_driven_alpha(stream_d1, weights)
    res_qp = simulate_market_maker(stream_d1, base_cfg, signals=ev_sig, return_fills=True)
    assert res_qp.spread_pnl_usd + res_qp.inventory_pnl_usd == pytest.approx(res_qp.gross_mtm_pnl_usd, abs=1e-9)
    assert res_qp.gross_mtm_pnl_usd - res_qp.total_fees_usd == pytest.approx(res_qp.net_mtm_pnl_usd, abs=1e-9)
    assert res_qp.net_mtm_pnl_usd - res_qp.flatten_cost_usd == pytest.approx(res_qp.net_flattened_pnl_usd, abs=1e-9)
    assert sum(res_qp.daily_pnl.values()) == pytest.approx(res_qp.net_flattened_pnl_usd, abs=1e-9)

    # Full latency breakeven + 3x3x3 Pareto frontier sweep across 2 days.
    lat_grid = (0, 1, 2, 5, 10, 25, 100)
    sw1 = run_mm_latency_pareto_sweep(
        stream_d1,
        base_config=base_cfg,
        signals_1hz=sig_1hz_d1,
        event_weights=weights,
        latencies_ms=lat_grid,
        passive_offset_grid=(0, 1, 2),
        vol_spread_grid=(0.0, 0.25, 0.5),
        queue_preserve_grid=(0.0, 0.35, 0.7),
        maker_fee_tiers_bps=(-0.2, 0.0),
        pareto_latency_ms=10,
        markout_horizon_ms=1000,
    )
    sw2 = run_mm_latency_pareto_sweep(
        stream_d2,
        base_config=base_cfg,
        signals_1hz=sig_1hz_d2,
        event_weights=weights,
        latencies_ms=lat_grid,
        passive_offset_grid=(0, 1, 2),
        vol_spread_grid=(0.0, 0.25, 0.5),
        queue_preserve_grid=(0.0, 0.35, 0.7),
        maker_fee_tiers_bps=(-0.2, 0.0),
        pareto_latency_ms=10,
        markout_horizon_ms=1000,
    )

    # 5 strategies x 7 latencies = 35 latency points; 3x3x3 = 27 Pareto points.
    assert len(sw1.latency_curve) == 35
    assert len(sw1.pareto_grid) == 27
    assert len(sw1.pareto_frontier) >= 1
    assert set(sw1.breakeven_latency_ms.keys()) == {
        "naive_mm",
        "inventory_mm",
        "alpha_skew_mm_1hz",
        "alpha_skew_mm_event",
        "queue_preserve_mm",
    }
    for pt in sw1.latency_curve:
        if pt.latency_ms == 0:
            assert pt.cancel_flight_fill_pct == 0.0
        assert "-0.20" in pt.net_pnl_bps_by_fee and "0.00" in pt.net_pnl_bps_by_fee
        if pt.fills_total > 0:
            # -0.2 bps rebate strictly improves net PnL bps over 0.0 bps fee by +0.2 bps!
            assert pt.net_pnl_bps_by_fee["-0.20"] == pytest.approx(pt.net_pnl_bps_by_fee["0.00"] + 0.2, abs=1e-9)

    # Verify every Pareto frontier point is non-dominated and ordered by ascending turnover.
    turnovers = [p.turnover_notional for p in sw1.pareto_frontier]
    assert turnovers == sorted(turnovers)
    for fp in sw1.pareto_frontier:
        assert fp.is_pareto_optimal
        for cand in sw1.pareto_grid:
            if cand.fills_total > 0:
                dominates = (
                    cand.realized_spread_bps >= fp.realized_spread_bps + 1e-9
                    and cand.turnover_notional >= fp.turnover_notional - 1e-9
                ) or (
                    cand.realized_spread_bps >= fp.realized_spread_bps - 1e-9
                    and cand.turnover_notional >= fp.turnover_notional + 1e-6
                )
                assert not dominates

    # Verify multi-day sweep aggregation and JSON serializability.
    agg = aggregate_mm_latency_pareto_sweeps([sw1, sw2])
    assert len(agg.latency_curve) == 35
    assert len(agg.pareto_grid) == 27
    p1_0 = next(p for p in sw1.latency_curve if p.strategy_label == "queue_preserve_mm" and p.latency_ms == 10)
    p2_0 = next(p for p in sw2.latency_curve if p.strategy_label == "queue_preserve_mm" and p.latency_ms == 10)
    pa_0 = next(p for p in agg.latency_curve if p.strategy_label == "queue_preserve_mm" and p.latency_ms == 10)
    assert pa_0.fills_total == p1_0.fills_total + p2_0.fills_total
    assert pa_0.turnover_notional == pytest.approx(p1_0.turnover_notional + p2_0.turnover_notional)
    assert pa_0.net_pnl_usd_by_fee["0.00"] == pytest.approx(
        p1_0.net_pnl_usd_by_fee["0.00"] + p2_0.net_pnl_usd_by_fee["0.00"]
    )
    payload = json.loads(json.dumps(agg.to_dict()))
    assert len(payload["latency_curve"]) == 35
    assert len(payload["pareto_grid"]) == 27

    # Direct unit checks on breakeven latency interpolation.
    assert _estimate_breakeven_latency([(0, 0.4), (5, 0.2), (10, -0.2), (25, -0.5)]) == pytest.approx(7.5)
    assert _estimate_breakeven_latency([(0, -0.1), (5, -0.3)]) is None
    assert _estimate_breakeven_latency([(0, 0.5), (100, 0.1)]) == pytest.approx(100.0)


def test_queue_preserve_mm_chase_hysteresis_and_hard_inventory_override() -> None:
    # 1. Front-of-queue bid at 100.0 faces a 1-tick upward touch bounce (100.0 -> 100.1 -> 100.0):
    #    - alpha_skew_mm cancels bid@100.0 to chase up to 100.1 and loses queue priority.
    #    - queue_preserve_mm holds front-of-queue bid@100.0 through the 1-tick bounce and fills cleanly when 100.0 trades!
    stream_bounce = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 10.0, 10.0),
            (100, 100.0, 100.2, 2.0, 10.0),   # Sell trade of 8.0 brings queue_ahead to 2.0 (front-protected)
            (200, 100.1, 100.3, 10.0, 10.0),  # 1-tick bounce up: desired_bid = 100.1 (within 2 ticks of 100.0)
            (400, 100.0, 100.2, 10.0, 10.0),  # Market returns to 100.0 with deep 10.0 book
            (500, 100.0, 100.2, 7.0, 10.0),   # Benign sell trade of 3.0 at 100.0 -> fills front-of-queue only!
            (800, 100.0, 100.2, 7.0, 10.0),
        ],
        trades=[
            (100, 100.0, 8.0, True),
            (500, 100.0, 3.0, True),
        ],
    )
    common = dict(
        quote_notional=100.0,
        max_inventory_notional=1_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=0,
        cancel_latency_ms=0,
        quote_refresh_ms=50,
        queue_position_scale=1.0,
        queue_preserve_fraction=0.35,
        hysteresis_override_bps=0.75,
    )
    r_alpha = simulate_market_maker(
        stream_bounce, MarketMakerConfig(strategy="alpha_skew_mm", **common)  # type: ignore[arg-type]
    )
    r_qpres = simulate_market_maker(
        stream_bounce, MarketMakerConfig(strategy="queue_preserve_mm", **common)  # type: ignore[arg-type]
    )
    assert r_alpha.bid_fills == 0
    assert r_qpres.bid_fills == 1
    assert r_qpres.hysteresis_holds >= 1
    assert r_qpres.cancels_sent < r_alpha.cancels_sent

    # 2. Hard inventory cap ALWAYS overrides front-of-queue protection (risk cap never violated).
    stream_cap = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 0.0, 0.0),
            (100, 100.0, 100.2, 0.0, 0.0),
            (300, 100.0, 100.2, 0.0, 0.0),
            (500, 100.0, 100.2, 0.0, 0.0),
        ],
        trades=[
            (100, 100.0, 1.0, True),  # Fills 1.0 ($100) -> reaches max_inventory_notional=100!
            (300, 100.0, 5.0, True),  # Must NOT fill again because bid is capped out.
        ],
    )
    r_cap = simulate_market_maker(
        stream_cap,
        MarketMakerConfig(
            strategy="queue_preserve_mm",
            quote_notional=100.0,
            max_inventory_notional=100.0,
            tick_size=0.1,
            lot_size=0.01,
            order_latency_ms=0,
            cancel_latency_ms=0,
            quote_refresh_ms=50,
            queue_preserve_fraction=0.5,
        ),
    )
    assert r_cap.bid_fills == 1
    assert r_cap.peak_abs_inventory_notional <= 100.5


def test_validate_config_rejects_invalid_queue_preserve_parameters() -> None:
    stream = _make_stream(quotes=[(0, 100.0, 100.2, 1.0, 1.0), (100, 100.0, 100.2, 1.0, 1.0)])
    with pytest.raises(ValueError, match="strategy"):
        simulate_market_maker(stream, MarketMakerConfig(strategy="invalid_mm"))
    with pytest.raises(ValueError, match="queue_preserve_fraction"):
        simulate_market_maker(stream, MarketMakerConfig(strategy="queue_preserve_mm", queue_preserve_fraction=1.5))
    with pytest.raises(ValueError, match="passive_offset_ticks"):
        simulate_market_maker(stream, MarketMakerConfig(strategy="queue_preserve_mm", passive_offset_ticks=-1))
    with pytest.raises(ValueError, match="non-negative"):
        simulate_market_maker(stream, MarketMakerConfig(strategy="queue_preserve_mm", vol_spread_mult=-0.1))
    with pytest.raises(ValueError, match="non-negative"):
        simulate_market_maker(stream, MarketMakerConfig(strategy="queue_preserve_mm", min_spread_bps=-0.5))
    with pytest.raises(ValueError, match="non-negative"):
        simulate_market_maker(stream, MarketMakerConfig(strategy="queue_preserve_mm", hysteresis_override_bps=-0.2))


@pytest.mark.parametrize(("lat_ms", "offset", "vol_mult"), [(0, 0, 0.25), (5, 1, 0.25), (25, 0, 0.25), (25, 1, 0.5)])
def test_unbracketed_prepared_stream_exact_parity_with_event_signals(
    lat_ms: int,
    offset: int,
    vol_mult: float,
) -> None:
    """Reusing `prepare_tick_stream(raw, signals=None)` with arbitrary event signals must match uncoalesced replay."""
    rng = np.random.default_rng(777)
    n_q = 4_000
    ts_steps = rng.choice([0, 1, 2, 5, 10], size=n_q, p=[0.20, 0.30, 0.25, 0.15, 0.10])
    q_ts = 1_711_000_000_000 + np.cumsum(ts_steps).astype(np.int64)
    p_steps = np.zeros(n_q, dtype=np.float64)
    p_steps[::50] = rng.choice([-0.1, 0.0, 0.1], size=len(p_steps[::50]))
    bid = np.round(1000.0 + np.cumsum(p_steps), 1)
    ask = np.round(bid + 0.1, 1)
    bq = rng.uniform(0.1, 8.0, size=n_q)
    aq = rng.uniform(0.1, 8.0, size=n_q)

    t_idx = np.sort(rng.integers(5, n_q - 5, size=200))
    t_ts = q_ts[t_idx]
    t_sell = rng.random(len(t_idx)) < 0.5
    t_px = np.where(t_sell, bid[t_idx], ask[t_idx])
    t_qty = rng.uniform(0.4, 4.0, size=len(t_idx))

    stream = RawTickStream(
        quote_ts_ms=q_ts,
        bid=bid,
        ask=ask,
        bid_qty=bq,
        ask_qty=aq,
        trade_ts_ms=t_ts,
        trade_price=t_px,
        trade_qty=t_qty,
        trade_is_sell=t_sell,
    )
    # Prepare WITHOUT any signals so signals land directly inside coalesced same-price gaps!
    prep_no_sig = prepare_tick_stream(stream, signals=None, coalesce_same_price=True)
    assert len(prep_no_sig.quote_ts_ms) < n_q

    # Include both event-driven signals and mid-gap timestamps matching raw dropped quotes.
    ev_sig = build_event_driven_alpha_stream(stream, min_interval_ms=40, quote_burst_count=25, trade_burst_count=5)
    common = dict(
        strategy="queue_preserve_mm",
        quote_notional=1_000.0,
        max_inventory_notional=5_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=lat_ms,
        cancel_latency_ms=lat_ms,
        quote_refresh_ms=100,
        cancel_ahead_fraction=0.5,
        alpha_cancel_threshold_bps=0.35,
        hysteresis_override_bps=0.75,
        queue_preserve_fraction=0.35,
        passive_offset_ticks=offset,
        vol_spread_mult=vol_mult,
    )
    r_reused = simulate_market_maker(
        prep_no_sig, MarketMakerConfig(coalesce_same_price=True, **common), signals=ev_sig  # type: ignore[arg-type]
    )
    r_raw = simulate_market_maker(
        stream, MarketMakerConfig(coalesce_same_price=False, **common), signals=ev_sig  # type: ignore[arg-type]
    )
    assert r_reused.fills_total == r_raw.fills_total
    assert r_reused.quotes_submitted == r_raw.quotes_submitted
    assert r_reused.quotes_activated == r_raw.quotes_activated
    assert r_reused.cancels_sent == r_raw.cancels_sent
    assert r_reused.adverse_cancels_sent == r_raw.adverse_cancels_sent
    assert r_reused.fills_during_cancel_flight == r_raw.fills_during_cancel_flight
    assert r_reused.hysteresis_holds == r_raw.hysteresis_holds
    assert r_reused.turnover_notional == pytest.approx(r_raw.turnover_notional, abs=1e-9)
    assert r_reused.net_flattened_pnl_usd == pytest.approx(r_raw.net_flattened_pnl_usd, abs=1e-9)

    # Also verify run_mm_latency_pareto_sweep reusing prep_no_sig matches uncoalesced sweep identically!
    if lat_ms == 25 and offset == 0:
        sw_reused = run_mm_latency_pareto_sweep(
            prep_no_sig,
            base_config=MarketMakerConfig(coalesce_same_price=True, **common),  # type: ignore[arg-type]
            signals_event=ev_sig,
            latencies_ms=(25,),
            passive_offset_grid=(0,),
            vol_spread_grid=(vol_mult,),
            queue_preserve_grid=(0.35,),
        )
        sw_raw = run_mm_latency_pareto_sweep(
            stream,
            base_config=MarketMakerConfig(coalesce_same_price=False, **common),  # type: ignore[arg-type]
            signals_event=ev_sig,
            latencies_ms=(25,),
            passive_offset_grid=(0,),
            vol_spread_grid=(vol_mult,),
            queue_preserve_grid=(0.35,),
        )
        for p1, p2 in zip(sw_reused.latency_curve, sw_raw.latency_curve, strict=True):
            assert p1.fills_total == p2.fills_total
            assert p1.cancels_sent == p2.cancels_sent
            assert p1.hysteresis_holds == p2.hysteresis_holds
            assert p1.net_pnl_usd_by_fee["0.00"] == pytest.approx(p2.net_pnl_usd_by_fee["0.00"], abs=1e-9)
        assert sw_reused.pareto_grid[0].fills_total == sw_raw.pareto_grid[0].fills_total
        assert sw_reused.pareto_grid[0].hysteresis_holds == sw_raw.pareto_grid[0].hysteresis_holds
        assert sw_reused.pareto_grid[0].net_pnl_usd_by_fee["0.00"] == pytest.approx(
            sw_raw.pareto_grid[0].net_pnl_usd_by_fee["0.00"], abs=1e-9
        )


def test_mm_queue_rebate_frontier_and_aggregation() -> None:
    stream = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 5.0, 5.0),
            (100, 100.0, 100.2, 5.0, 5.0),
            (200, 100.0, 100.2, 5.0, 5.0),
            (300, 100.0, 100.2, 5.0, 5.0),
            (1_500, 100.0, 100.2, 5.0, 5.0),
        ],
        trades=[
            (120, 100.0, 2.0, True),
            (220, 100.2, 2.0, False),
            (280, 100.0, 8.0, True),
            (350, 100.2, 8.0, False),
        ],
    )
    cfg = MarketMakerConfig(
        strategy="queue_preserve_mm",
        quote_notional=100.0,
        max_inventory_notional=1_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=5,
        cancel_latency_ms=5,
        quote_refresh_ms=50,
    )
    fr1 = run_mm_queue_rebate_frontier(
        stream,
        base_config=cfg,
        queue_scales=(0.0, 0.5, 1.0),
        maker_fee_tiers_bps=(0.0, -0.2, -0.4),
    )
    assert len(fr1.points) == 3
    # Front-of-queue (qscale=0.0) captures >= fills than back-of-queue (qscale=1.0)
    assert fr1.points[0].fills_total >= fr1.points[-1].fills_total
    for pt in fr1.points:
        if pt.turnover_notional > 0.0:
            # Exact linear fee identity: net_bps(fee) == net_bps(0) - fee
            assert pt.net_pnl_bps_by_fee["-0.2"] == pytest.approx(pt.net_pnl_bps_by_fee["+0.0"] + 0.2, abs=1e-9)
            assert pt.net_pnl_bps_by_fee["-0.4"] == pytest.approx(pt.net_pnl_bps_by_fee["+0.0"] + 0.4, abs=1e-9)
            assert pt.breakeven_maker_fee_bps == pytest.approx(pt.net_pnl_bps_by_fee["+0.0"], abs=1e-9)

    agg = aggregate_mm_queue_rebate_frontiers([fr1, fr1])
    assert len(agg.points) == 3
    assert agg.points[0].fills_total == 2 * fr1.points[0].fills_total
    assert agg.points[0].breakeven_maker_fee_bps == pytest.approx(fr1.points[0].breakeven_maker_fee_bps, abs=1e-9)
    assert "breakeven_maker_fee_bps" in json.dumps(agg.to_dict(), allow_nan=False)


def test_queue_rebate_frontier_keeps_two_decimal_fee_tiers_apart() -> None:
    stream = _make_stream(
        quotes=[(t, 100.0, 100.2, 5.0, 5.0) for t in (0, 100, 200, 300, 1_500)],
        trades=[(120, 100.0, 2.0, True), (220, 100.2, 2.0, False), (280, 100.0, 8.0, True), (350, 100.2, 8.0, False)],
    )
    cfg = MarketMakerConfig(
        strategy="naive_mm", quote_notional=100.0, tick_size=0.1, lot_size=0.01, order_latency_ms=5, cancel_latency_ms=5
    )
    tiers = (0.0, 0.04, -0.2, -0.25)
    frontier = run_mm_queue_rebate_frontier(stream, base_config=cfg, queue_scales=(0.0,), maker_fee_tiers_bps=tiers)
    for result in (frontier, aggregate_mm_queue_rebate_frontiers([frontier, frontier])):
        point = result.points[0]
        assert point.turnover_notional > 0.0
        # Published one-decimal tiers keep their existing labels.
        assert list(point.net_pnl_bps_by_fee) == ["+0.0", "+0.04", "-0.2", "-0.25"]
        zero_fee = frontier.points[0].breakeven_maker_fee_bps
        assert point.breakeven_maker_fee_bps == pytest.approx(zero_fee, abs=1e-9)
        for tier, value in zip(tiers, point.net_pnl_bps_by_fee.values(), strict=True):
            assert value == pytest.approx(zero_fee - tier, abs=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_coalescing_and_portfolio_replay_match_raw_replay_when_quotes_share_a_millisecond(seed: int) -> None:
    """Order activation can coincide with several quotes stamped in one millisecond, as in real bookTicker data."""
    from dataclasses import replace

    from lob_forge.portfolio_mm import PortfolioMMConfig, simulate_portfolio_market_maker

    rng = np.random.default_rng(seed)
    fields = ("fills_total", "quotes_submitted", "cancels_sent", "turnover_notional", "net_flattened_pnl_usd",
              "final_inventory_qty", "peak_abs_inventory_notional", "max_drawdown_usd")
    fills = 0
    for _ in range(60):
        n, m = 200, 50
        ts = np.cumsum(rng.choice([0, 0, 1, 2, 5, 40], n)) + 1_700_000_000_000
        bid = np.round((1_000 + np.cumsum(rng.choice([0, 0, 0, 0, 0, 1, -1], n))) * 0.1, 1)
        ask = np.round(bid + 0.1 * rng.choice([1, 1, 1, 2, 3], n), 1)
        at = np.sort(rng.integers(0, n, m))
        sell = rng.random(m) < 0.5
        stream = RawTickStream(
            ts, bid, ask, rng.uniform(0.1, 5.0, n), rng.uniform(0.1, 5.0, n),
            ts[at], np.where(sell, bid[at], ask[at]), rng.uniform(0.1, 4.0, m), sell,
        )
        order_latency, cancel_latency = ((0, 0), (1, 1), (5, 5), (25, 25), (1, 5), (25, 0))[int(rng.integers(6))]
        cfg = MarketMakerConfig(
            strategy="inventory_mm", quote_notional=200.0, max_inventory_notional=1_000.0,
            order_latency_ms=order_latency, cancel_latency_ms=cancel_latency, quote_refresh_ms=int(rng.choice([0, 10, 100])),
        )
        raw = simulate_market_maker(stream, replace(cfg, coalesce_same_price=False))
        coalesced = simulate_market_maker(stream, cfg)
        portfolio = simulate_portfolio_market_maker(
            {"A": stream, "B": stream},
            PortfolioMMConfig(mode="isolated_mm", hedge_symbol="A", base_config=cfg, asset_configs={"A": cfg, "B": cfg}, betas={"B": 1.0}),
        ).asset_results["A"]
        fills += raw.fills_total
        for name in fields:
            assert getattr(coalesced, name) == pytest.approx(getattr(raw, name), abs=1e-7), name
            assert getattr(portfolio, name) == pytest.approx(getattr(raw, name), abs=1e-7), name
    assert fills > 100


@pytest.mark.parametrize("return_fills", [True, False])
def test_maker_fee_repricing_matches_full_resimulation(return_fills: bool) -> None:
    start = 1_711_000_000_000

    def _session(day: int) -> tuple[RawTickStream, AlphaSignalStream]:
        # Stretch four minutes of flow to about 26 hours so fills span several hours and a UTC midnight.
        stream, signals = _generate_toxic_flow_synthetic_stream(seed=day, start_ts_ms=start)

        def _stretch(ts: np.ndarray) -> np.ndarray:
            return start + day * 172_800_000 + (ts - start) * 400

        return (
            replace(stream, quote_ts_ms=_stretch(stream.quote_ts_ms), trade_ts_ms=_stretch(stream.trade_ts_ms)),
            replace(signals, signal_ts_ms=_stretch(signals.signal_ts_ms)),
        )

    def _run(fee: float) -> list[MarketMakerResult]:
        cfg = MarketMakerConfig(
            strategy="inventory_mm", quote_notional=1_000.0, max_inventory_notional=5_000.0, maker_fee_bps=fee
        )
        return [
            simulate_market_maker(stream, cfg, signals, return_fills=return_fills)
            for stream, signals in (_session(0), _session(1))
        ]

    def _assert_same(repriced: MarketMakerResult, resimulated: MarketMakerResult) -> None:
        assert resimulated.fills_total > 50 and len(resimulated.hourly_pnl) > 20 and len(resimulated.daily_pnl) > 1
        assert repriced.hourly_pnl == pytest.approx(resimulated.hourly_pnl, abs=1e-7)
        assert repriced.daily_pnl == pytest.approx(resimulated.daily_pnl, abs=1e-7)
        assert repriced.hourly_sharpe == pytest.approx(resimulated.hourly_sharpe, rel=1e-7)
        assert repriced.daily_sharpe == pytest.approx(resimulated.daily_sharpe, rel=1e-7)
        assert repriced.max_drawdown_usd == pytest.approx(resimulated.max_drawdown_usd, abs=1e-7)
        assert repriced.max_drawdown_bps_on_capital == pytest.approx(resimulated.max_drawdown_bps_on_capital, abs=1e-7)

    base, target = _run(0.5), _run(-3.0)
    # The rebate must matter to the drawdown, or the comparison proves nothing.
    assert abs(base[0].max_drawdown_usd - target[0].max_drawdown_usd) > 0.5
    repriced = [reprice_with_maker_fee(res, -3.0) for res in base]
    for got, want in zip(repriced, target, strict=True):
        _assert_same(got, want)
    total = aggregate_market_maker_sessions(target)
    _assert_same(aggregate_market_maker_sessions(repriced), total)
    _assert_same(reprice_with_maker_fee(aggregate_market_maker_sessions(base), -3.0), total)
    # Repricing twice ends at the same place as repricing once.
    _assert_same(reprice_with_maker_fee(reprice_with_maker_fee(base[0], 2.0), -3.0), target[0])


@pytest.mark.parametrize("side", ["bid", "ask"])
@pytest.mark.parametrize("last_quote", [(46, 0.0), (5, 0.0), (5, 0.3), (5, -0.3)])
def test_coalescing_keeps_the_fill_of_an_order_crossed_in_its_own_millisecond(
    side: str, last_quote: tuple[int, float]
) -> None:
    # The second quote crosses an order decided in the same millisecond. Raw replay fills it at 5 ms, on a quote
    # that repeats the price and is therefore coalesced away. The cancel would only arrive at 25 ms.
    step = -0.1 if side == "bid" else 0.1
    prices = [(0, 0.0), (0, step), (5, step), (last_quote[0], step + last_quote[1]), (90, step + last_quote[1])]
    stream = _make_stream([(ts, 99.7 + dx, 99.8 + dx, 1.0 + i, 4.0 - i / 2) for i, (ts, dx) in enumerate(prices)])
    cfg = MarketMakerConfig(
        strategy="naive_mm", quote_notional=200.0, max_inventory_notional=1_000.0, order_latency_ms=0, cancel_latency_ms=25
    )
    raw = simulate_market_maker(stream, replace(cfg, coalesce_same_price=False), return_fills=True)
    coalesced = simulate_market_maker(stream, cfg, return_fills=True)
    assert raw.fill_records is not None and coalesced.fill_records is not None
    assert raw.fill_records.fill_ts_ms[0] == 5
    for name in ("fill_ts_ms", "fill_side", "fill_price", "fill_qty", "fill_mid", "fill_during_cancel_flight"):
        assert np.array_equal(getattr(coalesced.fill_records, name), getattr(raw.fill_records, name)), name
    assert coalesced.net_flattened_pnl_usd == pytest.approx(raw.net_flattened_pnl_usd, abs=1e-9)
    assert coalesced.cancels_sent == raw.cancels_sent and coalesced.quotes_submitted == raw.quotes_submitted


def _random_session(seed: int, n_quotes: int = 600) -> tuple[RawTickStream, AlphaSignalStream, AlphaSignalStream]:
    """Bursty ticks across midnight, a sparse forecast, and that forecast repeated at the quiet quotes."""
    rng = np.random.default_rng(seed)
    # Ticks fall on whole seconds, so an order with an odd latency never arrives in the same millisecond as one.
    q_ts = 1_711_584_000_000 - 600_000 + 1_000 * np.cumsum(rng.choice([0, 0, 1, 2, 9], n_quotes))
    bid = 1_000 + np.cumsum(np.where(rng.random(n_quotes) < 0.06, rng.choice([-1, 1], n_quotes), 0))
    ask = bid + np.where(rng.random(n_quotes) < 0.03, 2, 1)
    at = np.sort(rng.integers(0, n_quotes, n_quotes // 4))
    sell = rng.random(len(at)) < 0.5
    stream = RawTickStream(
        quote_ts_ms=q_ts,
        bid=bid / 10.0,
        ask=ask / 10.0,
        bid_qty=rng.uniform(0.5, 6.0, n_quotes),
        ask_qty=rng.uniform(0.5, 6.0, n_quotes),
        trade_ts_ms=q_ts[at],
        trade_price=np.where(sell, bid[at], ask[at]) / 10.0,
        trade_qty=rng.uniform(0.05, 3.0, len(at)),
        trade_is_sell=sell,
    )
    sparse_ts = np.arange(q_ts[0], q_ts[-1], 9_700, dtype=np.int64)
    alpha = rng.normal(0.0, 1.0, len(sparse_ts))
    vol = rng.uniform(0.0, 2.0, len(sparse_ts))
    # Where every quote keeps the standing prices and nothing trades, the same forecast gives the same decision.
    moved = np.flatnonzero((np.diff(bid, prepend=0) != 0) | (np.diff(ask, prepend=0) != 0))
    quiet_ts = np.setdiff1d(q_ts, np.concatenate((q_ts[moved], q_ts[at])))
    repeated_ts = np.union1d(sparse_ts, quiet_ts)
    current = np.searchsorted(sparse_ts, repeated_ts, side="right") - 1
    return (
        stream,
        AlphaSignalStream(sparse_ts, alpha, vol),
        AlphaSignalStream(repeated_ts, alpha[current], vol[current]),
    )


@pytest.mark.parametrize("latency_ms", [1, 2_501])
@pytest.mark.parametrize("strategy", ["naive_mm", "inventory_mm", "alpha_skew_mm", "queue_preserve_mm"])
def test_repeating_the_current_forecast_changes_nothing(strategy: str, latency_ms: int) -> None:
    # The repeated forecast forces a full decision where the replay otherwise only moves the queues.
    fills = 0
    for seed in range(6):
        stream, sparse, repeated = _random_session(seed)
        cfg = MarketMakerConfig(
            strategy=strategy,
            quote_notional=300.0,
            max_inventory_notional=1_000.0,
            order_latency_ms=latency_ms,
            cancel_latency_ms=latency_ms,
            quote_refresh_ms=3_000,
            inventory_risk_aversion=1.0,
            vol_spread_mult=0.5 * (seed % 2),
        )
        a = simulate_market_maker(stream, cfg, sparse, return_fills=True)
        b = simulate_market_maker(stream, cfg, repeated, return_fills=True)

        assert a.fill_records is not None and b.fill_records is not None
        np.testing.assert_array_equal(a.fill_records.fill_ts_ms, b.fill_records.fill_ts_ms)
        np.testing.assert_array_equal(a.fill_records.fill_price, b.fill_records.fill_price)
        np.testing.assert_allclose(a.fill_records.fill_qty, b.fill_records.fill_qty, rtol=1e-9)
        assert (a.quotes_submitted, a.cancels_sent, a.hysteresis_holds) == (
            b.quotes_submitted,
            b.cancels_sent,
            b.hysteresis_holds,
        )
        assert a.hourly_pnl == pytest.approx(b.hourly_pnl)
        assert a.mean_abs_inventory_notional == pytest.approx(b.mean_abs_inventory_notional)
        fills += a.fills_total
    assert fills > 100


def test_quiet_hours_and_days_keep_their_own_pnl_buckets() -> None:
    hour = 3_600_000
    quotes = [(h * hour, 100.0, 100.1, 1.0, 1.0) for h in range(30)]
    quotes += [(29 * hour + 1, 99.0, 99.1, 1.0, 1.0)]
    stream = _make_stream(quotes, trades=[(10, 99.9, 5.0, True)])
    cfg = MarketMakerConfig(strategy="naive_mm", order_latency_ms=1, cancel_latency_ms=1)

    raw = simulate_market_maker(stream, replace(cfg, coalesce_same_price=False))
    coalesced = simulate_market_maker(stream, cfg)
    assert raw.fills_total > 0
    assert len(raw.hourly_pnl) == len(coalesced.hourly_pnl) == 30
    assert coalesced.hourly_pnl == pytest.approx(raw.hourly_pnl)
    assert coalesced.daily_pnl == pytest.approx(raw.daily_pnl)
    assert coalesced.hourly_sharpe == pytest.approx(raw.hourly_sharpe)
