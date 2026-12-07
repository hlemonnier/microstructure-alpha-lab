from __future__ import annotations

import numpy as np
import pytest

from lob_forge.market_maker import (
    AlphaSignalStream,
    MarketMakerConfig,
    RawTickStream,
    aggregate_market_maker_sessions,
    compare_mm_strategies,
    prepare_tick_stream,
    reprice_with_maker_fee,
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
