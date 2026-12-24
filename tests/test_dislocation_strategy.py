from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from lob_forge.data_pipeline import QuoteTickStream, TradeTickStream
from lob_forge.dislocation_strategy import (
    DISLOCATION_FEATURE_COLS,
    FAST_TIMING_FEATURE_COLS,
    DislocationConfig,
    ExecutableQuoteGrid,
    aggregate_dislocation_portfolio,
    align_peer_feature_strictly_causal,
    apply_study_f_bh_fdr,
    build_dislocation_feature_matrices,
    causal_ewma_deviation_zscore,
    execute_fifo_passive_unwind,
    extract_executable_quotes_at_latency,
    fit_dual_horizon_model,
    generate_walkforward_dual_predictions,
    make_dev_walkforward_folds,
    reprice_dislocation_result,
    select_threshold_on_dev_portfolio,
    simulate_dislocation_strategy,
)


def _synthetic_feature_df(n: int = 300, *, base_ts: int = 1_711_000_000_000, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ts = base_ts + np.arange(n, dtype=np.int64) * 1_000
    data: dict[str, object] = {
        "decision_time_ms": ts,
        "source_date": ["2024-03-21"] * n,
    }
    all_cols = sorted(set(FAST_TIMING_FEATURE_COLS) | set(DISLOCATION_FEATURE_COLS))
    for col in all_cols:
        if col in ("basis_dev_5m", "basis_z_5m", "basis_dev_30m", "basis_z_30m", "rel_btc_15s", "rel_btc_60s"):
            continue
        data[col] = rng.normal(0.0, 1.0, size=n).astype(np.float64)
    return pl.DataFrame(data)


def test_causal_ewma_and_feature_matrix_strict_prefix_causality() -> None:
    df_orig = _synthetic_feature_df(240, seed=11)
    btc_orig = _synthetic_feature_df(240, seed=29)
    cut = 120

    # Mutate all rows >= cut aggressively
    df_mut = df_orig.with_columns(
        [
            pl.when(pl.arange(0, pl.len()) >= cut).then(pl.col(c) + 500.0).otherwise(pl.col(c)).alias(c)
            for c in df_orig.columns
            if c not in ("decision_time_ms", "source_date")
        ]
    )
    btc_mut = btc_orig.with_columns(
        [
            pl.when(pl.arange(0, pl.len()) >= cut).then(pl.col(c) - 900.0).otherwise(pl.col(c)).alias(c)
            for c in btc_orig.columns
            if c not in ("decision_time_ms", "source_date")
        ]
    )

    xf_o, xs_o = build_dislocation_feature_matrices(df_orig, btc_reference_df=btc_orig)
    xf_m, xs_m = build_dislocation_feature_matrices(df_mut, btc_reference_df=btc_mut)

    assert xf_o.shape == (240, len(FAST_TIMING_FEATURE_COLS))
    assert xs_o.shape == (240, len(DISLOCATION_FEATURE_COLS))
    assert float(np.max(np.abs(xf_o[:cut] - xf_m[:cut]))) == 0.0
    assert float(np.max(np.abs(xs_o[:cut] - xs_m[:cut]))) == 0.0

    # Verify peer alignment uses strictly delayed timestamps (ts_peer <= ts_target - delay_ms)
    t_ts = np.array([10_000, 11_000, 12_000], dtype=np.int64)
    p_ts = np.array([9_000, 10_000, 11_000, 12_000], dtype=np.int64)
    p_val = np.array([1.0, 2.0, 3.0, 999.0], dtype=np.float64)
    aligned = align_peer_feature_strictly_causal(t_ts, p_ts, p_val, delay_ms=1_000, max_age_ms=5_000)
    np.testing.assert_allclose(aligned, np.array([1.0, 2.0, 3.0]))

    # Verify EWMA deviation at index i ignores values at j > i
    vals = np.array([1.0, 2.0, 3.0, 4.0, 1000.0], dtype=np.float64)
    dev_a, z_a = causal_ewma_deviation_zscore(vals, halflife_steps=10.0)
    dev_b, z_b = causal_ewma_deviation_zscore(np.array([1.0, 2.0, 3.0, 4.0, -9999.0]), halflife_steps=10.0)
    np.testing.assert_allclose(dev_a[:4], dev_b[:4], atol=0.0)
    np.testing.assert_allclose(z_a[:4], z_b[:4], atol=0.0)


def test_execute_fifo_passive_unwind_partial_cancel_flight_and_timeout() -> None:
    # Unwind a LONG of qty=3.0 starting at t=1000ms, order_latency=25ms -> arrives at 1025ms.
    # At 1025ms: bid=100.0, ask=100.1, ask_qty=2.0 -> limit_px=100.1, initial q_ahead=2.0.
    quotes = QuoteTickStream(
        ts_ms=np.array([900, 1020, 1500, 2020, 2060], dtype=np.int64),
        bid=np.array([100.0, 100.0, 100.0, 99.9, 99.8], dtype=np.float64),
        ask=np.array([100.1, 100.1, 100.1, 100.0, 99.9], dtype=np.float64),
        bid_qty=np.array([5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float64),
        ask_qty=np.array([2.0, 2.0, 2.0, 5.0, 5.0], dtype=np.float64),
    )
    # Trade at 1100ms: aggressive buy 2.5 at 100.1 -> clears q_ahead=2.0 and fills 0.5 passively.
    # Trade at 2015ms (inside cancel-flight window (2000, 2025]): aggressive buy 1.0 at 100.1 -> fills 1.0 in flight.
    # Remaining 1.5 times out at cancel_ack_ts=2025ms -> taker flatten at cur_bid=99.9.
    trades = TradeTickStream(
        ts_ms=np.array([1100, 2015], dtype=np.int64),
        price=np.array([100.1, 100.1], dtype=np.float64),
        qty=np.array([2.5, 1.0], dtype=np.float64),
        is_sell=np.array([False, False], dtype=np.bool_),
    )
    res = execute_fifo_passive_unwind(
        quotes,
        trades,
        start_ts_ms=1000,
        max_end_ts_ms=2000,
        side_to_close=1,
        quantity=3.0,
        order_latency_ms=25,
        cancel_latency_ms=25,
        queue_position_scale=1.0,
        cancel_ahead_fraction=0.5,
    )
    assert res.timed_out is True
    assert res.passive_filled_qty == pytest.approx(1.5, abs=1e-12)
    assert res.flight_filled_qty == pytest.approx(1.0, abs=1e-12)
    assert res.taker_filled_qty == pytest.approx(1.5, abs=1e-12)
    assert res.passive_filled_qty + res.taker_filled_qty == pytest.approx(3.0, abs=1e-12)
    assert res.passive_notional == pytest.approx(1.5 * 100.1, abs=1e-10)
    assert res.taker_notional == pytest.approx(1.5 * 99.9, abs=1e-10)
    assert res.exit_ts_ms == 2025


def test_simulate_dislocation_modes_timing_gate_accounting_and_exact_repricing() -> None:
    n = 120
    base_ts = 1_711_000_800_000  # well inside a UTC hour
    ts = base_ts + np.arange(n, dtype=np.int64) * 1_000
    dates = ["2024-03-21"] * n

    # Construct clear bullish dislocation around i=10..25 where price rebounds from 100 -> 100.40 (+40 bps)
    bid = np.full(n, 100.0, dtype=np.float64)
    ask = np.full(n, 100.02, dtype=np.float64)
    bid[20:] = 100.40
    ask[20:] = 100.42

    p60 = np.zeros(n, dtype=np.float64)
    p1 = np.zeros(n, dtype=np.float64)
    # At i=10: p60=+5.0 (bullish dislocation) but p1=-1.0 (falling knife!)
    p60[10:15] = 5.0
    p1[10:12] = -1.0  # Falling knife blocks timed_taker/timed_hybrid until i=12
    p1[12:15] = +0.5  # Timing aligns at i=12!
    # At i=22: p60 reverts to -0.5 -> triggers unwind
    p60[22:] = -0.5

    # Price drops briefly at i=10..11 (falling knife) then rebounds
    bid[10:12] = 100.10
    ask[10:12] = 100.12
    bid[12:20] = 99.95
    ask[12:20] = 99.97

    raw_q = QuoteTickStream(
        ts_ms=ts + 25,
        bid=bid,
        ask=ask,
        bid_qty=np.full(n, 10.0, dtype=np.float64),
        ask_qty=np.full(n, 10.0, dtype=np.float64),
    )
    # Aggressive buy at i=23 fills passive ask at 100.42
    raw_t = TradeTickStream(
        ts_ms=np.array([int(ts[23]) + 100], dtype=np.int64),
        price=np.array([100.42], dtype=np.float64),
        qty=np.array([500.0], dtype=np.float64),
        is_sell=np.array([False], dtype=np.bool_),
    )
    eq = extract_executable_quotes_at_latency(ts, raw_q, latency_ms=25)
    raw_by_day = {"2024-03-21": (raw_q, raw_t)}

    cfg_hyst = DislocationConfig(
        mode="hysteresis_taker", enter_threshold_bps=3.5, taker_fee_bps=1.0, maker_fee_bps=0.0, order_notional=10_000.0
    )
    cfg_timed = DislocationConfig(
        mode="timed_taker", enter_threshold_bps=3.5, taker_fee_bps=1.0, maker_fee_bps=0.0, order_notional=10_000.0
    )
    cfg_hyb = DislocationConfig(
        mode="timed_hybrid", enter_threshold_bps=3.5, taker_fee_bps=1.0, maker_fee_bps=0.0, order_notional=10_000.0
    )

    r_hyst = simulate_dislocation_strategy(
        symbol="BTCUSDT", session_dates=dates, decision_time_ms=ts, p1_bps=p1, p60_bps=p60, exec_quotes=eq, config=cfg_hyst
    )
    r_timed = simulate_dislocation_strategy(
        symbol="BTCUSDT", session_dates=dates, decision_time_ms=ts, p1_bps=p1, p60_bps=p60, exec_quotes=eq, config=cfg_timed
    )
    r_hyb = simulate_dislocation_strategy(
        symbol="BTCUSDT",
        session_dates=dates,
        decision_time_ms=ts,
        p1_bps=p1,
        p60_bps=p60,
        exec_quotes=eq,
        config=cfg_hyb,
        raw_ticks_by_day=raw_by_day,
    )

    # Anti-falling-knife check: hyst enters at i=10 (ask=100.12), timed/hybrid wait until i=12 (ask=99.97)
    assert r_hyst.n_trades == 1
    assert r_timed.n_trades == 1
    assert r_hyb.n_trades == 1
    assert r_hyst.trades[0].entry_decision_ms == int(ts[10])
    assert r_timed.trades[0].entry_decision_ms == int(ts[12])
    assert r_timed.total_net_bps > r_hyst.total_net_bps
    # Hybrid fills exit passively at ask=100.42 with 0.0bp maker fee -> strictly beats timed_taker!
    assert r_hyb.passive_exit_fraction == pytest.approx(1.0, abs=1e-12)
    assert r_hyb.total_net_bps > r_timed.total_net_bps

    # Exact accounting identity on every trade
    for res in (r_hyst, r_timed, r_hyb):
        for tr in res.trades:
            assert tr.passive_filled_qty + tr.taker_filled_qty == pytest.approx(tr.quantity, abs=1e-12)
            assert tr.net_pnl_usd == pytest.approx(tr.gross_pnl_usd - tr.entry_fee_usd - tr.exit_fee_usd, abs=1e-9)

    # Exact repricing parity vs direct re-simulation at taker=2.0bp, maker=-0.2bp
    cfg_hyb2 = DislocationConfig(
        mode="timed_hybrid", enter_threshold_bps=3.5, taker_fee_bps=2.0, maker_fee_bps=-0.2, order_notional=10_000.0
    )
    r_hyb_direct = simulate_dislocation_strategy(
        symbol="BTCUSDT",
        session_dates=dates,
        decision_time_ms=ts,
        p1_bps=p1,
        p60_bps=p60,
        exec_quotes=eq,
        config=cfg_hyb2,
        raw_ticks_by_day=raw_by_day,
    )
    r_hyb_repriced = reprice_dislocation_result(r_hyb, taker_fee_bps=2.0, maker_fee_bps=-0.2)
    assert r_hyb_repriced.total_net_bps == pytest.approx(r_hyb_direct.total_net_bps, abs=1e-10)
    assert r_hyb_repriced.total_net_pnl_usd == pytest.approx(r_hyb_direct.total_net_pnl_usd, abs=1e-8)
    assert r_hyb_repriced.daily_pnl_bps["2024-03-21"] == pytest.approx(
        r_hyb_direct.daily_pnl_bps["2024-03-21"], abs=1e-10
    )


def test_dual_horizon_walkforward_portfolio_dev_selection_and_fdr() -> None:
    rng = np.random.default_rng(123)
    days = ["2024-03-21", "2024-03-22", "2024-03-23", "2024-03-24"]
    per_day = 120
    n = len(days) * per_day
    base_ts = 1_711_000_000_000
    ts = np.concatenate([base_ts + d * 86_400_000 + np.arange(per_day, dtype=np.int64) * 1_000 for d in range(len(days))])
    date_list = [d for d in days for _ in range(per_day)]

    xf = rng.normal(0.0, 1.0, size=(n, len(FAST_TIMING_FEATURE_COLS)))
    xs = rng.normal(0.0, 1.0, size=(n, len(DISLOCATION_FEATURE_COLS)))
    yf = 0.8 * xf[:, 0] + rng.normal(0.0, 0.3, size=n)
    ys = 2.5 * xs[:, 0] + rng.normal(0.0, 0.5, size=n)

    folds = make_dev_walkforward_folds(date_list, ts, min_train_days=2, purge_ms=10_000, embargo_ms=10_000)
    assert len(folds) == 2

    p1, p60 = generate_walkforward_dual_predictions(xf, yf, xs, ys, folds)
    te_mask = np.isfinite(p1) & np.isfinite(p60)
    assert int(np.sum(te_mask)) == 2 * per_day
    assert float(np.corrcoef(p60[te_mask], ys[te_mask])[0, 1]) > 0.7

    # Also test standalone fit_dual_horizon_model
    fitted = fit_dual_horizon_model(xf[:200], yf[:200], xs[:200], ys[:200])
    pf_s, ps_s = fitted.predict(xf[200:], xs[200:])
    assert pf_s.shape == (n - 200,)
    assert ps_s.shape == (n - 200,)

    # Portfolio aggregation + dev threshold selection + BH-FDR + JSON round-trip
    bid = np.full(n, 100.0, dtype=np.float64)
    ask = np.full(n, 100.01, dtype=np.float64)
    eq = ExecutableQuoteGrid(
        decision_time_ms=ts,
        bid=bid,
        ask=ask,
        bid_qty=np.full(n, 10.0),
        ask_qty=np.full(n, 10.0),
        valid=np.ones(n, dtype=np.bool_),
    )
    te_idx = np.flatnonzero(te_mask)
    cfg_a = DislocationConfig(mode="timed_taker", enter_threshold_bps=2.5, taker_fee_bps=0.5)
    cfg_b = DislocationConfig(mode="timed_taker", enter_threshold_bps=4.0, taker_fee_bps=0.5)

    res_a_btc = simulate_dislocation_strategy(
        symbol="BTCUSDT",
        session_dates=[date_list[i] for i in te_idx],
        decision_time_ms=ts[te_idx],
        p1_bps=p1[te_idx],
        p60_bps=p60[te_idx],
        exec_quotes=ExecutableQuoteGrid(
            ts[te_idx], bid[te_idx], ask[te_idx], eq.bid_qty[te_idx], eq.ask_qty[te_idx], eq.valid[te_idx]
        ),
        config=cfg_a,
        bootstrap_n_boot=100,
    )
    res_b_btc = simulate_dislocation_strategy(
        symbol="BTCUSDT",
        session_dates=[date_list[i] for i in te_idx],
        decision_time_ms=ts[te_idx],
        p1_bps=p1[te_idx],
        p60_bps=p60[te_idx],
        exec_quotes=ExecutableQuoteGrid(
            ts[te_idx], bid[te_idx], ask[te_idx], eq.bid_qty[te_idx], eq.ask_qty[te_idx], eq.valid[te_idx]
        ),
        config=cfg_b,
        bootstrap_n_boot=100,
    )
    port_a = aggregate_dislocation_portfolio({"BTCUSDT": res_a_btc}, bootstrap_n_boot=100)
    port_b = aggregate_dislocation_portfolio({"BTCUSDT": res_b_btc}, bootstrap_n_boot=100)
    chosen_thr, chosen_port = select_threshold_on_dev_portfolio({2.5: port_a, 4.0: port_b}, min_trades=1)
    assert chosen_thr in (2.5, 4.0)
    payload = json.dumps(chosen_port.to_dict(), allow_nan=False)
    assert "portfolio_net_bps" in payload

    fdr = apply_study_f_bh_fdr([("cell_a", 0.001), ("cell_b", 0.02), ("cell_c", 0.5)], alpha=0.05)
    assert fdr["cell_a"]["rejected"] is True
    assert fdr["cell_c"]["rejected"] is False


def _oscillating_session(*, grid_ms: int, **config: object):
    n = 6 * 3_600_000 // grid_ms
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * grid_ms
    elapsed_s = np.arange(n) * grid_ms / 1_000.0
    bid = np.round(100.0 + 0.4 * np.sin(elapsed_s / 700.0), 2)
    quotes = QuoteTickStream(ts, bid, np.round(bid + 0.01, 2), np.full(n, 5.0), np.full(n, 5.0))
    p60 = 8.0 * np.sin(elapsed_s / 400.0)
    return simulate_dislocation_strategy(
        symbol="X",
        session_dates=["2024-01-01"] * n,
        decision_time_ms=ts,
        p1_bps=np.sign(p60),
        p60_bps=p60,
        exec_quotes=extract_executable_quotes_at_latency(ts, quotes, latency_ms=25),
        config=DislocationConfig(mode="timed_taker", tick_size=0.01, **config),  # type: ignore[arg-type]
        bootstrap_n_boot=50,
    )


def test_bootstrap_sharpe_uses_the_same_annualization_as_the_headline_sharpe() -> None:
    result = _oscillating_session(grid_ms=1_000)
    assert abs(result.annualized_sharpe) > 0.0
    assert result.hourly_bootstrap.sharpe == pytest.approx(result.annualized_sharpe, rel=1e-9)
    portfolio = aggregate_dislocation_portfolio({"X": result}, bootstrap_n_boot=50)
    assert portfolio.hourly_bootstrap.sharpe == pytest.approx(portfolio.annualized_sharpe, rel=1e-9)


@pytest.mark.parametrize("grid_ms", [250, 1_000, 2_000])
def test_hold_and_cooldown_limits_are_seconds_on_any_decision_grid(grid_ms: int) -> None:
    result = _oscillating_session(grid_ms=grid_ms, max_hold_s=60, cooldown_s=30, exit_threshold_bps=100.0)
    trades = result.trades
    assert len(trades) > 3
    assert {trade.hold_ms for trade in trades[:-1]} == {60_000}
    gaps = [later.entry_exec_ms - earlier.exit_ts_ms for earlier, later in zip(trades, trades[1:], strict=False)]
    assert min(gaps) == 30_000


@pytest.mark.parametrize("side_to_close", [1, -1])
def test_unwind_queue_does_not_count_traded_volume_as_cancellations(side_to_close: int) -> None:
    """100 ahead, 60 trade, the book then shows 40: exactly 40 remain ahead, not 28."""
    touch = np.array([100.0, 40.0, 40.0])
    deep = np.full(3, 500.0)
    quotes = QuoteTickStream(
        ts_ms=np.array([0, 20, 40]),
        bid=np.full(3, 99.0),
        ask=np.full(3, 100.0),
        bid_qty=deep if side_to_close == 1 else touch,
        ask_qty=touch if side_to_close == 1 else deep,
    )
    price = 100.0 if side_to_close == 1 else 99.0

    def _filled(second_trade: float) -> float:
        trades = TradeTickStream(
            np.array([10, 30]), np.full(2, price), np.array([60.0, second_trade]), np.full(2, side_to_close == -1)
        )
        return execute_fifo_passive_unwind(
            quotes, trades, start_ts_ms=0, max_end_ts_ms=50, side_to_close=side_to_close, quantity=1.0,
            order_latency_ms=0, cancel_latency_ms=0,
        ).passive_filled_qty

    assert _filled(39.0) == 0.0
    assert _filled(40.5) == pytest.approx(0.5)
    assert _filled(41.0) == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["timed_taker", "timed_hybrid"])
def test_repriced_hourly_series_matches_direct_simulation(mode: str) -> None:
    """Hourly inference is only valid if fees land in the same hour as in a direct run, open positions included."""
    n = 6 * 3_600
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * 1_000
    bid = np.round(100.0 + 0.4 * np.sin(np.arange(n) / 700.0), 2)
    quotes = QuoteTickStream(ts, bid, np.round(bid + 0.01, 2), np.full(n, 5.0), np.full(n, 5.0))
    sell = np.arange(n) % 2 == 0
    trades = TradeTickStream(ts + 400, np.where(sell, quotes.bid, quotes.ask), np.full(n, 1.0), sell)
    p60 = 8.0 * np.sin(np.arange(n) / 330.0)

    def _run(taker: float, maker: float):
        return simulate_dislocation_strategy(
            symbol="X", session_dates=["2024-01-01"] * n, decision_time_ms=ts, p1_bps=np.sign(p60), p60_bps=p60,
            exec_quotes=extract_executable_quotes_at_latency(ts, quotes, latency_ms=25),
            config=DislocationConfig(mode=mode, tick_size=0.01, taker_fee_bps=taker, maker_fee_bps=maker, max_hold_s=2_000),  # type: ignore[arg-type]
            raw_ticks_by_day={"2024-01-01": (quotes, trades)}, bootstrap_n_boot=50,
        )

    base = _run(1.0, 0.0)
    assert any(t.entry_exec_ms // 3_600_000 != t.exit_ts_ms // 3_600_000 for t in base.trades)
    direct = _run(2.0, -0.2)
    once = reprice_dislocation_result(base, taker_fee_bps=2.0, maker_fee_bps=-0.2, bootstrap_n_boot=50)
    twice = reprice_dislocation_result(
        reprice_dislocation_result(base, taker_fee_bps=0.5, maker_fee_bps=0.3, bootstrap_n_boot=50),
        taker_fee_bps=2.0, maker_fee_bps=-0.2, bootstrap_n_boot=50,
    )
    for repriced in (once, twice):
        assert repriced.hourly_pnl_bps == pytest.approx(direct.hourly_pnl_bps, abs=1e-9)
        assert repriced.hourly_hac.t_stat == pytest.approx(direct.hourly_hac.t_stat, abs=1e-9)


def _round_trip(p60_sign: int, touch_qty: float, **config: object):
    """One forecast-driven round trip at 100.00/100.01 with ``touch_qty`` displayed on both sides."""
    n = 60
    ts = 1_711_000_800_000 + np.arange(n, dtype=np.int64) * 1_000
    size = np.full(n, touch_qty)
    quotes = QuoteTickStream(ts, np.full(n, 100.0), np.full(n, 100.01), size, size)
    trades = TradeTickStream(ts, np.full(n, 100.0), np.full(n, 1.0), np.zeros(n, dtype=np.bool_))
    p60 = np.full(n, -1.0 * p60_sign)
    p60[5:20] = 9.0 * p60_sign
    return simulate_dislocation_strategy(
        symbol="X", session_dates=["2024-03-21"] * n, decision_time_ms=ts, p1_bps=np.sign(p60), p60_bps=p60,
        exec_quotes=extract_executable_quotes_at_latency(ts, quotes, latency_ms=25),
        config=DislocationConfig(**{"mode": "timed_taker", "lot_size": 0.5, **config}),  # type: ignore[arg-type]
        raw_ticks_by_day={"2024-03-21": (quotes, trades)}, bootstrap_n_boot=20,
    )


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("mode", ["timed_taker", "timed_hybrid"])
def test_entry_size_can_be_capped_at_a_share_of_the_displayed_touch(mode: str, side: int) -> None:
    whole_order = 99.5 if side == 1 else 100.0
    # By default the whole order fills at the best quote, however little is displayed there.
    assert _round_trip(side, 0.0, mode=mode).trades[0].quantity == whole_order

    capped = _round_trip(side, 41.7, mode=mode, max_entry_touch_fraction=0.5)
    trade = capped.trades[0]
    assert trade.side == side
    assert trade.quantity == 20.5  # 20.85 displayed, rounded down to whole 0.5 lots
    assert trade.entry_notional == pytest.approx(20.5 * trade.entry_price)
    assert trade.passive_filled_qty + trade.taker_filled_qty == pytest.approx(20.5)

    # Less than one lot within the cap: no fill at all, not a rounded-up lot.
    assert _round_trip(side, 0.9, mode=mode, max_entry_touch_fraction=0.5).n_trades == 0
    assert _round_trip(side, 0.0, mode=mode, max_entry_touch_fraction=1.0).n_trades == 0
    # A deep touch leaves the result exactly as it is without the cap.
    assert _round_trip(side, 1e6, mode=mode, max_entry_touch_fraction=0.5) == _round_trip(side, 1e6, mode=mode)


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5, float("nan")])
def test_entry_touch_fraction_must_be_a_positive_share(fraction: float) -> None:
    with pytest.raises(ValueError, match="max_entry_touch_fraction"):
        DislocationConfig(max_entry_touch_fraction=fraction)


@pytest.mark.parametrize("side_to_close", [1, -1])
def test_unwind_ignores_trades_already_in_the_arrival_quote(side_to_close: int) -> None:
    """The quote at arrival shows 6 left after 4 traded in that millisecond, so all 6 are still ahead."""
    touch = np.array([10.0, 6.0, 6.0])
    deep = np.full(3, 50.0)
    quotes = QuoteTickStream(
        ts_ms=np.array([0, 1_025, 3_000]),
        bid=np.full(3, 99.0),
        ask=np.full(3, 100.0),
        bid_qty=deep if side_to_close == 1 else touch,
        ask_qty=touch if side_to_close == 1 else deep,
    )
    price = 100.0 if side_to_close == 1 else 99.0

    def _filled(arrival_ms: int) -> float:
        trades = TradeTickStream(
            np.array([1_025, 2_000]), np.full(2, price), np.array([4.0, 6.0]), np.full(2, side_to_close == -1)
        )
        return execute_fifo_passive_unwind(
            quotes, trades, start_ts_ms=arrival_ms, max_end_ts_ms=2_500, side_to_close=side_to_close, quantity=2.0,
            order_latency_ms=0,
        ).passive_filled_qty

    assert _filled(1_025) == 0.0
    # An order already resting a millisecond earlier joins behind 10, and the same two trades clear exactly those.
    assert _filled(1_024) == 0.0
    # Without a quote at arrival, a trade in that millisecond is new information and does count.
    quotes = QuoteTickStream(quotes.ts_ms[::2], quotes.bid[::2], quotes.ask[::2], deep[:2], deep[:2] * 0.0 + 6.0)
    if side_to_close == -1:
        quotes = QuoteTickStream(quotes.ts_ms, quotes.bid, quotes.ask, quotes.ask_qty, quotes.bid_qty)
    assert _filled(1_025) == pytest.approx(2.0)


def test_open_position_keeps_its_mark_when_no_quote_is_fresh_at_the_hour() -> None:
    n = 7_200
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * 1_000
    bid = np.where(np.arange(n) < 1_000, 100.0, 101.0)
    p60 = np.where(np.arange(n) < 5_000, 1.0, -1.0)
    p60[900] = 9.0

    def _run(quoted: np.ndarray):
        size = np.full(int(quoted.sum()), 5.0)
        quotes = QuoteTickStream(ts[quoted], bid[quoted], bid[quoted] + 0.01, size, size)
        return simulate_dislocation_strategy(
            symbol="X", session_dates=["2024-01-01"] * n, decision_time_ms=ts, p1_bps=np.sign(p60), p60_bps=p60,
            exec_quotes=extract_executable_quotes_at_latency(ts, quotes, latency_ms=25),
            config=DislocationConfig(mode="timed_taker", max_hold_s=100_000), bootstrap_n_boot=20,
        )

    complete = _run(np.ones(n, dtype=np.bool_))
    outage = _run((np.arange(n) < 3_590) | (np.arange(n) > 3_602))
    assert complete.hourly_pnl_bps[0] > 90.0
    assert outage.hourly_pnl_bps == complete.hourly_pnl_bps
    assert outage.hourly_taker_exposure_bps == complete.hourly_taker_exposure_bps


def test_missing_spot_price_is_not_read_as_a_zero_basis() -> None:
    """The spot feed drops out only after training, while the basis usually sits at -6 bps."""
    rng = np.random.default_rng(3)
    n, n_train = 4_000, 3_000
    basis = -6.0 + rng.normal(0.0, 1.0, size=n)
    missing = (np.arange(n) >= n_train) & (np.arange(n) % 4 == 0)
    frame = _synthetic_feature_df(n).with_columns(pl.Series("spot_perp_basis_bps", np.where(missing, np.nan, basis)))
    target = -1.5 * (basis + 6.0)

    x_fast, x_slow = build_dislocation_feature_matrices(frame)
    model = fit_dual_horizon_model(
        x_fast[:n_train], target[:n_train], x_slow[:n_train], target[:n_train], slow_ridge_alpha=1.0
    )
    p1, p60 = model.predict(x_fast[n_train:], x_slow[n_train:])
    unknown = missing[n_train:]
    assert np.all(np.isfinite(p1)) and np.all(np.isfinite(p60))
    # Read as zero, the basis would look 6 standard deviations rich and forecast a fall of several bps.
    assert float(np.max(np.abs(p60[unknown]))) < 0.5
    assert float(np.corrcoef(p60[~unknown], target[n_train:][~unknown])[0, 1]) > 0.99


@pytest.mark.parametrize("grid_ms", [250, 1_000, 5_000])
def test_basis_half_life_is_in_seconds_on_any_decision_grid(grid_ms: int) -> None:
    n = 1_200_000 // grid_ms
    elapsed_ms = np.arange(n, dtype=np.int64) * grid_ms
    frame = _synthetic_feature_df(n).with_columns(
        pl.Series("decision_time_ms", elapsed_ms),
        pl.Series("spot_perp_basis_bps", np.where(elapsed_ms >= 600_000, 10.0, 0.0)),
    )
    _, x_slow = build_dislocation_feature_matrices(frame, basis_fast_halflife_s=300.0)
    one_half_life_later = x_slow[900_000 // grid_ms, DISLOCATION_FEATURE_COLS.index("basis_dev_5m")]
    assert one_half_life_later == pytest.approx(5.0, abs=1e-6)


def test_idle_hours_are_still_booked_and_late_signals_still_trade() -> None:
    n = 4 * 3_600
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * 1_000
    size = np.full(n, 5.0)
    quotes = QuoteTickStream(ts, np.full(n, 100.0), np.full(n, 100.01), size, size)
    p60 = np.zeros(n)
    p60[2 * 3_600 + 10] = 9.0

    def _run(forecast: np.ndarray):
        return simulate_dislocation_strategy(
            symbol="X", session_dates=["2024-01-01"] * n, decision_time_ms=ts, p1_bps=forecast, p60_bps=forecast,
            exec_quotes=extract_executable_quotes_at_latency(ts, quotes, latency_ms=25),
            config=DislocationConfig(mode="timed_taker"), bootstrap_n_boot=20,
        )

    first_hour = int(ts[0] // 3_600_000)
    idle, active = _run(np.zeros(n)), _run(p60)
    assert idle.hourly_epochs == active.hourly_epochs == tuple(range(first_hour, first_hour + 4))
    assert idle.hourly_pnl_bps == (0.0, 0.0, 0.0, 0.0)
    assert [trade.entry_decision_ms for trade in active.trades] == [int(ts[2 * 3_600 + 10])]
    assert [pnl != 0.0 for pnl in active.hourly_pnl_bps] == [False, False, True, False]
