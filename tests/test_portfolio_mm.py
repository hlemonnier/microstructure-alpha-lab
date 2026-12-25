from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from lob_forge.market_maker import (
    AlphaSignalStream,
    MarketMakerConfig,
    RawTickStream,
    prepare_tick_stream,
    simulate_market_maker,
)
from lob_forge.portfolio_mm import (
    PortfolioMMConfig,
    PortfolioMMResult,
    aggregate_portfolio_mm_sessions,
    compare_portfolio_mm_modes,
    estimate_causal_betas,
    reprice_portfolio_with_maker_fee,
    resolve_asset_config,
    simulate_portfolio_market_maker,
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


def _build_correlated_macro_scenario(
    *,
    start_ts_ms: int = 1_711_324_800_000,  # 2024-03-25T00:00:00Z
    n_steps: int = 180,
    step_ms: int = 120_000,  # 2 minutes per macro step -> 6 hours total
    seed: int = 7,
) -> tuple[dict[str, RawTickStream], dict[str, AlphaSignalStream]]:
    """Build synchronized 3-asset (BTC/ETH/SOL) macro-shock waves where correlated drops pick off bids."""
    rng = np.random.default_rng(seed)

    # True market betas relative to BTC
    true_betas = {"BTCUSDT": 1.0, "ETHUSDT": 1.2, "SOLUSDT": 1.5}
    base_prices = {"BTCUSDT": 65_000.0, "ETHUSDT": 3_400.0, "SOLUSDT": 180.0}
    tick_sizes = {"BTCUSDT": 0.1, "ETHUSDT": 0.01, "SOLUSDT": 0.001}
    base_depths = {"BTCUSDT": 5.0, "ETHUSDT": 40.0, "SOLUSDT": 500.0}

    # Correlated macro return regimes: sharp sell-off waves + partial rebounds + secondary drops.
    btc_rets = np.zeros(n_steps, dtype=np.float64)
    for i in range(1, n_steps):
        phase = i % 30
        if 3 <= phase <= 11:
            btc_rets[i] = -0.0035 + rng.normal(0.0, 0.0004)  # Correlated macro sell-off wave
        elif 15 <= phase <= 21:
            btc_rets[i] = +0.0020 + rng.normal(0.0, 0.0004)  # Partial rebound
        else:
            btc_rets[i] = rng.normal(0.0, 0.0006)

    streams: dict[str, RawTickStream] = {}
    signals: dict[str, AlphaSignalStream] = {}

    for sym_idx, sym in enumerate(("BTCUSDT", "ETHUSDT", "SOLUSDT")):
        beta = true_betas[sym]
        px = base_prices[sym]
        tick = tick_sizes[sym]
        depth = base_depths[sym]
        half_spread = 2.0 * tick

        quotes: list[tuple[int, float, float, float, float]] = []
        trades: list[tuple[int, float, float, bool]] = []
        sig_ts: list[int] = []
        sig_alpha: list[float] = []
        sig_vol: list[float] = []

        for i in range(n_steps):
            t_base = start_ts_ms + i * step_ms + sym_idx * 5
            idio = rng.normal(0.0, 0.0002) if sym != "BTCUSDT" else 0.0
            bid = round((px - half_spread) / tick) * tick
            ask = round((px + half_spread) / tick) * tick
            if ask <= bid:
                ask = round((bid + tick) / tick) * tick

            # Initial quote + intermediate unchanged-price size fluctuation + follow-up quote
            quotes.append((t_base, bid, ask, depth, depth))
            quotes.append((t_base + 50, bid, ask, depth * 0.7, depth * 0.8))

            # During correlated sell-offs, aggressive sellers sweep bids on ALL 3 assets BEFORE
            # prices step down smoothly (realistic adverse selection without artificial gap teleports).
            if btc_rets[i] < -0.0015:
                sweep_qty = depth * 1.6
                trades.append((t_base + 400, bid, sweep_qty, True))
                quotes.append((t_base + 450, bid, ask, depth * 0.4, depth))
            elif btc_rets[i] > 0.0012:
                sweep_qty = depth * 1.4
                trades.append((t_base + 400, ask, sweep_qty, False))
                quotes.append((t_base + 450, bid, ask, depth, depth * 0.4))
            else:
                # Two-way balanced flow
                trades.append((t_base + 400, bid, depth * 1.2, True))
                trades.append((t_base + 800, ask, depth * 1.2, False))

            # Update price for the NEXT step using small smooth increments so resting quotes
            # reflect real directional inventory drawdown rather than single-tick cross teleports.
            next_ret = beta * btc_rets[i] + idio
            px_next = max(10.0 * tick, round((px * (1.0 + next_ret)) / tick) * tick)
            # Emit 4 intermediate drift quotes between steps so quotes refresh cleanly as price moves
            for sub in range(1, 4):
                sub_px = round((px + (px_next - px) * (sub / 4.0)) / tick) * tick
                sub_bid = round((sub_px - half_spread) / tick) * tick
                sub_ask = round((sub_px + half_spread) / tick) * tick
                if sub_ask <= sub_bid:
                    sub_ask = round((sub_bid + tick) / tick) * tick
                quotes.append((t_base + 1_000 + sub * 500, sub_bid, sub_ask, depth, depth))
            px = px_next

            sig_ts.append(t_base + 200)
            sig_alpha.append(float(rng.normal(0.0, 0.15)))
            sig_vol.append(8.0)

        streams[sym] = _make_stream(quotes, trades)
        signals[sym] = AlphaSignalStream(
            signal_ts_ms=np.asarray(sig_ts, dtype=np.int64),
            alpha_bps=np.asarray(sig_alpha, dtype=np.float64),
            vol_bps=np.asarray(sig_vol, dtype=np.float64),
        )

    return streams, signals


def test_estimate_causal_betas_exact_ols_and_strict_prefix_causality() -> None:
    rng = np.random.default_rng(123)
    n_pts = 120
    dt = 1_000
    ts = np.arange(0, n_pts * dt, dt, dtype=np.int64)
    r_btc = rng.normal(0.0, 0.002, size=n_pts - 1)

    # Exact linear mid-return relationships prior to cutoff = 80_000 ms
    btc_mid = 50_000.0 * np.concatenate(([1.0], np.cumprod(1.0 + r_btc)))
    eth_mid = 3_000.0 * np.concatenate(([1.0], np.cumprod(1.0 + 1.25 * r_btc)))
    sol_mid = 150.0 * np.concatenate(([1.0], np.cumprod(1.0 + 1.75 * r_btc)))

    def _to_stream(mids: NDArray[np.float64], spread: float) -> RawTickStream:
        return RawTickStream(
            quote_ts_ms=ts.copy(),
            bid=(mids - 0.5 * spread).copy(),
            ask=(mids + 0.5 * spread).copy(),
            bid_qty=np.full(len(mids), 10.0, dtype=np.float64),
            ask_qty=np.full(len(mids), 10.0, dtype=np.float64),
            trade_ts_ms=np.empty(0, dtype=np.int64),
            trade_price=np.empty(0, dtype=np.float64),
            trade_qty=np.empty(0, dtype=np.float64),
            trade_is_sell=np.empty(0, dtype=np.bool_),
        )

    base_streams = {
        "BTCUSDT": _to_stream(btc_mid, 0.2),
        "ETHUSDT": _to_stream(eth_mid, 0.02),
        "SOLUSDT": _to_stream(sol_mid, 0.002),
    }

    cutoff = 80_000
    est = estimate_causal_betas(
        base_streams,
        hedge_symbol="BTCUSDT",
        return_interval_ms=dt,
        cutoff_ts_ms=cutoff,
    )
    assert est.betas["BTCUSDT"] == pytest.approx(1.0, abs=1e-12)
    assert est.betas["ETHUSDT"] == pytest.approx(1.25, abs=1e-9)
    assert est.betas["SOLUSDT"] == pytest.approx(1.75, abs=1e-9)
    assert est.r_squared["ETHUSDT"] == pytest.approx(1.0, abs=1e-9)
    assert est.correlations["SOLUSDT"] == pytest.approx(1.0, abs=1e-9)
    assert est.train_end_ts_ms is not None and est.train_end_ts_ms < cutoff

    # Mutate ALL quotes at ts >= cutoff violently -> estimate MUST be bit-for-bit invariant!
    eth_mut = eth_mid.copy()
    sol_mut = sol_mid.copy()
    btc_mut = btc_mid.copy()
    post = ts >= cutoff
    btc_mut[post] *= 2.5
    eth_mut[post] *= 0.25
    sol_mut[post] *= 0.10
    mutated_streams = {
        "BTCUSDT": _to_stream(btc_mut, 0.2),
        "ETHUSDT": _to_stream(eth_mut, 0.02),
        "SOLUSDT": _to_stream(sol_mut, 0.002),
    }
    est_mut = estimate_causal_betas(
        mutated_streams,
        hedge_symbol="BTCUSDT",
        return_interval_ms=dt,
        cutoff_ts_ms=cutoff,
    )
    assert est_mut.betas == est.betas
    assert est_mut.r_squared == est.r_squared
    assert est_mut.correlations == est.correlations
    assert est_mut.n_observations == est.n_observations

    # Multi-session pooling must ignore artificial overnight gaps between sessions.
    sess2_ts = ts + 86_400_000
    sess2 = {
        "BTCUSDT": RawTickStream(
            quote_ts_ms=sess2_ts,
            bid=btc_mid * 1.5 - 0.1,
            ask=btc_mid * 1.5 + 0.1,
            bid_qty=np.full(len(ts), 10.0),
            ask_qty=np.full(len(ts), 10.0),
            trade_ts_ms=np.empty(0, dtype=np.int64),
            trade_price=np.empty(0, dtype=np.float64),
            trade_qty=np.empty(0, dtype=np.float64),
            trade_is_sell=np.empty(0, dtype=np.bool_),
        ),
        "ETHUSDT": RawTickStream(
            quote_ts_ms=sess2_ts,
            bid=eth_mid * 0.5 - 0.01,  # Deliberate huge opposite overnight jump!
            ask=eth_mid * 0.5 + 0.01,
            bid_qty=np.full(len(ts), 10.0),
            ask_qty=np.full(len(ts), 10.0),
            trade_ts_ms=np.empty(0, dtype=np.int64),
            trade_price=np.empty(0, dtype=np.float64),
            trade_qty=np.empty(0, dtype=np.float64),
            trade_is_sell=np.empty(0, dtype=np.bool_),
        ),
    }
    pooled = estimate_causal_betas(
        [{"BTCUSDT": base_streams["BTCUSDT"], "ETHUSDT": base_streams["ETHUSDT"]}, sess2],
        hedge_symbol="BTCUSDT",
        return_interval_ms=dt,
    )
    assert pooled.betas["ETHUSDT"] == pytest.approx(1.25, abs=1e-9)
    assert pooled.n_observations["ETHUSDT"] == 2 * (n_pts - 1)
    assert json.dumps(pooled.to_dict())


@pytest.mark.parametrize("coalesce", [False, True])
def test_isolated_mm_matches_independent_single_asset_runs_exactly(coalesce: bool) -> None:
    streams, signals = _build_correlated_macro_scenario(n_steps=45, step_ms=60_000, seed=19)
    base_mm = MarketMakerConfig(
        strategy="alpha_skew_mm",
        quote_notional=5_000.0,
        max_inventory_notional=20_000.0,
        maker_fee_bps=0.2,
        taker_fee_bps=2.0,
        order_latency_ms=25,
        cancel_latency_ms=25,
        queue_position_scale=0.5,
        cancel_ahead_fraction=0.5,
        quote_refresh_ms=250,
        inventory_skew_bps=2.0,
        alpha_skew_weight=1.0,
        alpha_cancel_threshold_bps=0.35,
        markout_horizons_ms=(100, 1000),
        initial_capital=50_000.0,
        flatten_at_end=True,
        coalesce_same_price=coalesce,
    )
    port_cfg = PortfolioMMConfig(
        mode="isolated_mm",
        hedge_symbol="BTCUSDT",
        base_config=base_mm,
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01, "SOLUSDT": 0.001},
        asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001, "SOLUSDT": 1.0},
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2, "SOLUSDT": 1.5},
        initial_capital=150_000.0,
        flatten_at_end=True,
        coalesce_same_price=coalesce,
    )

    port_res = simulate_portfolio_market_maker(streams, port_cfg, signals=signals, return_fills=True)
    assert port_res.hedge_trade_count == 0
    assert port_res.total_hedge_cost_usd == 0.0
    assert port_res.hedge_gross_mtm_pnl_usd == 0.0

    for sym, stream in streams.items():
        single_cfg = resolve_asset_config(port_cfg, sym)
        single = simulate_market_maker(stream, single_cfg, signals=signals[sym], return_fills=True)
        asset = port_res.asset_results[sym]

        assert asset.fills_total == single.fills_total
        assert asset.bid_fills == single.bid_fills
        assert asset.ask_fills == single.ask_fills
        assert asset.quotes_submitted == single.quotes_submitted
        assert asset.quotes_activated == single.quotes_activated
        assert asset.post_only_rejections == single.post_only_rejections
        assert asset.cancels_sent == single.cancels_sent
        assert asset.adverse_cancels_sent == single.adverse_cancels_sent
        assert asset.fills_during_cancel_flight == single.fills_during_cancel_flight
        assert asset.turnover_notional == pytest.approx(single.turnover_notional, abs=1e-9)
        assert asset.total_fees_usd == pytest.approx(single.total_fees_usd, abs=1e-9)
        assert asset.spread_pnl_usd == pytest.approx(single.spread_pnl_usd, abs=1e-9)
        assert asset.inventory_pnl_usd == pytest.approx(single.inventory_pnl_usd, abs=1e-9)
        assert asset.gross_mtm_pnl_usd == pytest.approx(single.gross_mtm_pnl_usd, abs=1e-9)
        assert asset.net_mtm_pnl_usd == pytest.approx(single.net_mtm_pnl_usd, abs=1e-9)
        assert asset.flatten_cost_usd == pytest.approx(single.flatten_cost_usd, abs=1e-9)
        assert asset.net_flattened_pnl_usd == pytest.approx(single.net_flattened_pnl_usd, abs=1e-9)
        assert asset.final_inventory_qty == pytest.approx(single.final_inventory_qty, abs=1e-12)
        assert asset.max_drawdown_usd == pytest.approx(single.max_drawdown_usd, abs=1e-9)
        assert asset.daily_pnl == pytest.approx(single.daily_pnl, abs=1e-9)
        assert asset.hourly_pnl == pytest.approx(single.hourly_pnl, abs=1e-9)
        assert asset.markout_bps == pytest.approx(single.markout_bps, abs=1e-9)
        assert asset.realized_spread_bps == pytest.approx(single.realized_spread_bps, abs=1e-9)
        assert asset.fill_records is not None and single.fill_records is not None
        np.testing.assert_array_equal(asset.fill_records.fill_ts_ms, single.fill_records.fill_ts_ms)
        np.testing.assert_array_equal(asset.fill_records.fill_side, single.fill_records.fill_side)
        np.testing.assert_allclose(asset.fill_records.fill_price, single.fill_records.fill_price, atol=1e-12)
        np.testing.assert_allclose(asset.fill_records.fill_qty, single.fill_records.fill_qty, atol=1e-12)


@pytest.mark.parametrize("flatten_at_end", [True, False])
def test_exact_pnl_fee_hedge_and_flatten_accounting_identities(flatten_at_end: bool) -> None:
    streams, signals = _build_correlated_macro_scenario(n_steps=90, step_ms=120_000, seed=42)
    base_mm = MarketMakerConfig(
        strategy="alpha_skew_mm",
        quote_notional=6_000.0,
        max_inventory_notional=24_000.0,
        maker_fee_bps=0.4,
        taker_fee_bps=2.0,
        order_latency_ms=25,
        cancel_latency_ms=25,
        queue_position_scale=0.5,
        cancel_ahead_fraction=0.5,
        quote_refresh_ms=250,
        inventory_skew_bps=2.5,
        alpha_skew_weight=1.0,
        alpha_cancel_threshold_bps=0.4,
        markout_horizons_ms=(100, 1000),
    )
    base_cfg = PortfolioMMConfig(
        mode="portfolio_btc_hedge_mm",
        hedge_symbol="BTCUSDT",
        base_config=base_mm,
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01, "SOLUSDT": 0.001},
        asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001, "SOLUSDT": 1.0},
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2, "SOLUSDT": 1.5},
        local_inv_weight=0.5,
        portfolio_delta_weight=0.5,
        max_portfolio_beta_delta_usd=18_000.0,
        hedge_trigger_usd=6_000.0,
        hedge_target_usd=0.0,
        hedge_cooldown_ms=1_000,
        hedge_taker_fee_bps=2.0,
        initial_capital=150_000.0,
        flatten_at_end=flatten_at_end,
    )

    results = compare_portfolio_mm_modes(streams, signals, base_config=base_cfg, return_fills=True)
    assert results["portfolio_btc_hedge_mm"].hedge_trade_count > 0

    for mode, res in results.items():
        # Per-asset passive MM identities
        sum_asset_gross = sum(r.gross_mtm_pnl_usd for r in res.asset_results.values())
        sum_maker_fees = sum(r.total_fees_usd for r in res.asset_results.values())
        assert res.total_mm_gross_mtm_pnl_usd == pytest.approx(sum_asset_gross, abs=1e-9)
        assert res.total_maker_fees_usd == pytest.approx(sum_maker_fees, abs=1e-9)
        for r in res.asset_results.values():
            assert r.spread_pnl_usd + r.inventory_pnl_usd == pytest.approx(r.gross_mtm_pnl_usd, abs=1e-9)
            assert r.gross_mtm_pnl_usd - r.total_fees_usd == pytest.approx(r.net_mtm_pnl_usd, abs=1e-9)
            assert r.net_mtm_pnl_usd - r.flatten_cost_usd == pytest.approx(r.net_flattened_pnl_usd, abs=1e-9)

        # Portfolio-level exact accounting identities
        assert res.total_gross_mtm_pnl_usd == pytest.approx(
            sum_asset_gross + res.hedge_gross_mtm_pnl_usd,
            abs=1e-9,
        )
        assert res.total_hedge_cost_usd == pytest.approx(
            res.hedge_spread_cost_usd + res.hedge_fee_usd,
            abs=1e-9,
        )
        assert res.total_net_mtm_pnl_usd == pytest.approx(
            res.total_gross_mtm_pnl_usd - res.total_maker_fees_usd - res.total_hedge_cost_usd,
            abs=1e-9,
        )
        if not flatten_at_end:
            assert res.total_flatten_cost_usd == 0.0
        assert res.total_net_flattened_pnl_usd == pytest.approx(
            res.total_gross_mtm_pnl_usd
            - res.total_maker_fees_usd
            - res.total_hedge_cost_usd
            - res.total_flatten_cost_usd,
            abs=1e-9,
        )
        assert res.total_net_pnl_usd == pytest.approx(res.total_net_flattened_pnl_usd, abs=1e-12)

        if mode != "portfolio_btc_hedge_mm":
            assert res.hedge_trade_count == 0
            assert res.hedge_gross_mtm_pnl_usd == 0.0
            assert res.total_hedge_cost_usd == 0.0
            assert sum_asset_gross - res.total_maker_fees_usd - res.total_flatten_cost_usd == pytest.approx(
                res.total_net_flattened_pnl_usd,
                abs=1e-9,
            )

        # Daily and hourly PnL bucket conservation
        assert sum(res.portfolio_daily_pnl.values()) == pytest.approx(res.total_net_flattened_pnl_usd, abs=1e-8)
        assert sum(res.portfolio_hourly_pnl) == pytest.approx(res.total_net_flattened_pnl_usd, abs=1e-8)

        # Exact post-hoc maker fee tier repricing
        repriced = reprice_portfolio_with_maker_fee(res, maker_fee_bps=-0.2)
        expected_maker_fees = res.total_mm_turnover_usd * (-0.2) / 10_000.0
        assert repriced.total_maker_fees_usd == pytest.approx(expected_maker_fees, abs=1e-9)
        assert repriced.total_net_flattened_pnl_usd == pytest.approx(
            res.total_gross_mtm_pnl_usd
            - expected_maker_fees
            - res.total_hedge_cost_usd
            - res.total_flatten_cost_usd,
            abs=1e-9,
        )
        assert sum(repriced.portfolio_daily_pnl.values()) == pytest.approx(
            repriced.total_net_flattened_pnl_usd,
            abs=1e-8,
        )
        assert sum(repriced.portfolio_hourly_pnl) == pytest.approx(
            repriced.total_net_flattened_pnl_usd,
            abs=1e-8,
        )


def test_correlated_macro_shock_beta_skew_and_btc_hedge_strictly_reduce_risk() -> None:
    streams, signals = _build_correlated_macro_scenario(n_steps=180, step_ms=120_000, seed=7)
    base_mm = MarketMakerConfig(
        strategy="inventory_mm",
        quote_notional=8_000.0,
        max_inventory_notional=32_000.0,
        maker_fee_bps=0.0,
        taker_fee_bps=2.0,
        order_latency_ms=25,
        cancel_latency_ms=25,
        queue_position_scale=0.3,
        cancel_ahead_fraction=0.5,
        quote_refresh_ms=250,
        inventory_skew_bps=3.0,
        markout_horizons_ms=(100, 1000),
    )
    base_cfg = PortfolioMMConfig(
        mode="portfolio_btc_hedge_mm",
        hedge_symbol="BTCUSDT",
        base_config=base_mm,
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01, "SOLUSDT": 0.001},
        asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001, "SOLUSDT": 1.0},
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2, "SOLUSDT": 1.5},
        local_inv_weight=0.4,
        portfolio_delta_weight=0.6,
        max_portfolio_beta_delta_usd=20_000.0,
        hedge_trigger_usd=8_000.0,
        hedge_target_usd=0.0,
        hedge_cooldown_ms=1_000,
        hedge_taker_fee_bps=2.0,
        initial_capital=150_000.0,
        flatten_at_end=True,
    )

    comp = compare_portfolio_mm_modes(streams, signals, base_config=base_cfg, return_fills=True)
    iso = comp["isolated_mm"]
    skew = comp["portfolio_beta_skew_mm"]
    hedged = comp["portfolio_btc_hedge_mm"]

    # Sanity: isolated accumulates substantial correlated exposure and drawdown during macro shocks
    assert iso.peak_abs_net_beta_delta_usd > 30_000.0
    assert iso.portfolio_max_drawdown_usd > 200.0
    assert iso.beta_delta_reduction_pct == pytest.approx(0.0, abs=1e-12)
    assert iso.drawdown_reduction_pct == pytest.approx(0.0, abs=1e-12)

    # Portfolio beta-skew strictly reduces peak net beta delta and max drawdown without taker hedges
    assert skew.hedge_trade_count == 0
    assert skew.peak_abs_net_beta_delta_usd < iso.peak_abs_net_beta_delta_usd
    assert skew.mean_abs_net_beta_delta_usd < iso.mean_abs_net_beta_delta_usd
    assert skew.portfolio_max_drawdown_usd < iso.portfolio_max_drawdown_usd
    assert skew.beta_delta_reduction_pct is not None and skew.beta_delta_reduction_pct > 25.0
    assert skew.drawdown_reduction_pct is not None and skew.drawdown_reduction_pct > 20.0

    # BTC-hedged MM executes taker hedges and strictly cuts net beta delta, drawdown, and PnL variance
    assert hedged.hedge_trade_count > 0
    assert hedged.total_hedge_cost_usd > 0.0
    assert hedged.peak_abs_net_beta_delta_usd < iso.peak_abs_net_beta_delta_usd
    assert hedged.mean_abs_net_beta_delta_usd < skew.mean_abs_net_beta_delta_usd
    assert hedged.portfolio_max_drawdown_usd < skew.portfolio_max_drawdown_usd
    assert hedged.beta_delta_reduction_pct is not None and hedged.beta_delta_reduction_pct > 40.0
    assert hedged.drawdown_reduction_pct is not None and hedged.drawdown_reduction_pct > 40.0
    assert hedged.pnl_variance_reduction_pct is not None and hedged.pnl_variance_reduction_pct > 30.0


@pytest.mark.parametrize("coalesce", [False, True])
@pytest.mark.parametrize("mode", ["isolated_mm", "portfolio_beta_skew_mm", "portfolio_btc_hedge_mm"])
def test_strict_prefix_causality_under_future_tick_mutation(coalesce: bool, mode: str) -> None:
    streams, signals = _build_correlated_macro_scenario(n_steps=60, step_ms=10_000, seed=11)
    cutoff_ts = int(streams["BTCUSDT"].quote_ts_ms[len(streams["BTCUSDT"].quote_ts_ms) // 2])

    # Violently mutate quotes, trades, and signals strictly AFTER cutoff_ts across ALL 3 assets.
    mutated_streams: dict[str, RawTickStream] = {}
    mutated_signals: dict[str, AlphaSignalStream] = {}
    for sym, st in streams.items():
        q_post = st.quote_ts_ms > cutoff_ts
        bid_m = st.bid.copy()
        ask_m = st.ask.copy()
        bq_m = st.bid_qty.copy()
        aq_m = st.ask_qty.copy()
        bid_m[q_post] *= 0.4
        ask_m[q_post] = bid_m[q_post] * 1.01
        bq_m[q_post] = 0.01
        aq_m[q_post] = 0.01

        t_post = st.trade_ts_ms > cutoff_ts
        tp_m = st.trade_price.copy()
        tq_m = st.trade_qty.copy()
        tp_m[t_post] *= 0.4
        tq_m[t_post] *= 50.0

        mutated_streams[sym] = RawTickStream(
            quote_ts_ms=st.quote_ts_ms.copy(),
            bid=bid_m,
            ask=ask_m,
            bid_qty=bq_m,
            ask_qty=aq_m,
            trade_ts_ms=st.trade_ts_ms.copy(),
            trade_price=tp_m,
            trade_qty=tq_m,
            trade_is_sell=st.trade_is_sell.copy(),
        )

        sig = signals[sym]
        s_post = sig.signal_ts_ms > cutoff_ts
        alpha_m = sig.alpha_bps.copy()
        alpha_m[s_post] = -25.0
        mutated_signals[sym] = AlphaSignalStream(
            signal_ts_ms=sig.signal_ts_ms.copy(),
            alpha_bps=alpha_m,
            vol_bps=None if sig.vol_bps is None else sig.vol_bps.copy(),
        )

    cfg = PortfolioMMConfig(
        mode=mode,
        hedge_symbol="BTCUSDT",
        base_config=MarketMakerConfig(
            strategy="alpha_skew_mm",
            quote_notional=6_000.0,
            max_inventory_notional=24_000.0,
            order_latency_ms=25,
            cancel_latency_ms=25,
            queue_position_scale=0.5,
            cancel_ahead_fraction=0.5,
            quote_refresh_ms=250,
            coalesce_same_price=coalesce,
        ),
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01, "SOLUSDT": 0.001},
        asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001, "SOLUSDT": 1.0},
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2, "SOLUSDT": 1.5},
        hedge_trigger_usd=6_000.0,
        hedge_cooldown_ms=1_000,
        coalesce_same_price=coalesce,
    )

    res_orig = simulate_portfolio_market_maker(streams, cfg, signals=signals, return_fills=True)
    res_mut = simulate_portfolio_market_maker(mutated_streams, cfg, signals=mutated_signals, return_fills=True)

    # Every passive fill at or before cutoff_ts across all 3 assets must be bit-for-bit identical!
    for sym in streams:
        f_orig = res_orig.asset_results[sym].fill_records
        f_mut = res_mut.asset_results[sym].fill_records
        assert f_orig is not None and f_mut is not None
        m_o = f_orig.fill_ts_ms <= cutoff_ts
        m_m = f_mut.fill_ts_ms <= cutoff_ts
        np.testing.assert_array_equal(f_orig.fill_ts_ms[m_o], f_mut.fill_ts_ms[m_m])
        np.testing.assert_array_equal(f_orig.fill_side[m_o], f_mut.fill_side[m_m])
        np.testing.assert_array_equal(f_orig.fill_price[m_o], f_mut.fill_price[m_m])
        np.testing.assert_array_equal(f_orig.fill_qty[m_o], f_mut.fill_qty[m_m])

    # Every BTC hedge execution at or before cutoff_ts must be bit-for-bit identical!
    h_orig = res_orig.hedge_fills
    h_mut = res_mut.hedge_fills
    assert h_orig is not None and h_mut is not None
    hm_o = h_orig.exec_ts_ms <= cutoff_ts
    hm_m = h_mut.exec_ts_ms <= cutoff_ts
    np.testing.assert_array_equal(h_orig.submit_ts_ms[hm_o], h_mut.submit_ts_ms[hm_m])
    np.testing.assert_array_equal(h_orig.exec_ts_ms[hm_o], h_mut.exec_ts_ms[hm_m])
    np.testing.assert_array_equal(h_orig.side[hm_o], h_mut.side[hm_m])
    np.testing.assert_array_equal(h_orig.exec_price[hm_o], h_mut.exec_price[hm_m])
    np.testing.assert_array_equal(h_orig.qty[hm_o], h_mut.qty[hm_m])


def test_hedge_latency_cooldown_and_book_walking_realism() -> None:
    # Deterministic timeline:
    # - t=0: BTC @ 50000.0 / 50002.0 (depth 10.0), ETH @ 2500.0 / 2500.2 (depth 0.0 so instant FIFO fill).
    # - t=100: Sell trade fills ETH bid for $10,000 long -> I_net = +$12,000 (beta_ETH=1.2) > trigger ($7,500).
    #   Hedge MUST submit at t=100 and execute at t=125 (order_latency_ms=25), NEVER at t=100!
    # - Between t=100 and t=125, BTC ticks down to 49999.0 / 50001.0 at t=120 (without crossing BTC's resting bid
    #   at 50000.0 since ask=50001.0 > 50000.0) -> hedge MUST fill at 49999.0 (not 50000.0)!
    # - t=300 (inside 500ms cooldown): another ETH bid fill pushes I_net > $7,500 -> MUST wait until t=600!
    # - t=600 (cooldown expires): second hedge submits at t=600 and executes at t=625 against 49998.0!
    btc_deep = _make_stream(
        quotes=[
            (0, 50_000.0, 50_002.0, 10.0, 10.0),
            (100, 50_000.0, 50_002.0, 10.0, 10.0),
            (120, 49_999.0, 50_001.0, 10.0, 10.0),
            (300, 49_999.0, 50_001.0, 10.0, 10.0),
            (600, 49_998.0, 50_000.0, 10.0, 10.0),
            (700, 49_998.0, 50_000.0, 10.0, 10.0),
        ],
        trades=[],
    )
    eth_stream = _make_stream(
        quotes=[
            (0, 2_500.0, 2_500.2, 0.0, 0.0),
            (100, 2_500.0, 2_500.2, 0.0, 0.0),
            (200, 2_490.0, 2_490.2, 0.0, 0.0),
            (300, 2_490.0, 2_490.2, 0.0, 0.0),
            (700, 2_480.0, 2_480.2, 0.0, 0.0),
        ],
        trades=[
            (100, 2_499.0, 10.0, True),  # Trade-through fills ETH bid #1 (~$10k)
            (300, 2_489.0, 10.0, True),  # Trade-through fills ETH bid #2 (~$10k)
        ],
    )

    cfg = PortfolioMMConfig(
        mode="portfolio_btc_hedge_mm",
        hedge_symbol="BTCUSDT",
        base_config=MarketMakerConfig(
            strategy="inventory_mm",
            quote_notional=10_000.0,
            max_inventory_notional=30_000.0,
            order_latency_ms=25,
            cancel_latency_ms=25,
            quote_refresh_ms=50,
            inventory_skew_bps=0.0,
        ),
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01},
        asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001},
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2},
        local_inv_weight=0.0,
        portfolio_delta_weight=0.0,
        max_portfolio_beta_delta_usd=50_000.0,
        hedge_trigger_usd=7_500.0,
        hedge_target_usd=0.0,
        hedge_cooldown_ms=500,
        hedge_taker_fee_bps=2.0,
        coalesce_same_price=True,
    )

    res_deep = simulate_portfolio_market_maker({"BTCUSDT": btc_deep, "ETHUSDT": eth_stream}, cfg, return_fills=True)
    hf = res_deep.hedge_fills
    assert hf is not None
    assert len(hf.exec_ts_ms) == 2

    # First hedge: triggered at t=100, executed strictly at t=125 against t=120 BTC bid=49999.0
    assert int(hf.submit_ts_ms[0]) == 100
    assert int(hf.exec_ts_ms[0]) == 125
    assert int(hf.side[0]) == -1
    assert float(hf.exec_price[0]) == pytest.approx(49_999.0, abs=1e-9)
    assert abs(float(hf.net_beta_delta_before_usd[0])) > 7_500.0
    assert abs(float(hf.net_beta_delta_after_usd[0])) < 500.0

    # Second hedge: blocked during cooldown at t=300, wakes exactly at t=100+500=600, executes at t=625!
    assert int(hf.submit_ts_ms[1]) == 600
    assert int(hf.exec_ts_ms[1]) == 625
    assert int(hf.submit_ts_ms[1] - hf.submit_ts_ms[0]) >= cfg.hedge_cooldown_ms
    assert float(hf.exec_price[1]) == pytest.approx(49_998.0, abs=1e-9)

    # Book-walking slippage check: shrink BTC touch bid_qty to 0.05 BTC (< hedge qty ~0.24 BTC).
    btc_thin = _make_stream(
        quotes=[
            (0, 50_000.0, 50_002.0, 0.05, 0.05),
            (100, 50_000.0, 50_002.0, 0.05, 0.05),
            (120, 49_999.0, 50_001.0, 0.05, 0.05),
            (300, 49_999.0, 50_001.0, 0.05, 0.05),
            (600, 49_998.0, 50_000.0, 0.05, 0.05),
            (700, 49_998.0, 50_000.0, 0.05, 0.05),
        ],
        trades=[],
    )
    res_thin = simulate_portfolio_market_maker({"BTCUSDT": btc_thin, "ETHUSDT": eth_stream}, cfg, return_fills=True)
    hf_thin = res_thin.hedge_fills
    assert hf_thin is not None and len(hf_thin.exec_ts_ms) == 2
    # Thin book walks strictly worse than touch bid 49999.0 -> higher spread slippage!
    assert float(hf_thin.exec_price[0]) < 49_999.0
    assert res_thin.hedge_spread_cost_usd > res_deep.hedge_spread_cost_usd


@pytest.mark.parametrize("mode", ["isolated_mm", "portfolio_beta_skew_mm", "portfolio_btc_hedge_mm"])
def test_coalesce_same_price_exact_parity_all_modes(mode: str) -> None:
    # Include dense same-price depth drops (cancel decay) + trades + timers inside coalesced gaps.
    streams, signals = _build_correlated_macro_scenario(n_steps=40, step_ms=5_000, seed=99)
    base_cfg = PortfolioMMConfig(
        mode=mode,
        hedge_symbol="BTCUSDT",
        base_config=MarketMakerConfig(
            strategy="alpha_skew_mm",
            quote_notional=6_000.0,
            max_inventory_notional=24_000.0,
            order_latency_ms=25,
            cancel_latency_ms=25,
            queue_position_scale=0.6,
            cancel_ahead_fraction=0.5,
            quote_refresh_ms=250,
            inventory_skew_bps=2.0,
            alpha_cancel_threshold_bps=0.35,
        ),
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01, "SOLUSDT": 0.001},
        asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001, "SOLUSDT": 1.0},
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2, "SOLUSDT": 1.5},
        hedge_trigger_usd=7_000.0,
        hedge_cooldown_ms=1_000,
    )

    res_coal = simulate_portfolio_market_maker(
        streams, replace(base_cfg, coalesce_same_price=True), signals=signals, return_fills=True
    )
    res_raw = simulate_portfolio_market_maker(
        streams, replace(base_cfg, coalesce_same_price=False), signals=signals, return_fills=True
    )

    assert res_coal.hedge_trade_count == res_raw.hedge_trade_count
    assert res_coal.total_net_flattened_pnl_usd == pytest.approx(res_raw.total_net_flattened_pnl_usd, abs=1e-9)
    assert res_coal.portfolio_max_drawdown_usd == pytest.approx(res_raw.portfolio_max_drawdown_usd, abs=1e-9)
    assert res_coal.peak_abs_net_beta_delta_usd == pytest.approx(res_raw.peak_abs_net_beta_delta_usd, abs=1e-9)
    for sym in streams:
        assert res_coal.asset_results[sym].fills_total == res_raw.asset_results[sym].fills_total
        assert res_coal.asset_results[sym].net_flattened_pnl_usd == pytest.approx(
            res_raw.asset_results[sym].net_flattened_pnl_usd,
            abs=1e-9,
        )


def test_aggregate_portfolio_mm_sessions_and_json_contract() -> None:
    day1_start = 1_711_324_800_000  # 2024-03-25T00:00:00Z
    day2_start = day1_start + 86_400_000  # 2024-03-26T00:00:00Z
    s1, sig1 = _build_correlated_macro_scenario(start_ts_ms=day1_start, n_steps=45, step_ms=120_000, seed=1)
    s2, sig2 = _build_correlated_macro_scenario(start_ts_ms=day2_start, n_steps=45, step_ms=120_000, seed=2)

    base_cfg = PortfolioMMConfig(
        mode="portfolio_btc_hedge_mm",
        hedge_symbol="BTCUSDT",
        base_config=MarketMakerConfig(
            strategy="inventory_mm",
            quote_notional=6_000.0,
            max_inventory_notional=24_000.0,
            order_latency_ms=25,
            cancel_latency_ms=25,
            queue_position_scale=0.5,
        ),
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01, "SOLUSDT": 0.001},
        asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001, "SOLUSDT": 1.0},
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2, "SOLUSDT": 1.5},
        hedge_trigger_usd=7_000.0,
        hedge_cooldown_ms=1_000,
    )

    c1 = compare_portfolio_mm_modes(s1, sig1, base_config=base_cfg)
    c2 = compare_portfolio_mm_modes(s2, sig2, base_config=base_cfg)

    agg_iso = aggregate_portfolio_mm_sessions([c1["isolated_mm"], c2["isolated_mm"]])
    agg_iso = aggregate_portfolio_mm_sessions([c1["isolated_mm"], c2["isolated_mm"]], baseline=agg_iso)
    agg_hedged = aggregate_portfolio_mm_sessions(
        [c1["portfolio_btc_hedge_mm"], c2["portfolio_btc_hedge_mm"]],
        baseline=agg_iso,
    )

    assert sorted(agg_hedged.portfolio_daily_pnl.keys()) == ["2024-03-25", "2024-03-26"]
    assert agg_hedged.total_net_flattened_pnl_usd == pytest.approx(
        c1["portfolio_btc_hedge_mm"].total_net_flattened_pnl_usd
        + c2["portfolio_btc_hedge_mm"].total_net_flattened_pnl_usd,
        abs=1e-9,
    )
    assert agg_hedged.total_net_flattened_pnl_usd == pytest.approx(
        agg_hedged.total_gross_mtm_pnl_usd
        - agg_hedged.total_maker_fees_usd
        - agg_hedged.total_hedge_cost_usd
        - agg_hedged.total_flatten_cost_usd,
        abs=1e-9,
    )
    assert agg_hedged.hedge_trade_count == (
        c1["portfolio_btc_hedge_mm"].hedge_trade_count + c2["portfolio_btc_hedge_mm"].hedge_trade_count
    )
    assert agg_hedged.portfolio_max_drawdown_usd >= max(
        c1["portfolio_btc_hedge_mm"].portfolio_max_drawdown_usd,
        c2["portfolio_btc_hedge_mm"].portfolio_max_drawdown_usd,
    )
    assert len(agg_hedged.sampled_ts_ms) > 2
    assert agg_hedged.beta_delta_reduction_pct is not None

    # JSON serialization cleanliness (no workstation paths, valid JSON)
    dumped = json.dumps(agg_hedged.to_dict())
    assert "/" + "Users" + "/" not in dumped
    assert "/" + "home" + "/" not in dumped
    dumped_with_series = json.dumps(agg_hedged.to_dict(include_series=True))
    parsed = json.loads(dumped_with_series)
    assert len(parsed["sampled_ts_ms"]) == len(parsed["sampled_equity_usd"])


def test_portfolio_config_validation_guards() -> None:
    s = _make_stream([(0, 100.0, 100.2, 1.0, 1.0), (100, 100.0, 100.2, 1.0, 1.0)])
    streams = {"BTCUSDT": s, "ETHUSDT": s}

    with pytest.raises(ValueError, match="mode"):
        simulate_portfolio_market_maker(streams, PortfolioMMConfig(mode="unknown_mode"))
    with pytest.raises(ValueError, match="hedge_symbol"):
        simulate_portfolio_market_maker(streams, PortfolioMMConfig(hedge_symbol="SOLUSDT"))
    with pytest.raises(ValueError, match="hedge_symbol"):
        simulate_portfolio_market_maker(streams, PortfolioMMConfig(betas={"BTCUSDT": 1.3}))
    with pytest.raises(ValueError, match="hedge_target_usd"):
        simulate_portfolio_market_maker(
            streams,
            PortfolioMMConfig(hedge_trigger_usd=5_000.0, hedge_target_usd=5_000.0),
        )
    with pytest.raises(ValueError, match="hedge_cooldown_ms"):
        simulate_portfolio_market_maker(streams, PortfolioMMConfig(hedge_cooldown_ms=-1))
    with pytest.raises(ValueError, match="sessions"):
        aggregate_portfolio_mm_sessions([])
    with pytest.raises(ValueError, match="passive_offset_ticks"):
        simulate_portfolio_market_maker(
            streams,
            PortfolioMMConfig(base_config=MarketMakerConfig(passive_offset_ticks=1)),
        )


@pytest.mark.parametrize("mode", ["isolated_mm", "portfolio_beta_skew_mm", "portfolio_btc_hedge_mm"])
@pytest.mark.parametrize("latency_ms", [0, 25])
def test_prepared_stream_without_signals_matches_uncoalesced_with_midgap_signals(mode: str, latency_ms: int) -> None:
    """Passing prepare_tick_stream(raw, signals=None) + a new AlphaSignalStream must match uncoalesced exactly."""
    # Dense unchanged-price quotes with depth drops (0..1000ms) so signals at t=150, 450, 750 fall strictly mid-gap!
    btc = _make_stream(
        quotes=[
            (0, 50_000.0, 50_002.0, 10.0, 10.0),
            (100, 50_000.0, 50_002.0, 4.0, 8.0),
            (200, 50_000.0, 50_002.0, 2.0, 5.0),
            (400, 50_000.0, 50_002.0, 1.0, 3.0),
            (700, 50_000.0, 50_002.0, 0.5, 2.0),
            (900, 50_000.0, 50_002.0, 6.0, 6.0),
            (1_000, 49_990.0, 49_992.0, 6.0, 6.0),
            (1_500, 49_990.0, 49_992.0, 3.0, 3.0),
            (2_000, 49_980.0, 49_982.0, 5.0, 5.0),
        ],
        trades=[
            (850, 50_000.0, 2.5, True),
            (1_600, 49_990.0, 3.0, True),
        ],
    )
    eth = _make_stream(
        quotes=[
            (0, 3_000.0, 3_000.2, 20.0, 20.0),
            (100, 3_000.0, 3_000.2, 8.0, 15.0),
            (300, 3_000.0, 3_000.2, 2.0, 10.0),
            (600, 3_000.0, 3_000.2, 1.0, 5.0),
            (900, 3_000.0, 3_000.2, 10.0, 10.0),
            (1_000, 2_995.0, 2_995.2, 10.0, 10.0),
            (1_500, 2_995.0, 2_995.2, 4.0, 4.0),
            (2_000, 2_990.0, 2_990.2, 8.0, 8.0),
        ],
        trades=[
            (850, 3_000.0, 6.0, True),
            (1_600, 2_995.0, 6.0, True),
        ],
    )
    streams = {"BTCUSDT": btc, "ETHUSDT": eth}
    # Mid-gap signals triggering urgent adverse cancels and re-quotes
    signals = {
        "BTCUSDT": AlphaSignalStream(
            signal_ts_ms=np.array([150, 450, 750, 1_300], dtype=np.int64),
            alpha_bps=np.array([-1.2, 0.0, 1.5, -0.8], dtype=np.float64),
            vol_bps=np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64),
        ),
        "ETHUSDT": AlphaSignalStream(
            signal_ts_ms=np.array([150, 450, 750, 1_300], dtype=np.int64),
            alpha_bps=np.array([0.0, -1.5, 0.0, 1.2], dtype=np.float64),
            vol_bps=np.array([6.0, 6.0, 6.0, 6.0], dtype=np.float64),
        ),
    }

    cfg = PortfolioMMConfig(
        mode=mode,
        hedge_symbol="BTCUSDT",
        base_config=MarketMakerConfig(
            strategy="alpha_skew_mm",
            quote_notional=8_000.0,
            max_inventory_notional=24_000.0,
            order_latency_ms=latency_ms,
            cancel_latency_ms=latency_ms,
            queue_position_scale=1.0,
            cancel_ahead_fraction=0.5,
            quote_refresh_ms=50,
            alpha_cancel_threshold_bps=0.8,
        ),
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01},
        asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001},
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2},
        hedge_trigger_usd=6_000.0,
        hedge_cooldown_ms=100,
    )

    prepared_no_sig = {sym: prepare_tick_stream(st, signals=None, coalesce_same_price=True) for sym, st in streams.items()}
    res_prepared = simulate_portfolio_market_maker(
        prepared_no_sig,
        replace(cfg, coalesce_same_price=True),
        signals=signals,
        return_fills=True,
    )
    res_raw = simulate_portfolio_market_maker(
        streams,
        replace(cfg, coalesce_same_price=False),
        signals=signals,
        return_fills=True,
    )

    assert res_prepared.hedge_trade_count == res_raw.hedge_trade_count
    assert res_prepared.total_net_flattened_pnl_usd == pytest.approx(res_raw.total_net_flattened_pnl_usd, abs=1e-9)
    assert res_prepared.portfolio_max_drawdown_usd == pytest.approx(res_raw.portfolio_max_drawdown_usd, abs=1e-9)
    for sym in streams:
        assert res_prepared.asset_results[sym].fills_total == res_raw.asset_results[sym].fills_total
        assert res_prepared.asset_results[sym].cancels_sent == res_raw.asset_results[sym].cancels_sent
        assert res_prepared.asset_results[sym].net_flattened_pnl_usd == pytest.approx(
            res_raw.asset_results[sym].net_flattened_pnl_usd,
            abs=1e-9,
        )


def test_band_edge_hedge_target_and_max_clip_behavior() -> None:
    btc = _make_stream(
        quotes=[
            (0, 50_000.0, 50_002.0, 10.0, 10.0),
            (100, 50_000.0, 50_002.0, 10.0, 10.0),
            (125, 50_000.0, 50_002.0, 10.0, 10.0),
            (300, 50_000.0, 50_002.0, 10.0, 10.0),
        ],
        trades=[],
    )
    eth = _make_stream(
        quotes=[
            (0, 2_500.0, 2_500.2, 0.0, 0.0),
            (100, 2_500.0, 2_500.2, 0.0, 0.0),
            (300, 2_500.0, 2_500.2, 0.0, 0.0),
        ],
        trades=[(100, 2_499.0, 20.0, True)],  # Fills $10k ETH -> I_net = +$12,000
    )
    cfg = PortfolioMMConfig(
        mode="portfolio_btc_hedge_mm",
        hedge_symbol="BTCUSDT",
        base_config=MarketMakerConfig(
            strategy="inventory_mm",
            quote_notional=10_000.0,
            max_inventory_notional=30_000.0,
            order_latency_ms=25,
            cancel_latency_ms=25,
            quote_refresh_ms=50,
            inventory_skew_bps=0.0,
        ),
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01},
        asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001},
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2},
        local_inv_weight=0.0,
        portfolio_delta_weight=0.0,
        max_portfolio_beta_delta_usd=50_000.0,
        hedge_trigger_usd=7_500.0,
        hedge_target_usd=4_000.0,  # Hedge back only to band edge ($4,000), not $0
        hedge_cooldown_ms=1_000,
        hedge_taker_fee_bps=2.0,
    )
    res = simulate_portfolio_market_maker({"BTCUSDT": btc, "ETHUSDT": eth}, cfg, return_fills=True)
    hf = res.hedge_fills
    assert hf is not None and len(hf.exec_ts_ms) == 1
    # Delta before ~12,000 -> reduced by ~$8,000 -> leaves residual ~$4,000 near band edge
    assert 3_800.0 <= float(hf.net_beta_delta_after_usd[0]) <= 4_200.0
    assert 7_500.0 <= res.hedge_turnover_usd <= 8_500.0


@pytest.mark.parametrize("coalesce", [False, True])
def test_isolated_mm_exact_parity_when_mid_moves_during_order_flight(coalesce: bool) -> None:
    """Regression for #59: stale order arrival during order_latency_ms flight must match simulate_market_maker."""
    # Mid shifts UP during order_latency_ms=25 flight (t=10) so bid@100.0 arrives stale behind touch at t=25
    # and must immediately schedule quote_refresh_ms=250 wakeup (re-quoting at t=250, filling at t=300!).
    btc = _make_stream(
        quotes=[
            (0, 100.0, 100.2, 2.0, 2.0),
            (10, 100.1, 100.3, 2.0, 2.0),
            (25, 100.1, 100.3, 1.5, 1.5),  # Exact arrival timestamp of t=0 order
            (100, 100.1, 100.3, 1.0, 1.0),
            (250, 100.1, 100.3, 1.0, 1.0),
            (300, 100.1, 100.3, 0.5, 1.0),
            (310, 100.0, 100.2, 1.0, 1.0),  # Mid shifts DOWN during t=275 order flight
            (600, 100.0, 100.2, 1.0, 1.0),
            (1_000, 100.2, 100.4, 1.0, 1.0),
        ],
        trades=[
            (260, 100.1, 5.0, True),
            (350, 100.1, 5.0, True),
            (620, 100.2, 5.0, False),
        ],
    )
    eth = _make_stream(
        quotes=[
            (0, 50.0, 50.2, 5.0, 5.0),
            (12, 49.9, 50.1, 5.0, 5.0),  # Mid shifts DOWN during flight (arriving bid@50.0 still non-crossing)
            (120, 49.9, 50.1, 3.0, 3.0),
            (300, 49.9, 50.1, 2.0, 2.0),
            (600, 50.0, 50.2, 2.0, 2.0),
            (1_000, 49.8, 50.0, 2.0, 2.0),
        ],
        trades=[
            (150, 50.0, 8.0, True),
            (320, 50.1, 8.0, False),
            (650, 50.0, 8.0, True),
        ],
    )
    sigs = {
        "BTCUSDT": AlphaSignalStream(
            signal_ts_ms=np.array([20, 200, 500], dtype=np.int64),
            alpha_bps=np.array([0.2, -0.6, 0.4], dtype=np.float64),
            vol_bps=np.array([4.0, 4.0, 4.0], dtype=np.float64),
        ),
        "ETHUSDT": AlphaSignalStream(
            signal_ts_ms=np.array([20, 200, 500], dtype=np.int64),
            alpha_bps=np.array([-0.3, 0.7, -0.2], dtype=np.float64),
            vol_bps=np.array([5.0, 5.0, 5.0], dtype=np.float64),
        ),
    }
    base_mm = MarketMakerConfig(
        strategy="alpha_skew_mm",
        quote_notional=1_000.0,
        max_inventory_notional=5_000.0,
        tick_size=0.1,
        lot_size=0.01,
        order_latency_ms=25,
        cancel_latency_ms=25,
        quote_refresh_ms=250,
        queue_position_scale=0.5,
        cancel_ahead_fraction=0.5,
        alpha_cancel_threshold_bps=0.5,
        coalesce_same_price=coalesce,
    )
    cfg = PortfolioMMConfig(
        mode="isolated_mm",
        hedge_symbol="BTCUSDT",
        base_config=base_mm,
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.1},
        asset_lot_sizes={"BTCUSDT": 0.01, "ETHUSDT": 0.01},
        coalesce_same_price=coalesce,
    )
    streams = {"BTCUSDT": btc, "ETHUSDT": eth}
    port_res = simulate_portfolio_market_maker(streams, cfg, signals=sigs, return_fills=True)

    for sym, st in streams.items():
        single = simulate_market_maker(st, resolve_asset_config(cfg, sym), signals=sigs[sym], return_fills=True)
        asset = port_res.asset_results[sym]
        assert asset.fills_total == single.fills_total
        assert asset.quotes_submitted == single.quotes_submitted
        assert asset.quotes_activated == single.quotes_activated
        assert asset.post_only_rejections == single.post_only_rejections
        assert asset.cancels_sent == single.cancels_sent
        assert asset.adverse_cancels_sent == single.adverse_cancels_sent
        assert asset.net_flattened_pnl_usd == pytest.approx(single.net_flattened_pnl_usd, abs=1e-12)
        assert asset.fill_records is not None and single.fill_records is not None
        np.testing.assert_array_equal(asset.fill_records.fill_ts_ms, single.fill_records.fill_ts_ms)
        np.testing.assert_array_equal(asset.fill_records.fill_side, single.fill_records.fill_side)
        np.testing.assert_allclose(asset.fill_records.fill_price, single.fill_records.fill_price, atol=1e-12)
        np.testing.assert_allclose(asset.fill_records.fill_qty, single.fill_records.fill_qty, atol=1e-12)


def test_end_of_gap_duplicate_timestamp_hedge_arrival_parity() -> None:
    """Regression for #61: duplicate-timestamp quotes at end of a coalesced gap when hedge_pend_act_ts == ev_ts."""
    # At t=125 (exact hedge arrival ts), BTC has TWO same-price raw quotes:
    # - 1st quote at t=125: bid_qty=0.50 (deep enough for ~0.24 BTC hedge -> fills cleanly at 50_000.0 touch!)
    # - 2nd quote at t=125: bid_qty=0.05 (kept end-of-gap endpoint before t=130 price drop; would walk book!)
    btc = _make_stream(
        quotes=[
            (0, 50_000.0, 50_002.0, 1.0, 1.0),
            (50, 50_000.0, 50_002.0, 0.8, 1.0),
            (125, 50_000.0, 50_002.0, 0.50, 1.0),
            (125, 50_000.0, 50_002.0, 0.05, 1.0),
            (130, 49_990.0, 49_992.0, 1.0, 1.0),
            (300, 49_990.0, 49_992.0, 1.0, 1.0),
        ],
        trades=[],
    )
    eth = _make_stream(
        quotes=[
            (0, 2_500.0, 2_500.2, 0.0, 0.0),
            (100, 2_500.0, 2_500.2, 0.0, 0.0),
            (300, 2_495.0, 2_495.2, 0.0, 0.0),
        ],
        trades=[(100, 2_499.0, 20.0, True)],  # Triggers ~$12k long beta -> ~0.24 BTC hedge arriving at t=125
    )

    prep_btc = prepare_tick_stream(btc, signals=None, coalesce_same_price=True)
    # Confirm t=125 is indeed a coalesced gap endpoint (dropped 1st quote at t=125)
    idx_125 = int(np.searchsorted(prep_btc.quote_ts_ms, 125))
    assert int(prep_btc.quote_ts_ms[idx_125]) == 125
    assert bool(prep_btc.is_coalesced_gap[idx_125])
    assert float(prep_btc.bid_qty[idx_125]) == pytest.approx(0.05)

    base_cfg = PortfolioMMConfig(
        mode="portfolio_btc_hedge_mm",
        hedge_symbol="BTCUSDT",
        base_config=MarketMakerConfig(
            strategy="inventory_mm",
            quote_notional=10_000.0,
            max_inventory_notional=30_000.0,
            order_latency_ms=25,
            cancel_latency_ms=25,
            quote_refresh_ms=50,
            inventory_skew_bps=0.0,
        ),
        asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01},
        asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001},
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2},
        local_inv_weight=0.0,
        portfolio_delta_weight=0.0,
        max_portfolio_beta_delta_usd=50_000.0,
        hedge_trigger_usd=7_500.0,
        hedge_target_usd=0.0,
        hedge_cooldown_ms=1_000,
        hedge_taker_fee_bps=2.0,
    )

    res_raw = simulate_portfolio_market_maker(
        {"BTCUSDT": btc, "ETHUSDT": eth},
        replace(base_cfg, coalesce_same_price=False),
        return_fills=True,
    )
    res_coal = simulate_portfolio_market_maker(
        {"BTCUSDT": btc, "ETHUSDT": eth},
        replace(base_cfg, coalesce_same_price=True),
        return_fills=True,
    )

    assert res_raw.hedge_fills is not None and res_coal.hedge_fills is not None
    assert len(res_raw.hedge_fills.exec_ts_ms) == 1
    assert len(res_coal.hedge_fills.exec_ts_ms) == 1
    assert int(res_coal.hedge_fills.exec_ts_ms[0]) == 125
    # Both must fill cleanly at L1 touch 50_000.0 (using 1st raw quote at t=125 with bid_qty=0.50)
    assert float(res_raw.hedge_fills.exec_price[0]) == pytest.approx(50_000.0, abs=1e-12)
    assert float(res_coal.hedge_fills.exec_price[0]) == pytest.approx(50_000.0, abs=1e-12)
    assert res_coal.hedge_spread_cost_usd == pytest.approx(res_raw.hedge_spread_cost_usd, abs=1e-12)
    assert res_coal.total_net_flattened_pnl_usd == pytest.approx(res_raw.total_net_flattened_pnl_usd, abs=1e-12)


def test_portfolio_maker_fee_repricing_matches_full_resimulation() -> None:
    sessions = [
        _build_correlated_macro_scenario(start_ts_ms=1_711_314_000_000 + day * 86_400_000, seed=7 + day) for day in (0, 1)
    ]  # both start at 21:00 UTC, so each crosses midnight

    def _run(fees: dict[str, float]) -> dict[str, list[PortfolioMMResult]]:
        base = MarketMakerConfig(strategy="inventory_mm", quote_notional=8_000.0, max_inventory_notional=30_000.0)
        cfg = PortfolioMMConfig(
            base_config=base,
            asset_configs={sym: replace(base, maker_fee_bps=fee) for sym, fee in fees.items()},
            asset_tick_sizes={"BTCUSDT": 0.1, "ETHUSDT": 0.01, "SOLUSDT": 0.001},
            asset_lot_sizes={"BTCUSDT": 0.001, "ETHUSDT": 0.001, "SOLUSDT": 1.0},
            betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2, "SOLUSDT": 1.5},
            hedge_trigger_usd=6_000.0,
            hedge_target_usd=0.0,
            hedge_cooldown_ms=1_000,
        )
        runs = [compare_portfolio_mm_modes(streams, signals, base_config=cfg) for streams, signals in sessions]
        return {mode: [run[mode] for run in runs] for mode in runs[0]}

    def _assert_same(repriced: PortfolioMMResult, resimulated: PortfolioMMResult) -> None:
        assert repriced.portfolio_hourly_pnl == pytest.approx(resimulated.portfolio_hourly_pnl, abs=1e-6)
        assert repriced.portfolio_daily_pnl == pytest.approx(resimulated.portfolio_daily_pnl, abs=1e-6)
        assert repriced.sampled_equity_usd == pytest.approx(resimulated.sampled_equity_usd, abs=1e-6)
        for name in (
            "total_net_flattened_pnl_usd",
            "portfolio_hourly_sharpe",
            "portfolio_daily_sharpe",
            "portfolio_hourly_pnl_std_usd",
            "portfolio_max_drawdown_usd",
            "portfolio_max_drawdown_bps_on_capital",
        ):
            assert getattr(repriced, name) == pytest.approx(getattr(resimulated, name), rel=1e-7, abs=1e-6), name
        for sym, want in resimulated.asset_results.items():
            got = repriced.asset_results[sym]
            assert got.hourly_pnl == pytest.approx(want.hourly_pnl, abs=1e-6)
            assert got.max_drawdown_usd == pytest.approx(want.max_drawdown_usd, abs=1e-6)

    symbols = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    base_runs = _run({"BTCUSDT": 0.0, "ETHUSDT": 1.0, "SOLUSDT": -0.2})
    target_runs = _run(dict.fromkeys(symbols, -2.0))
    assert base_runs["portfolio_btc_hedge_mm"][0].hedge_trade_count > 0
    for mode, base in base_runs.items():
        target = target_runs[mode]
        assert len(target[0].portfolio_hourly_pnl) > 4 and len(target[0].portfolio_daily_pnl) == 2
        assert abs(base[0].portfolio_max_drawdown_usd - target[0].portfolio_max_drawdown_usd) > 1.0
        repriced = [reprice_portfolio_with_maker_fee(res, -2.0) for res in base]
        for got, want in zip(repriced, target, strict=True):
            _assert_same(got, want)
            assert got.drawdown_reduction_pct is None and got.pnl_variance_reduction_pct is None
        total = aggregate_portfolio_mm_sessions(target)
        _assert_same(aggregate_portfolio_mm_sessions(repriced), total)
        _assert_same(reprice_portfolio_with_maker_fee(aggregate_portfolio_mm_sessions(base), -2.0), total)


@pytest.mark.parametrize("mode", ["isolated_mm", "portfolio_beta_skew_mm", "portfolio_btc_hedge_mm"])
def test_portfolio_coalescing_keeps_the_fill_of_an_order_crossed_in_its_own_millisecond(mode: str) -> None:
    def _stream(step: float, size: float) -> RawTickStream:
        prices = [(0, 0.0), (0, step), (5, step), (46, step), (90, step)]
        return _make_stream([(ts, 99.7 + dx, 99.8 + dx, size + i, size - i / 4) for i, (ts, dx) in enumerate(prices)])

    streams = {"BTCUSDT": _stream(-0.1, 2.0), "ETHUSDT": _stream(0.1, 3.0)}
    base = MarketMakerConfig(
        strategy="inventory_mm", quote_notional=200.0, max_inventory_notional=1_000.0, order_latency_ms=0, cancel_latency_ms=25
    )

    def _run(coalesce: bool) -> PortfolioMMResult:
        cfg = PortfolioMMConfig(
            mode=mode,
            hedge_symbol="BTCUSDT",
            base_config=base,
            betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2},
            coalesce_same_price=coalesce,
        )
        return simulate_portfolio_market_maker(streams, cfg, return_fills=True)

    raw, coalesced = _run(False), _run(True)
    for sym in streams:
        want, got = raw.asset_results[sym].fill_records, coalesced.asset_results[sym].fill_records
        assert want is not None and got is not None and want.fill_ts_ms[0] == 5
        assert np.array_equal(got.fill_ts_ms, want.fill_ts_ms) and np.array_equal(got.fill_price, want.fill_price)
    assert coalesced.total_net_flattened_pnl_usd == pytest.approx(raw.total_net_flattened_pnl_usd, abs=1e-9)


@pytest.mark.parametrize("mode", ["isolated_mm", "portfolio_beta_skew_mm"])
@pytest.mark.parametrize("first_tick", [290_000, 700_000])
def test_portfolio_small_trades_at_bitcoin_prices_wait_behind_the_queue(first_tick: int, mode: str) -> None:
    base = MarketMakerConfig(
        strategy="naive_mm", quote_notional=100.0, max_inventory_notional=1_000.0, order_latency_ms=0, cancel_latency_ms=0
    )
    cfg = PortfolioMMConfig(
        mode=mode, hedge_symbol="BTCUSDT", base_config=base, betas={"BTCUSDT": 1.0}, asset_tick_sizes={"BTCUSDT": 0.1}
    )
    for tick in range(first_tick, first_tick + 40):
        below, bid, ask, above = (float(f"{t // 10}.{t % 10}") for t in range(tick - 1, tick + 3))
        quotes = [(ts, bid, ask, 100.0, 100.0) for ts in (0, 100, 200)]
        fills = []
        for price, is_sell in ((bid, True), (ask, False), (below, True), (above, False)):
            stream = _make_stream(quotes, [(100, price, 0.001, is_sell)])
            res = simulate_portfolio_market_maker({"BTCUSDT": stream}, cfg).asset_results["BTCUSDT"]
            fills.append((res.bid_fills, res.ask_fills))
        assert fills == [(0, 0), (0, 0), (1, 0), (0, 1)], bid


@pytest.mark.parametrize("trigger_ts", [40, 45])
def test_zero_latency_hedge_uses_current_depth_when_quotes_are_coalesced(trigger_ts: int) -> None:
    # BTC repeats its price with changing depth. An ETH fill triggers a hedge inside that coalesced gap.
    btc = [(30, 99.9, 100.0, 0.054, 2.8), (35, 99.9, 100.0, 1.2, 0.6), (45, 99.9, 100.0, 4.8, 0.6), (75, 99.9, 100.0, 3.8, 0.1)]
    streams = {
        "BTCUSDT": _make_stream(btc),
        "ETHUSDT": _make_stream([(10, 100.1, 100.2, 4.0, 4.0)], [(trigger_ts, 100.0, 1.0, True)]),
    }
    base = MarketMakerConfig(
        strategy="inventory_mm", quote_notional=200.0, max_inventory_notional=1_000.0, order_latency_ms=0, cancel_latency_ms=0
    )

    def _run(coalesce: bool) -> PortfolioMMResult:
        cfg = PortfolioMMConfig(
            mode="portfolio_btc_hedge_mm",
            hedge_symbol="BTCUSDT",
            base_config=base,
            betas={"BTCUSDT": 1.0, "ETHUSDT": 1.3},
            hedge_trigger_usd=150.0,
            hedge_target_usd=0.0,
            coalesce_same_price=coalesce,
        )
        return simulate_portfolio_market_maker(streams, cfg, return_fills=True)

    raw, coalesced = _run(False), _run(True)
    assert raw.hedge_fills is not None and coalesced.hedge_fills is not None
    assert raw.hedge_fills.exec_ts_ms.tolist() == [trigger_ts]
    assert coalesced.hedge_fills.exec_price.tolist() == raw.hedge_fills.exec_price.tolist()
    assert coalesced.total_net_flattened_pnl_usd == pytest.approx(raw.total_net_flattened_pnl_usd, abs=1e-9)


@pytest.mark.parametrize("latency_ms", [1, 2_501])
@pytest.mark.parametrize("mode", ["isolated_mm", "portfolio_btc_hedge_mm"])
def test_portfolio_repeating_the_current_forecast_changes_nothing(mode: str, latency_ms: int) -> None:
    # The repeated forecast forces a full decision where the replay otherwise only moves the queues. Ticks fall on
    # whole seconds, so an order with an odd latency never arrives in the same millisecond as one.
    rng = np.random.default_rng(11)
    n = 1_500
    streams: dict[str, RawTickStream] = {}
    sparse: dict[str, AlphaSignalStream] = {}
    repeated: dict[str, AlphaSignalStream] = {}
    for sym in ("BTCUSDT", "ETHUSDT"):
        ts = 1_711_584_000_000 + 1_000 * np.cumsum(rng.choice([0, 0, 1, 2, 9], n))
        bid = 1_000 + np.cumsum(np.where(rng.random(n) < 0.06, rng.choice([-1, 1], n), 0))
        at = np.sort(rng.integers(0, n, n // 4))
        sell = rng.random(len(at)) < 0.5
        sizes = rng.uniform(0.5, 6.0, (2, n))
        streams[sym] = RawTickStream(
            quote_ts_ms=ts,
            bid=bid / 10.0,
            ask=(bid + 1) / 10.0,
            bid_qty=sizes[0],
            ask_qty=sizes[1],
            trade_ts_ms=ts[at],
            trade_price=(bid[at] + ~sell) / 10.0,
            trade_qty=rng.uniform(0.05, 3.0, len(at)),
            trade_is_sell=sell,
        )
        sparse_ts = np.arange(ts[0], ts[-1], 9_700, dtype=np.int64)
        alpha = rng.normal(0.0, 1.0, len(sparse_ts))
        quiet_ts = np.setdiff1d(ts, np.concatenate((ts[np.diff(bid, prepend=0) != 0], ts[at])))
        repeated_ts = np.union1d(sparse_ts, quiet_ts)
        sparse[sym] = AlphaSignalStream(sparse_ts, alpha)
        repeated[sym] = AlphaSignalStream(
            repeated_ts, alpha[np.searchsorted(sparse_ts, repeated_ts, side="right") - 1]
        )

    # Portfolio delta must not steer the quotes here: it moves with the other asset, so a repeated decision could differ.
    cfg = PortfolioMMConfig(
        mode=mode,
        base_config=MarketMakerConfig(
            strategy="alpha_skew_mm",
            quote_notional=300.0,
            max_inventory_notional=1_000.0,
            order_latency_ms=latency_ms,
            cancel_latency_ms=latency_ms,
            quote_refresh_ms=3_000,
        ),
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2},
        portfolio_delta_weight=0.0,
        max_portfolio_beta_delta_usd=1e9,
        improve_touch_on_portfolio_skew=False,
        hedge_trigger_usd=500.0,
    )
    a = simulate_portfolio_market_maker(streams, cfg, sparse, return_fills=True)
    b = simulate_portfolio_market_maker(streams, cfg, repeated, return_fills=True)
    for sym in streams:
        got, want = a.asset_results[sym].fill_records, b.asset_results[sym].fill_records
        assert got is not None and want is not None and len(want.fill_ts_ms) > 50
        np.testing.assert_array_equal(got.fill_ts_ms, want.fill_ts_ms)
        np.testing.assert_array_equal(got.fill_price, want.fill_price)
        np.testing.assert_allclose(got.fill_qty, want.fill_qty, rtol=1e-9)
        assert a.asset_results[sym].cancels_sent == b.asset_results[sym].cancels_sent
    assert a.hedge_trade_count == b.hedge_trade_count
    assert (a.hedge_trade_count > 10) == (mode == "portfolio_btc_hedge_mm")
    assert a.total_net_flattened_pnl_usd == pytest.approx(b.total_net_flattened_pnl_usd)


def test_portfolio_quiet_hours_and_days_keep_their_own_pnl_buckets() -> None:
    hour = 3_600_000
    quotes = [(h * hour, 100.0, 100.1, 1.0, 1.0) for h in range(30)] + [(29 * hour + 1, 99.0, 99.1, 1.0, 1.0)]
    streams = {sym: _make_stream(quotes, [(10, 99.9, 5.0, True)]) for sym in ("BTCUSDT", "ETHUSDT")}
    cfg = PortfolioMMConfig(
        mode="isolated_mm",
        base_config=MarketMakerConfig(strategy="naive_mm", order_latency_ms=1, cancel_latency_ms=1),
        betas={"BTCUSDT": 1.0, "ETHUSDT": 1.2},
    )
    raw = simulate_portfolio_market_maker(streams, replace(cfg, coalesce_same_price=False))
    coalesced = simulate_portfolio_market_maker(streams, cfg)
    assert len(raw.portfolio_hourly_pnl) == len(coalesced.portfolio_hourly_pnl) == 30
    assert coalesced.portfolio_hourly_pnl == pytest.approx(raw.portfolio_hourly_pnl)
    assert coalesced.portfolio_daily_pnl == pytest.approx(raw.portfolio_daily_pnl)
    for sym in streams:
        assert coalesced.asset_results[sym].hourly_pnl == pytest.approx(raw.asset_results[sym].hourly_pnl)
