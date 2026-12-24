import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from lob_forge.data_pipeline import (
    BASE_FEATURE_COLS,
    QuoteTickStream,
    TradeTickStream,
    add_cross_asset_features,
    attach_target,
    build_microstructure_features,
    compute_forward_target,
    compute_forward_targets,
    concat_quote_streams,
    concat_trade_streams,
    export_raw_ticks,
    make_decision_grid,
    read_agg_trades,
    read_book_ticker,
)
from lob_forge.label_math import price_movement_label


def _write_zip(path: Path, inner_name: str, body: str) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(inner_name, body)
    return path


def test_read_book_ticker_handles_headered_and_headerless_zips(tmp_path: Path) -> None:
    rows = (
        "101,100.0,5.0,100.2,4.0,1711000000100,1711000000105\n"
        "102,100.1,6.0,100.2,3.0,1711000000200,1711000000205\n"
        "103,100.5,2.0,100.3,2.0,1711000000250,1711000000255\n"  # crossed quote filtered out
    )
    header = "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time\n"
    z_head = _write_zip(tmp_path / "bt_head.zip", "BTCUSDT-bookTicker-2024-03-21.csv", header + rows)
    z_nohead = _write_zip(tmp_path / "bt_nohead.zip", "BTCUSDT-bookTicker-2024-03-21.csv", rows)

    s1 = read_book_ticker(z_head)
    s2 = read_book_ticker(z_nohead)
    assert len(s1) == 2
    np.testing.assert_array_equal(s1.ts_ms, s2.ts_ms)
    np.testing.assert_allclose(s1.bid, s2.bid)
    np.testing.assert_allclose(s1.ask, s2.ask)
    np.testing.assert_allclose(s1.mid, [100.1, 100.15])


@pytest.mark.parametrize("block_bytes", [1, 50, 64, 1000])
@pytest.mark.parametrize("header", ["", "bid,ask,bid_qty,ask_qty,ts_ms,note\n"])
def test_read_book_ticker_gives_the_same_quotes_for_any_block_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, block_bytes: int, header: str
) -> None:
    prices = [(100.0 + i, 101 + i, 5, 4.5, 1711000000100 + i) for i in range(6)]
    if header:
        body = "\n".join(f"{b},{a},{bq},{aq},{t},x{t}" for b, a, bq, aq, t in prices)  # no final line break
    else:
        body = "".join(f"{i},{b},{bq},{a},{aq},{t - 5},{t}\n" for i, (b, a, bq, aq, t) in enumerate(prices))
    archive = _write_zip(tmp_path / "quotes.zip", "quotes.csv", header + body)
    plain = tmp_path / "quotes.csv"
    plain.write_text(header + body)
    monkeypatch.setattr("lob_forge.data_pipeline.CSV_BLOCK_BYTES", block_bytes)

    for source in (archive, plain):
        quotes = read_book_ticker(source)
        np.testing.assert_array_equal(quotes.ts_ms, [t for *_, t in prices])
        np.testing.assert_array_equal(quotes.bid, [b for b, *_ in prices])
        np.testing.assert_array_equal(quotes.ask, [a for _, a, *_ in prices])
        np.testing.assert_array_equal(quotes.ask_qty, np.full(6, 4.5))


def test_read_agg_trades_handles_futures_headered_and_spot_headerless_us(tmp_path: Path) -> None:
    fut_csv = (
        "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
        "1,50000.0,0.5,10,11,1711000000100,true\n"
        "2,50001.0,1.2,12,12,1711000000200,false\n"
    )
    # Spot 8-col headerless with capitalized True/False and microsecond timestamps.
    spot_csv = (
        "1,50000.0,0.5,10,11,1711000000100000,True,True\n"
        "2,50001.0,1.2,12,12,1711000000200000,False,True\n"
    )
    z_fut = _write_zip(tmp_path / "fut.zip", "BTCUSDT-aggTrades-2024-03-21.csv", fut_csv)
    z_spot = _write_zip(tmp_path / "spot.zip", "BTCUSDT-aggTrades-2024-03-21.csv", spot_csv)

    t_fut = read_agg_trades(z_fut)
    t_spot = read_agg_trades(z_spot)
    assert len(t_fut) == 2
    assert len(t_spot) == 2
    np.testing.assert_array_equal(t_fut.ts_ms, [1711000000100, 1711000000200])
    np.testing.assert_array_equal(t_spot.ts_ms, [1711000000100, 1711000000200])
    np.testing.assert_array_equal(t_fut.is_sell, [True, False])
    np.testing.assert_array_equal(t_spot.is_sell, [True, False])


def test_strict_prefix_causality_single_and_cross_asset() -> None:
    """Mutating ANY raw quote, trade, spot trade, or peer tick at t >= d changes ZERO features at d."""
    base_ts = 1_711_000_000_000
    n_ticks = 400
    q_ts = base_ts + np.arange(n_ticks, dtype=np.int64) * 50  # 20 seconds at 50ms spacing
    rng = np.random.default_rng(7)
    mid = 60_000.0 + np.cumsum(rng.normal(0.0, 1.5, size=n_ticks))
    bid = mid - 0.5
    ask = mid + 0.5
    bqty = rng.uniform(1.0, 20.0, size=n_ticks)
    aqty = rng.uniform(1.0, 20.0, size=n_ticks)
    quotes = QuoteTickStream(q_ts, bid, ask, bqty, aqty)

    t_ts = base_ts + np.arange(n_ticks, dtype=np.int64) * 50
    trades = TradeTickStream(t_ts, mid.copy(), rng.uniform(0.1, 3.0, size=n_ticks), rng.random(n_ticks) > 0.5)
    spot_trades = TradeTickStream(t_ts, mid - 2.0, rng.uniform(0.1, 4.0, size=n_ticks), rng.random(n_ticks) > 0.5)
    peer_quotes = QuoteTickStream(q_ts, bid * 0.05, ask * 0.05, bqty * 2.0, aqty * 2.0)
    peer_trades = TradeTickStream(t_ts, mid * 0.05, rng.uniform(0.5, 5.0, size=n_ticks), rng.random(n_ticks) > 0.5)

    decision_times = base_ts + np.arange(2_000, 18_000, 1_000, dtype=np.int64)
    cutoff_idx = 8
    d_cut = int(decision_times[cutoff_idx])

    def build_all(q: QuoteTickStream, t: TradeTickStream, st: TradeTickStream, pq: QuoteTickStream, pt: TradeTickStream):
        df = build_microstructure_features(q, t, decision_times_ms=decision_times)
        return add_cross_asset_features(
            df,
            spot_trades=st,
            peer_quotes=pq,
            peer_trades=pt,
            peer_prefix="btc",
            delay_ms=0,
        )

    orig = build_all(quotes, trades, spot_trades, peer_quotes, peer_trades)

    # Severely corrupt EVERY tick at timestamp >= d_cut (including exact equality t == d_cut!).
    q_mut = QuoteTickStream(
        q_ts.copy(),
        np.where(q_ts >= d_cut, bid + 5_000.0, bid),
        np.where(q_ts >= d_cut, ask + 5_000.0, ask),
        np.where(q_ts >= d_cut, 99_999.0, bqty),
        np.where(q_ts >= d_cut, 0.0001, aqty),
    )
    t_mut = TradeTickStream(
        t_ts.copy(),
        np.where(t_ts >= d_cut, 99_999.0, trades.price),
        np.where(t_ts >= d_cut, 99_999.0, trades.qty),
        np.where(t_ts >= d_cut, True, trades.is_sell),
    )
    st_mut = TradeTickStream(
        t_ts.copy(),
        np.where(t_ts >= d_cut, 12_345.0, spot_trades.price),
        np.where(t_ts >= d_cut, 88_888.0, spot_trades.qty),
        np.where(t_ts >= d_cut, False, spot_trades.is_sell),
    )
    pq_mut = QuoteTickStream(
        q_ts.copy(),
        np.where(q_ts >= d_cut, peer_quotes.bid * 10.0, peer_quotes.bid),
        np.where(q_ts >= d_cut, peer_quotes.ask * 10.0, peer_quotes.ask),
        np.where(q_ts >= d_cut, 55_555.0, peer_quotes.bid_qty),
        np.where(q_ts >= d_cut, 0.001, peer_quotes.ask_qty),
    )
    pt_mut = TradeTickStream(
        t_ts.copy(),
        np.where(t_ts >= d_cut, 1.0, peer_trades.price),
        np.where(t_ts >= d_cut, 77_777.0, peer_trades.qty),
        np.where(t_ts >= d_cut, True, peer_trades.is_sell),
    )
    mutated = build_all(q_mut, t_mut, st_mut, pq_mut, pt_mut)

    # Every row up to and including d_cut must be bit-for-bit identical.
    check_cols = [*BASE_FEATURE_COLS, "spot_perp_basis_bps", "spot_ret_1s_bps", "spot_tfi_1s", "btc_ret_1s_bps", "btc_ofi_1s", "btc_tfi_1s"]
    for col in check_cols:
        a = orig[col].to_numpy()[: cutoff_idx + 1]
        b = mutated[col].to_numpy()[: cutoff_idx + 1]
        np.testing.assert_allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True, err_msg=f"Leakage detected in {col}")

    # Sanity: rows strictly AFTER d_cut DID change.
    assert not np.allclose(orig["ofi_1s"].to_numpy()[cutoff_idx + 1 :], mutated["ofi_1s"].to_numpy()[cutoff_idx + 1 :], equal_nan=True)


def test_ofi_rolling_depth_normalization_prevents_flicker_explosion() -> None:
    """Audit Bug (a): 5s OFI must normalize by rolling mean depth, NOT instantaneous end-of-bucket depth."""
    base_ts = 1_711_000_000_000
    # 50 steady quotes with depth=100 on each side and bid ticking up once (+100 OFI),
    # then a single instantaneous flicker right before d=5000 with tiny depth=0.001!
    q_ts = base_ts + np.arange(51, dtype=np.int64) * 90  # 0 .. 4500ms
    bid = np.full(51, 100.0)
    ask = np.full(51, 100.2)
    bqty = np.full(51, 100.0)
    aqty = np.full(51, 100.0)
    # Quote 10: bid price rises 100.0 -> 100.1 with size 100 -> raw e_b = +100.
    bid[10:] = 100.1
    # Quote 50 (last quote before d): instantaneous top-of-book size flickers to 0.001 on both sides.
    # Bid drops 100 -> 0.001 (e_b = -99.999), ask drops 100 -> 0.001 (e_a = -99.999) => net OFI = 0!
    bqty[50] = 0.001
    aqty[50] = 0.001

    quotes = QuoteTickStream(q_ts, bid, ask, bqty, aqty)
    df_lin = build_microstructure_features(quotes, decision_times_ms=[base_ts + 5_000], ofi_normalization="rolling_mean_depth")
    df_log = build_microstructure_features(quotes, decision_times_ms=[base_ts + 5_000], ofi_normalization="signed_log")
    df_sqrt = build_microstructure_features(quotes, decision_times_ms=[base_ts + 5_000], ofi_normalization="signed_sqrt")

    # Raw 5s OFI is +100.0; rolling mean TOB depth is ~(50*100 + 0.001)/51 ≈ 98.04 => ofi_5s ≈ 1.02 (NOT 100,000!).
    ofi_5s = float(df_lin["ofi_5s"][0])
    assert 0.9 < ofi_5s < 1.1
    assert abs(float(df_log["ofi_5s"][0]) - np.log1p(ofi_5s)) < 1e-9
    assert abs(float(df_sqrt["ofi_5s"][0]) - np.sqrt(ofi_5s)) < 1e-9


def test_wall_clock_gap_flags_stale_and_blocks_gap_spanning_returns_and_rv() -> None:
    """Audit Bug (b): wall-clock feed gaps must flag is_stale and never span empty buckets."""
    base_ts = 1_711_000_000_000
    # Active quotes for 0..3000ms at price 100, then 20-second outage, then jump to 110 at 23000ms..26000ms.
    ts_part1 = base_ts + np.arange(0, 3_000, 200, dtype=np.int64)
    ts_part2 = base_ts + np.arange(23_000, 26_000, 200, dtype=np.int64)
    q_ts = np.concatenate([ts_part1, ts_part2])
    bid = np.concatenate([np.full(ts_part1.size, 100.0), np.full(ts_part2.size, 110.0)])
    ask = bid + 0.2
    qty = np.full(q_ts.size, 10.0)
    quotes = QuoteTickStream(q_ts, bid, ask, qty, qty)

    d_times = np.array([base_ts + 2_500, base_ts + 12_000, base_ts + 23_500, base_ts + 25_000], dtype=np.int64)
    df = build_microstructure_features(quotes, decision_times_ms=d_times, max_quote_age_ms=3_000)

    # Row 0 (2.5s): fresh quote, valid 1s return = 0.0.
    assert bool(df["is_stale"][0]) is False
    assert float(df["ret_1s_bps"][0]) == pytest.approx(0.0)

    # Row 1 (12.0s): inside 20s outage -> stale, returns and RV are NaN.
    assert bool(df["is_stale"][1]) is True
    assert float(df["quote_age_ms"][1]) == pytest.approx(12_000.0 - 2_800.0)
    assert np.isnan(float(df["ret_1s_bps"][1]))
    assert np.isnan(float(df["rv_5s_bps"][1]))

    # Row 2 (23.5s): current quote is fresh, but d - 1s = 22.5s is stale -> ret_1s_bps MUST be NaN (not +1000 bps!).
    assert bool(df["is_stale"][2]) is False
    assert np.isnan(float(df["ret_1s_bps"][2]))
    # Gap-crossing jump from 100 -> 110 had dt = 20,200ms > max_quote_age_ms, so rv_60s_bps ignores it (= 0.0)!
    assert float(df["rv_60s_bps"][2]) == pytest.approx(0.0)

    # Row 3 (25.0s): both 25s and 24s have fresh quotes -> ret_1s_bps is valid 0.0!
    assert bool(df["is_stale"][3]) is False
    assert float(df["ret_1s_bps"][3]) == pytest.approx(0.0)


def test_cross_asset_delay_and_peer_df_asof_join() -> None:
    base_ts = 1_711_000_000_000
    q_ts = base_ts + np.arange(0, 5_000, 100, dtype=np.int64)
    bid = np.full(q_ts.size, 100.0)
    ask = np.full(q_ts.size, 100.1)
    qty = np.full(q_ts.size, 10.0)
    quotes = QuoteTickStream(q_ts, bid, ask, qty, qty)

    # Spot jumps at t = base_ts + 2970ms (30ms before d = base_ts + 3000ms).
    spot_ts = np.array([base_ts + 1_000, base_ts + 2_000, base_ts + 2_900, base_ts + 2_970], dtype=np.int64)
    spot_px = np.array([100.0, 100.0, 100.0, 105.0])
    spot_trades = TradeTickStream(spot_ts, spot_px, np.ones(4), np.array([False, False, False, False]))

    df = build_microstructure_features(quotes, decision_times_ms=[base_ts + 3_000])
    # With delay_ms=50, cutoff is 2950ms -> trade at 2970ms MUST NOT be visible!
    df_50 = add_cross_asset_features(df, spot_trades=spot_trades, delay_ms=50)
    # With delay_ms=10, cutoff is 2990ms -> trade at 2970ms IS visible!
    df_10 = add_cross_asset_features(df, spot_trades=spot_trades, delay_ms=10)

    assert float(df_50["spot_ret_1s_bps"][0]) == pytest.approx(0.0)
    assert float(df_10["spot_ret_1s_bps"][0]) == pytest.approx(500.0)

    # Also test peer_df backward asof join path.
    peer_df = build_microstructure_features(quotes, decision_times_ms=[base_ts + 2_000, base_ts + 2_950, base_ts + 3_000])
    df_joined = add_cross_asset_features(df, peer_df=peer_df, peer_prefix="btc", delay_ms=50)
    assert "btc_ret_1s_bps" in df_joined.columns
    assert "btc_ofi_1s" in df_joined.columns
    assert "btc_tfi_1s" in df_joined.columns


def test_forward_targets_exact_alignment_and_decimal_label_parity() -> None:
    q_ts = np.array([1000, 1025, 1100, 1525, 2025, 2100], dtype=np.int64)
    bid = np.array([100.0, 100.1, 100.2, 100.5, 100.2, 99.8])
    ask = np.array([100.2, 100.3, 100.4, 100.7, 100.4, 100.0])
    qty = np.ones_like(bid)
    quotes = QuoteTickStream(q_ts, bid, ask, qty, qty)

    d_ts = np.array([1000, 1100], dtype=np.int64)
    grid = compute_forward_targets(
        d_ts,
        quotes,
        latencies_ms=[0, 25],
        horizons_ms=[500, 1000],
        min_tick=0.1,
    )
    assert set(grid.keys()) == {(0, 500), (0, 1000), (25, 500), (25, 1000)}

    t_25_500 = grid[(25, 500)]
    # For d=1000, L=25 -> entry at 1025 (100.1/100.3); exit at 1525 (100.5/100.7).
    assert bool(t_25_500.valid[0]) is True
    assert int(t_25_500.entry_ts_ms[0]) == 1025
    assert int(t_25_500.exit_ts_ms[0]) == 1525
    assert float(t_25_500.long_gross_bps[0]) == pytest.approx(10_000.0 * (100.5 - 100.3) / 100.3)
    assert float(t_25_500.short_gross_bps[0]) == pytest.approx(10_000.0 * (100.1 - 100.7) / 100.1)
    assert t_25_500.label is not None
    assert int(t_25_500.label[0]) == price_movement_label(100.1, 100.3, 100.5, 100.7, min_tick=0.1)

    # Check attach_target, export_raw_ticks, concat streams, and event-driven decision grid.
    df = build_microstructure_features(quotes, decision_times_ms=d_ts)
    attached = attach_target(df, compute_forward_target(d_ts, quotes, latency_ms=25, horizon_ms=500, min_tick=0.1))
    assert "mid_ret_bps" in attached.columns
    assert "long_gross_bps" in attached.columns
    assert "label" in attached.columns

    exported = export_raw_ticks(quotes, TradeTickStream(q_ts[:2], bid[:2], qty[:2], np.array([True, False])))
    assert set(exported.keys()) == {"ts", "bid", "ask", "bid_qty", "ask_qty", "trade_ts", "trade_price", "trade_qty", "trade_is_sell"}

    merged_q = concat_quote_streams([quotes, quotes])
    assert len(merged_q) == 2 * len(quotes)
    assert bool(np.all(merged_q.ts_ms[1:] >= merged_q.ts_ms[:-1]))

    merged_t = concat_trade_streams([TradeTickStream(q_ts[:2], bid[:2], qty[:2], np.array([True, False]))])
    assert len(merged_t) == 2

    ev_grid = make_decision_grid(quotes, event_step=2)
    assert len(ev_grid) == 3


def test_precomputed_peer_and_spot_frames_expire_like_raw_streams() -> None:
    """A peer table that stops early must not be carried forward for the rest of the session."""
    base_ts = 1_711_584_000_000
    ts = base_ts + np.arange(60, dtype=np.int64) * 1_000
    bid = 100.0 + 0.01 * np.arange(60)
    quotes = QuoteTickStream(ts, bid, bid + 0.1, np.full(60, 2.0), np.full(60, 2.0))
    target = build_microstructure_features(quotes)
    peer = target.filter(pl.col("decision_time_ms") <= base_ts + 10_000)

    joined = add_cross_asset_features(target, peer_df=peer, spot_df=peer, delay_ms=50, max_quote_age_ms=5_000)
    cutoff_age = joined["decision_time_ms"].to_numpy() - 50 - (base_ts + 10_000)
    for col in ("btc_ofi_1s", "btc_ret_1s_bps", "spot_ret_1s_bps", "spot_perp_basis_bps"):
        finite = np.isfinite(joined[col].to_numpy())
        assert finite[(cutoff_age > 0) & (cutoff_age <= 5_000)].all(), col
        assert not finite[cutoff_age > 5_000].any(), col
