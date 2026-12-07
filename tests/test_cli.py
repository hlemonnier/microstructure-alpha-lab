"""Offline unit and integration tests for the concise lob-forge CLI."""

from __future__ import annotations

import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import polars as pl

from lob_forge.cli import build_parser, main

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_quotes_and_trades(tmp_path: Path, n_seconds: int = 180) -> tuple[Path, Path]:
    rng = np.random.default_rng(7)
    base_ts = 1_711_584_000_000  # 2024-03-28 00:00:00 UTC
    quotes_path = tmp_path / "BTCUSDT-bookTicker-2024-03-28.csv"
    trades_path = tmp_path / "BTCUSDT-aggTrades-2024-03-28.csv"

    mid = 70_000.0
    quote_rows: list[list[object]] = []
    trade_rows: list[list[object]] = []
    uid = 1
    tid = 1
    for sec in range(n_seconds):
        for sub in (100, 400, 700, 950):
            ts = base_ts + sec * 1000 + sub
            shock = float(rng.normal(0.0, 0.8))
            mid = max(60_000.0, round((mid + shock) * 10.0) / 10.0)
            bid = round(mid - 0.1, 1)
            ask = round(mid + 0.1, 1)
            bqty = round(float(rng.uniform(0.5, 4.0)), 3)
            aqty = round(float(rng.uniform(0.5, 4.0)), 3)
            quote_rows.append([uid, f"{bid:.2f}", f"{bqty:.3f}", f"{ask:.2f}", f"{aqty:.3f}", ts, ts + 2])
            uid += 1
            if sub in (400, 950):
                is_sell = bool(rng.random() < 0.5)
                px = bid if is_sell else ask
                qty = round(float(rng.uniform(0.05, 1.5)), 3)
                trade_rows.append([tid, f"{px:.2f}", f"{qty:.3f}", tid, tid, ts + 5, str(is_sell).lower()])
                tid += 1

    with quotes_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty", "transaction_time", "event_time"]
        )
        writer.writerows(quote_rows)

    with trades_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]
        )
        writer.writerows(trade_rows)

    return quotes_path, trades_path


def test_cli_registers_exactly_eight_concise_subcommands() -> None:
    parser = build_parser()
    subparsers_action = next(a for a in parser._actions if getattr(a, "choices", None) is not None)
    assert set(subparsers_action.choices.keys()) == {
        "fetch",
        "build-features",
        "horizon-decay",
        "backtest-taker",
        "backtest-mm",
        "replay-l2",
        "benchmark-cpp",
        "run-study",
    }


def test_cli_build_features_horizon_decay_taker_and_mm_offline(tmp_path: Path) -> None:
    quotes_path, trades_path = _write_synthetic_quotes_and_trades(tmp_path, n_seconds=180)
    feat_path = tmp_path / "features.parquet"

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(
            [
                "build-features",
                "--quotes",
                str(quotes_path),
                "--trades",
                str(trades_path),
                "--grid-ms",
                "1000",
                "--horizon-ms",
                "2000",
                "--latency-ms",
                "25",
                "--min-tick",
                "0.1",
                "--source-date",
                "2024-03-28",
                "--output",
                str(feat_path),
                "--json",
            ]
        )
    assert rc == 0
    feat_meta = json.loads(buf.getvalue())
    assert feat_meta["rows"] >= 150
    assert feat_path.is_file()

    # Horizon decay
    decay_out = tmp_path / "decay.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(
            [
                "horizon-decay",
                "--features",
                str(feat_path),
                "--quotes",
                str(quotes_path),
                "--horizons-ms",
                "500,2000",
                "--latencies-ms",
                "0,25",
                "--embargo-ms",
                "2000",
                "--no-decomposition",
                "--output",
                str(decay_out),
                "--json",
            ]
        )
    assert rc == 0
    decay_rows = json.loads(buf.getvalue())
    assert len(decay_rows) == 4
    assert decay_out.is_file()

    # Taker walk-forward backtest
    taker_out = tmp_path / "taker.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(
            [
                "backtest-taker",
                "--features",
                str(feat_path),
                "--model",
                "ridge",
                "--fee-grid",
                "0.0,1.0",
                "--thresholds",
                "0.0,0.5",
                "--purge-ms",
                "2000",
                "--embargo-ms",
                "2000",
                "--bootstrap-samples",
                "50",
                "--output",
                str(taker_out),
                "--json",
            ]
        )
    assert rc == 0
    taker_rows = json.loads(buf.getvalue())
    assert len(taker_rows) == 2
    assert taker_out.is_file()

    # Passive market-making A/B backtest with synthetic signals
    feat_df = pl.read_parquet(feat_path)
    sig_path = tmp_path / "signals.parquet"
    pl.DataFrame(
        {
            "signal_ts_ms": feat_df["decision_time_ms"],
            "alpha_bps": np.linspace(-0.8, 0.8, feat_df.height),
            "vol_bps": np.full(feat_df.height, 2.0),
        }
    ).write_parquet(sig_path)

    mm_out = tmp_path / "mm.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(
            [
                "backtest-mm",
                "--quotes",
                str(quotes_path),
                "--trades",
                str(trades_path),
                "--signals",
                str(sig_path),
                "--strategies",
                "naive_mm,inventory_mm,alpha_skew_mm",
                "--quote-notional",
                "5000",
                "--max-inventory-notional",
                "20000",
                "--output",
                str(mm_out),
                "--json",
            ]
        )
    assert rc == 0
    mm_data = json.loads(buf.getvalue())
    assert set(mm_data.keys()) == {"naive_mm", "inventory_mm", "alpha_skew_mm"}
    assert mm_out.is_file()


def test_cli_replay_l2_and_benchmark_cpp(tmp_path: Path) -> None:
    fixture = REPO_ROOT / "examples" / "fixtures" / "l2_replay_fixture.csv"
    out_l2 = tmp_path / "l2.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["replay-l2", "--input", str(fixture), "--output", str(out_l2), "--json"])
    assert rc == 0
    l2_res = json.loads(buf.getvalue())
    assert l2_res["events_total"] == 5
    assert l2_res["events_applied"] == 4
    assert l2_res["events_rejected"] == 1
    assert "SEQUENCE_GAP" in l2_res["error_counts"]

    out_bench = tmp_path / "bench.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["benchmark-cpp", "--events", "1000", "--depth", "10", "--output", str(out_bench), "--json"])
    assert rc == 0
    bench_res = json.loads(buf.getvalue())
    assert bench_res["num_events"] == 1000
    assert bench_res["mismatches"] == 0
    if bench_res["cpp_available"]:
        assert bench_res["parity_verified"] is True
