"""Offline unit and integration tests for the 11-subcommand lob-forge CLI."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from lob_forge.cli import build_parser, main

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_quotes_and_trades(
    tmp_path: Path,
    *,
    symbol: str = "BTCUSDT",
    date_str: str = "2024-03-28",
    base_price: float = 70_000.0,
    tick_size: float = 0.1,
    n_seconds: int = 180,
    seed: int = 7,
    base_ts: int = 1_711_584_000_000,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    quotes_path = tmp_path / f"{symbol}-bookTicker-{date_str}.csv"
    trades_path = tmp_path / f"{symbol}-aggTrades-{date_str}.csv"

    mid = base_price
    quote_rows: list[list[object]] = []
    trade_rows: list[list[object]] = []
    uid = 1
    tid = 1
    for sec in range(n_seconds):
        for sub in (100, 400, 700, 950):
            ts = base_ts + sec * 1000 + sub
            shock = float(rng.normal(0.0, tick_size * 8.0))
            mid = max(base_price * 0.5, round((mid + shock) / tick_size) * tick_size)
            bid = round(mid - tick_size, 4)
            ask = round(mid + tick_size, 4)
            bqty = round(float(rng.uniform(0.5, 4.0)), 3)
            aqty = round(float(rng.uniform(0.5, 4.0)), 3)
            quote_rows.append([uid, f"{bid:.4f}", f"{bqty:.3f}", f"{ask:.4f}", f"{aqty:.3f}", ts, ts + 2])
            uid += 1
            if sub in (400, 950):
                is_sell = bool(rng.random() < 0.5)
                px = bid if is_sell else ask
                qty = round(float(rng.uniform(0.05, 1.5)), 3)
                trade_rows.append([tid, f"{px:.4f}", f"{qty:.3f}", tid, tid, ts + 5, str(is_sell).lower()])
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


def _write_synthetic_bybit_l2_zip(raw_root: Path, *, symbol: str, session_date: str, start_ts_ms: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    zip_path = raw_root / "l2" / "bybit" / symbol / f"{session_date}_{symbol}_ob500.data.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    mid = 60_000.0 if symbol == "BTCUSDT" else 3_200.0
    tick = 0.1 if symbol == "BTCUSDT" else 0.01
    lines: list[str] = []
    uid = 100
    seq = 1000
    ts = start_ts_ms

    def _ladder(center: float) -> tuple[list[list[str]], list[list[str]]]:
        bs = [[f"{center - (k + 1) * tick:.2f}", f"{rng.uniform(0.5, 3.0):.4f}"] for k in range(12)]
        aks = [[f"{center + (k + 1) * tick:.2f}", f"{rng.uniform(0.5, 3.0):.4f}"] for k in range(12)]
        return bs, aks

    bids, asks = _ladder(mid)
    lines.append(
        json.dumps(
            {
                "topic": f"orderbook.500.{symbol}",
                "type": "snapshot",
                "ts": ts + 2,
                "cts": ts,
                "data": {"s": symbol, "b": bids, "a": asks, "seq": seq, "u": uid},
            }
        )
    )

    for step in range(1, 200):
        ts += 500
        seq += 5
        uid += 1
        if step % 10 == 0:
            mid = round(mid + float(rng.choice([-1, 1])) * tick, 2)
            b_u, a_u = _ladder(mid)
            ev_type = "snapshot"
        else:
            k = int(rng.integers(0, 10))
            b_u = [[f"{mid - (k + 1) * tick:.2f}", f"{rng.uniform(0.5, 4.0):.4f}"]]
            a_u = [[f"{mid + (k + 1) * tick:.2f}", f"{rng.uniform(0.5, 4.0):.4f}"]]
            ev_type = "delta"
        lines.append(
            json.dumps(
                {
                    "topic": f"orderbook.500.{symbol}",
                    "type": ev_type,
                    "ts": ts + 2,
                    "cts": ts,
                    "data": {"s": symbol, "b": b_u, "a": a_u, "seq": seq, "u": uid},
                }
            )
        )

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{session_date}_{symbol}_ob500.data", "\n".join(lines) + "\n")
    return zip_path


def test_cli_registers_exactly_eleven_concise_subcommands() -> None:
    parser = build_parser()
    subparsers_action = next(a for a in parser._actions if getattr(a, "choices", None) is not None)
    assert set(subparsers_action.choices.keys()) == {
        "fetch",
        "build-features",
        "horizon-decay",
        "backtest-taker",
        "backtest-mm",
        "backtest-dislocation",
        "replay-l2",
        "l2-study",
        "backtest-portfolio-mm",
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
                "naive_mm,inventory_mm,alpha_skew_mm,queue_preserve_mm",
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
    assert set(mm_data.keys()) == {"naive_mm", "inventory_mm", "alpha_skew_mm", "queue_preserve_mm"}
    assert mm_out.is_file()


def test_cli_backtest_mm_event_driven_and_pareto_offline(tmp_path: Path) -> None:
    tr_q, tr_t = _write_synthetic_quotes_and_trades(tmp_path, date_str="2024-03-27", n_seconds=90, seed=11)
    ev_q, ev_t = _write_synthetic_quotes_and_trades(
        tmp_path, date_str="2024-03-28", n_seconds=90, seed=12, base_ts=1_711_584_000_000 + 86_400_000
    )

    ev_out = tmp_path / "mm_event.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(
            [
                "backtest-mm",
                "--quotes",
                str(ev_q),
                "--trades",
                str(ev_t),
                "--train-quotes",
                str(tr_q),
                "--train-trades",
                str(tr_t),
                "--event-driven",
                "--strategies",
                "alpha_skew_mm,queue_preserve_mm",
                "--queue-preserve-fraction",
                "0.35",
                "--hysteresis-override-bps",
                "0.6",
                "--quote-notional",
                "5000",
                "--max-inventory-notional",
                "20000",
                "--output",
                str(ev_out),
                "--json",
            ]
        )
    assert rc == 0
    ev_data = json.loads(buf.getvalue())
    assert set(ev_data.keys()) == {"alpha_skew_mm", "queue_preserve_mm"}
    assert ev_out.is_file()

    pareto_out = tmp_path / "mm_pareto.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(
            [
                "backtest-mm",
                "--quotes",
                str(ev_q),
                "--trades",
                str(ev_t),
                "--pareto",
                "--latencies-ms",
                "0,25",
                "--passive-offsets",
                "0,1",
                "--vol-spread-mults",
                "0.0,0.25",
                "--queue-preserve-fractions",
                "0.0,0.35",
                "--quote-notional",
                "5000",
                "--max-inventory-notional",
                "20000",
                "--output",
                str(pareto_out),
                "--json",
            ]
        )
    assert rc == 0
    pareto_data = json.loads(buf.getvalue())
    assert len(pareto_data["latency_curve"]) == 8
    assert len(pareto_data["pareto_grid"]) == 8
    assert pareto_out.is_file()


def test_cli_backtest_portfolio_mm_offline(tmp_path: Path) -> None:
    btc_tr_q, _ = _write_synthetic_quotes_and_trades(
        tmp_path, symbol="BTCUSDT", date_str="2024-03-27", base_price=70_000.0, tick_size=0.1, n_seconds=120, seed=21
    )
    eth_tr_q, _ = _write_synthetic_quotes_and_trades(
        tmp_path, symbol="ETHUSDT", date_str="2024-03-27", base_price=3_500.0, tick_size=0.01, n_seconds=120, seed=22
    )
    btc_ev_q, btc_ev_t = _write_synthetic_quotes_and_trades(
        tmp_path,
        symbol="BTCUSDT",
        date_str="2024-03-28",
        base_price=70_000.0,
        tick_size=0.1,
        n_seconds=90,
        seed=23,
        base_ts=1_711_584_000_000 + 86_400_000,
    )
    eth_ev_q, eth_ev_t = _write_synthetic_quotes_and_trades(
        tmp_path,
        symbol="ETHUSDT",
        date_str="2024-03-28",
        base_price=3_500.0,
        tick_size=0.01,
        n_seconds=90,
        seed=24,
        base_ts=1_711_584_000_000 + 86_400_000,
    )
    out_path = tmp_path / "portfolio_mm.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(
            [
                "backtest-portfolio-mm",
                "--quotes",
                f"BTCUSDT={btc_ev_q}",
                f"ETHUSDT={eth_ev_q}",
                "--trades",
                f"BTCUSDT={btc_ev_t}",
                f"ETHUSDT={eth_ev_t}",
                "--beta-train-quotes",
                f"BTCUSDT={btc_tr_q}",
                f"ETHUSDT={eth_tr_q}",
                "--beta-return-interval-ms",
                "5000",
                "--tick-sizes",
                "BTCUSDT=0.1,ETHUSDT=0.01",
                "--lot-sizes",
                "BTCUSDT=0.001,ETHUSDT=0.001",
                "--hedge-symbol",
                "BTCUSDT",
                "--strategy",
                "inventory_mm",
                "--quote-notional",
                "5000",
                "--max-inventory-notional",
                "20000",
                "--hedge-trigger-usd",
                "12000",
                "--hedge-target-usd",
                "4000",
                "--output",
                str(out_path),
                "--json",
            ]
        )
    assert rc == 0
    payload = json.loads(buf.getvalue())
    assert payload["betas"]["BTCUSDT"] == 1.0
    assert set(payload["modes"].keys()) == {"isolated_mm", "portfolio_beta_skew_mm", "portfolio_btc_hedge_mm"}
    assert out_path.is_file()


def test_cli_l2_study_replay_and_benchmark_cpp(tmp_path: Path) -> None:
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

    # Offline real-schema Bybit L2 study subcommand
    raw_root = tmp_path / "data" / "raw"
    proc_root = tmp_path / "data" / "processed" / "l2"
    _write_synthetic_bybit_l2_zip(raw_root, symbol="BTCUSDT", session_date="2024-03-25", start_ts_ms=1_711_324_800_000, seed=31)
    _write_synthetic_bybit_l2_zip(
        raw_root, symbol="BTCUSDT", session_date="2024-03-26", start_ts_ms=1_711_324_800_000 + 86_400_000, seed=32
    )
    out_l2_study = tmp_path / "l2_study.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(
            [
                "l2-study",
                "--source",
                "bybit",
                "--symbols",
                "BTCUSDT",
                "--dates",
                "2024-03-25,2024-03-26",
                "--horizons-ms",
                "500,1000",
                "--raw-root",
                str(raw_root),
                "--processed-root",
                str(proc_root),
                "--no-hgb",
                "--no-download",
                "--allow-python-fallback",
                "--output",
                str(out_l2_study),
                "--json",
            ]
        )
    assert rc == 0
    l2_study_res = json.loads(buf.getvalue())
    assert l2_study_res["pooled_summary"]["telemetry"]["all_parity_passed"] is True
    assert out_l2_study.is_file()

    # The archives quote four size decimals, so a coarser size scale must be refused, not rounded.
    study_args = ["l2-study", "--symbols", "BTCUSDT", "--raw-root", str(raw_root), "--processed-root", str(proc_root)]
    with pytest.raises(ValueError, match="size_scale=100"):
        main([*study_args, "--no-download", "--allow-python-fallback", "--size-scale", "100"])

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


def test_cli_backtest_dislocation_offline(tmp_path: Path) -> None:
    from lob_forge.dislocation_strategy import FAST_TIMING_FEATURE_COLS, SLOW_BASE_FEATURE_COLS

    rng = np.random.default_rng(99)
    base_ts = 1_711_584_000_000
    n_tr, n_ev = 180, 120
    all_base = sorted(set(FAST_TIMING_FEATURE_COLS) | set(SLOW_BASE_FEATURE_COLS))

    def _make_df(start_ts: int, n: int, day: str) -> pl.DataFrame:
        ts = start_ts + np.arange(n, dtype=np.int64) * 1_000
        d: dict[str, object] = {"decision_time_ms": ts, "source_date": [day] * n}
        for c in all_base:
            d[c] = rng.normal(0.0, 1.0, size=n).astype(np.float64)
        d["mid_ret_L25_H1000"] = 0.5 * np.asarray(d["top_imbalance"], dtype=np.float64) + rng.normal(0.0, 0.2, size=n)
        d["mid_ret_L25_H60000"] = -2.5 * np.asarray(d["spot_perp_basis_bps"], dtype=np.float64) + rng.normal(
            0.0, 0.5, size=n
        )
        return pl.DataFrame(d)

    tr_path = tmp_path / "train.parquet"
    ev_path = tmp_path / "eval.parquet"
    _make_df(base_ts - 86_400_000, n_tr, "2024-03-27").write_parquet(tr_path)
    _make_df(base_ts, n_ev, "2024-03-28").write_parquet(ev_path)
    q_path, t_path = _write_synthetic_quotes_and_trades(tmp_path, n_seconds=n_ev, base_ts=base_ts, seed=13)
    out_json = tmp_path / "dislocation.json"

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(
            [
                "backtest-dislocation",
                "--symbol",
                "BTCUSDT",
                "--train-features",
                str(tr_path),
                "--eval-features",
                str(ev_path),
                "--eval-quotes",
                str(q_path),
                "--eval-trades",
                str(t_path),
                "--enter-threshold-bps",
                "2.0",
                "--bootstrap-samples",
                "50",
                "--output",
                str(out_json),
                "--json",
            ]
        )
    assert rc == 0
    payload = json.loads(buf.getvalue())
    assert set(payload["modes"].keys()) == {"hysteresis_taker", "timed_taker", "timed_hybrid"}
    assert out_json.is_file()


def _reject_constant(token: str) -> object:
    raise AssertionError(f"CLI emitted non-standard JSON token {token}")


def test_backtest_taker_single_day_split_purges_overlapping_labels(tmp_path: Path, monkeypatch) -> None:
    """Fewer than three dates falls back to a row split, which must still honour the time purge."""
    import lob_forge.cli as cli

    quotes_path, trades_path = _write_synthetic_quotes_and_trades(tmp_path, n_seconds=1_200)
    features = tmp_path / "features.parquet"
    with redirect_stdout(io.StringIO()):
        main(
            ["build-features", "--quotes", str(quotes_path), "--trades", str(trades_path), "--horizon-ms", "60000",
             "--latency-ms", "25", "--source-date", "2024-03-28", "--output", str(features)]
        )

    seen: dict[str, object] = {}
    real_run = cli.run_purged_taker_walk_forward

    def _spy(df, feature_cols, folds, **kwargs):
        seen["df"], seen["folds"] = df, folds
        return real_run(df, feature_cols, folds, **kwargs)

    monkeypatch.setattr(cli, "run_purged_taker_walk_forward", _spy)
    purge_ms, embargo_ms = 30_000, 45_000
    with redirect_stdout(io.StringIO()):
        rc = main(
            ["backtest-taker", "--features", str(features), "--fee-grid", "0.0", "--bootstrap-samples", "20",
             "--purge-ms", str(purge_ms), "--embargo-ms", str(embargo_ms)]
        )
    assert rc == 0
    decision = seen["df"]["decision_time_ms"].to_numpy()  # type: ignore[index]
    label_end = seen["df"]["exit_ts_ms"].to_numpy()  # type: ignore[index]
    folds = seen["folds"]
    assert folds
    for fold in folds:  # type: ignore[attr-defined]
        for prior, following in ((fold.train_idx, fold.val_idx), (fold.val_idx, fold.test_idx)):
            boundary = decision[following].min()
            assert prior.size > 0
            assert label_end[prior].max() < boundary - embargo_ms
            assert decision[prior].max() < boundary - purge_ms - embargo_ms
        assert fold.train_purged > 0 and fold.val_purged > 0


def _write_dislocation_inputs(tmp_path: Path, *, train_start: int, n_train: int, eval_start: int) -> list[str]:
    from lob_forge.dislocation_strategy import FAST_TIMING_FEATURE_COLS, SLOW_BASE_FEATURE_COLS

    rng = np.random.default_rng(5)
    for name, start, n in (("train", train_start, n_train), ("eval", eval_start, 120)):
        frame: dict[str, object] = {"decision_time_ms": start + np.arange(n, dtype=np.int64) * 1_000}
        for col in sorted(set(FAST_TIMING_FEATURE_COLS) | set(SLOW_BASE_FEATURE_COLS)):
            frame[col] = rng.normal(size=n)
        frame["mid_ret_L25_H1000"] = rng.normal(size=n)
        frame["mid_ret_L25_H60000"] = rng.normal(size=n)
        pl.DataFrame(frame).write_parquet(tmp_path / f"{name}.parquet")
    q_path, _ = _write_synthetic_quotes_and_trades(tmp_path, n_seconds=120, base_ts=eval_start)
    return [
        "backtest-dislocation", "--train-features", str(tmp_path / "train.parquet"),
        "--eval-features", str(tmp_path / "eval.parquet"), "--eval-quotes", str(q_path),
        "--modes", "timed_taker", "--bootstrap-samples", "20", "--json",
    ]


def test_backtest_dislocation_rejects_eval_data_that_precedes_training(tmp_path: Path) -> None:
    base = 1_711_584_000_000
    args = _write_dislocation_inputs(tmp_path, train_start=base + 86_400_000, n_train=300, eval_start=base)
    with pytest.raises(ValueError, match="training features must end before evaluation features begin"):
        main(args)


def test_backtest_dislocation_purges_training_labels_that_reach_evaluation(tmp_path: Path, monkeypatch) -> None:
    import lob_forge.cli as cli

    base = 1_711_584_000_000
    args = _write_dislocation_inputs(tmp_path, train_start=base, n_train=300, eval_start=base + 300_000)
    fitted_rows: list[int] = []
    real_fit = cli.fit_dual_horizon_model

    def _spy(x_fast, y_fast, x_slow, y_slow, **kwargs):
        fitted_rows.append(len(y_slow))
        assert len(x_fast) == len(y_fast) == len(x_slow) == len(y_slow)
        return real_fit(x_fast, y_fast, x_slow, y_slow, **kwargs)

    monkeypatch.setattr(cli, "fit_dual_horizon_model", _spy)
    with redirect_stdout(io.StringIO()):
        assert main(args) == 0
    # Labels end 60.025 s after decision time. The row at 239 s ends just before evaluation starts at 300 s; later rows do not.
    assert fitted_rows == [240]


def test_replay_l2_rejects_mixed_instruments(tmp_path: Path) -> None:
    path = tmp_path / "mixed.csv"
    path.write_text(
        "event_type,exchange_timestamp,local_timestamp,side,price,size,sequence,update_id,venue,symbol\n"
        "snapshot,1,2,bid,100,1,1,1,bybit,BTCUSDT\n"
        "snapshot,1,2,ask,101,1,1,1,bybit,BTCUSDT\n"
        "delta,2,3,bid,50,9,2,2,bybit,ETHUSDT\n"
    )
    for backend in ("cpp", "python"):
        with pytest.raises(ValueError, match="mixed venue/symbol"):
            main(["replay-l2", "--input", str(path), "--backend", backend, "--json"])


def test_json_output_is_standard_json_when_metrics_are_undefined(tmp_path: Path) -> None:
    quotes_path, trades_path = _write_synthetic_quotes_and_trades(tmp_path, n_seconds=180)
    features = tmp_path / "features.parquet"
    decay_path = tmp_path / "decay.json"
    with redirect_stdout(io.StringIO()):
        main(["build-features", "--quotes", str(quotes_path), "--trades", str(trades_path), "--output", str(features)])
    buf = io.StringIO()
    with redirect_stdout(buf):
        main(
            ["horizon-decay", "--features", str(features), "--quotes", str(quotes_path), "--horizons-ms", "1000",
             "--latencies-ms", "25", "--embargo-ms", "1000", "--no-decomposition", "--output", str(decay_path), "--json"]
        )
    for text in (buf.getvalue(), decay_path.read_text()):
        rows = json.loads(text, parse_constant=_reject_constant)
        assert rows[0]["total_log_loss"] is None
        assert rows[0]["oos_r2"] is not None
