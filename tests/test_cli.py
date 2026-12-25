"""Offline unit and integration tests for the 11-subcommand lob-forge CLI."""

from __future__ import annotations

import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_market_study import _populate_synthetic_bybit_l2_cache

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


def _run_json(*args: object) -> Any:
    """Run a command that must succeed and return what it prints for --json."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main([*map(str, args), "--json"]) == 0
    return json.loads(buf.getvalue())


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
    feat_meta = _run_json(
        "build-features", "--quotes", quotes_path, "--trades", trades_path, "--grid-ms", 1000, "--horizon-ms", 2000,
        "--latency-ms", 25, "--min-tick", 0.1, "--source-date", "2024-03-28", "--output", feat_path,
    )
    assert feat_meta["rows"] >= 150
    assert feat_path.is_file()

    decay_out = tmp_path / "decay.json"
    decay_rows = _run_json(
        "horizon-decay", "--features", feat_path, "--quotes", quotes_path, "--horizons-ms", "500,2000",
        "--latencies-ms", "0,25", "--embargo-ms", 2000, "--no-decomposition", "--output", decay_out,
    )
    assert len(decay_rows) == 4
    assert decay_out.is_file()

    taker_out = tmp_path / "taker.json"
    taker_rows = _run_json(
        "backtest-taker", "--features", feat_path, "--model", "ridge", "--fee-grid", "0.0,1.0", "--thresholds", "0.0,0.5",
        "--purge-ms", 2000, "--embargo-ms", 2000, "--bootstrap-samples", 50, "--output", taker_out,
    )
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
    mm_data = _run_json(
        "backtest-mm", "--quotes", quotes_path, "--trades", trades_path, "--signals", sig_path,
        "--strategies", "naive_mm,inventory_mm,alpha_skew_mm,queue_preserve_mm",
        "--quote-notional", 5000, "--max-inventory-notional", 20000, "--output", mm_out,
    )
    assert set(mm_data.keys()) == {"naive_mm", "inventory_mm", "alpha_skew_mm", "queue_preserve_mm"}
    assert mm_out.is_file()


def test_cli_backtest_mm_event_driven_and_pareto_offline(tmp_path: Path) -> None:
    tr_q, tr_t = _write_synthetic_quotes_and_trades(tmp_path, date_str="2024-03-27", n_seconds=90, seed=11)
    ev_q, ev_t = _write_synthetic_quotes_and_trades(
        tmp_path, date_str="2024-03-28", n_seconds=90, seed=12, base_ts=1_711_584_000_000 + 86_400_000
    )

    ev_out = tmp_path / "mm_event.json"
    ev_data = _run_json(
        "backtest-mm", "--quotes", ev_q, "--trades", ev_t, "--train-quotes", tr_q, "--train-trades", tr_t,
        "--event-driven", "--strategies", "alpha_skew_mm,queue_preserve_mm", "--queue-preserve-fraction", 0.35,
        "--hysteresis-override-bps", 0.6, "--quote-notional", 5000, "--max-inventory-notional", 20000, "--output", ev_out,
    )
    assert set(ev_data.keys()) == {"alpha_skew_mm", "queue_preserve_mm"}
    assert ev_out.is_file()

    pareto_out = tmp_path / "mm_pareto.json"
    pareto_data = _run_json(
        "backtest-mm", "--quotes", ev_q, "--trades", ev_t, "--pareto", "--latencies-ms", "0,25", "--passive-offsets", "0,1",
        "--vol-spread-mults", "0.0,0.25", "--queue-preserve-fractions", "0.0,0.35",
        "--quote-notional", 5000, "--max-inventory-notional", 20000, "--output", pareto_out,
    )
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
    payload = _run_json(
        "backtest-portfolio-mm", "--quotes", f"BTCUSDT={btc_ev_q}", f"ETHUSDT={eth_ev_q}",
        "--trades", f"BTCUSDT={btc_ev_t}", f"ETHUSDT={eth_ev_t}",
        "--beta-train-quotes", f"BTCUSDT={btc_tr_q}", f"ETHUSDT={eth_tr_q}", "--beta-return-interval-ms", 5000,
        "--tick-sizes", "BTCUSDT=0.1,ETHUSDT=0.01", "--lot-sizes", "BTCUSDT=0.001,ETHUSDT=0.001",
        "--hedge-symbol", "BTCUSDT", "--strategy", "inventory_mm", "--quote-notional", 5000,
        "--max-inventory-notional", 20000, "--hedge-trigger-usd", 12000, "--hedge-target-usd", 4000, "--output", out_path,
    )
    assert payload["betas"]["BTCUSDT"] == 1.0
    assert set(payload["modes"].keys()) == {"isolated_mm", "portfolio_beta_skew_mm", "portfolio_btc_hedge_mm"}
    assert out_path.is_file()


def test_cli_l2_study_replay_and_benchmark_cpp(tmp_path: Path) -> None:
    fixture = REPO_ROOT / "examples" / "fixtures" / "l2_replay_fixture.csv"
    l2_res = _run_json("replay-l2", "--input", fixture, "--output", tmp_path / "l2.json")
    assert l2_res["events_total"] == 5
    assert l2_res["events_applied"] == 4
    assert l2_res["events_rejected"] == 1
    assert "SEQUENCE_GAP" in l2_res["error_counts"]

    # Offline real-schema Bybit L2 study subcommand
    raw_root = tmp_path / "data" / "raw"
    proc_root = tmp_path / "data" / "processed" / "l2"
    _populate_synthetic_bybit_l2_cache(raw_root, ["2024-03-25", "2024-03-26"], ["BTCUSDT"])
    out_l2_study = tmp_path / "l2_study.json"
    l2_study_res = _run_json(
        "l2-study", "--source", "bybit", "--symbols", "BTCUSDT", "--dates", "2024-03-25,2024-03-26",
        "--horizons-ms", "500,1000", "--raw-root", raw_root, "--processed-root", proc_root,
        "--no-hgb", "--no-download", "--allow-python-fallback", "--output", out_l2_study,
    )
    assert l2_study_res["pooled_summary"]["telemetry"]["all_parity_passed"] is True
    assert out_l2_study.is_file()

    # The archives quote four size decimals, so a coarser size scale must be refused, not rounded.
    study_args = ["l2-study", "--symbols", "BTCUSDT", "--raw-root", str(raw_root), "--processed-root", str(proc_root)]
    with pytest.raises(ValueError, match="size_scale=100"):
        main([*study_args, "--no-download", "--allow-python-fallback", "--size-scale", "100"])

    bench_res = _run_json("benchmark-cpp", "--events", 1000, "--depth", 10, "--output", tmp_path / "bench.json")
    assert bench_res["num_events"] == 1000
    assert bench_res["mismatches"] == 0
    if bench_res["cpp_available"]:
        assert bench_res["parity_verified"] is True


def test_cli_backtest_dislocation_offline(tmp_path: Path) -> None:
    base = 1_711_584_000_000
    args = _write_dislocation_inputs(tmp_path, train_start=base - 86_400_000, n_train=180, eval_start=base)
    trades_path = tmp_path / "BTCUSDT-aggTrades-2024-03-28.csv"
    out_json = tmp_path / "dislocation.json"
    payload = _run_json(*args, "--eval-trades", trades_path, "--enter-threshold-bps", 0.001, "--output", out_json)
    assert set(payload["modes"].keys()) == {"hysteresis_taker", "timed_taker", "timed_hybrid"}
    assert all(mode["n_trades"] > 0 for mode in payload["modes"].values())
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
        "--bootstrap-samples", "20",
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
        assert main([*args, "--modes", "timed_taker"]) == 0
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
