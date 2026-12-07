"""Offline synthetic end-to-end test for scripts/run_market_study.py (zero network calls)."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import numpy as np
import yaml

from lob_forge.binance_vision import archive_key

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_study_runner() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "run_market_study.py"
    spec = importlib.util.spec_from_file_location("_run_market_study_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_zip_csv(zip_path: Path, inner_name: str, header: list[str] | None, rows: list[list[object]]) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf)
    if header is not None:
        writer.writerow(header)
    writer.writerows(rows)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(inner_name, buf.getvalue().encode("utf-8"))


def _populate_synthetic_binance_vision_cache(raw_root: Path, dates: list[str], symbols: list[str]) -> None:
    rng = np.random.default_rng(123)
    base_prices = {"BTCUSDT": 70_000.0, "ETHUSDT": 3_500.0, "SOLUSDT": 190.0}
    ticks = {"BTCUSDT": 0.1, "ETHUSDT": 0.01, "SOLUSDT": 0.001}

    for day in dates:
        day_start_ms = int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
        # Generate shared latent market factor across 180 seconds so cross-asset correlations are realistic
        n_sec = 180
        latent_drift = rng.normal(0.0, 0.35, size=n_sec)

        for sym in symbols:
            mid = base_prices[sym]
            tk = ticks[sym]
            q_rows: list[list[object]] = []
            t_rows: list[list[object]] = []
            s_rows: list[list[object]] = []
            uid = 1
            tid = 1
            for sec in range(n_sec):
                # Inject a mild predictable drift into quotes & spot trades
                step_bps = latent_drift[sec] + float(rng.normal(0.0, 0.4))
                for sub in (50, 300, 600, 900):
                    ts = day_start_ms + sec * 1000 + sub
                    mid = max(tk * 100.0, round((mid * (1.0 + step_bps * 1e-4 / 4.0)) / tk) * tk)
                    bid = round(mid - tk, 4)
                    ask = round(mid + tk, 4)
                    # Mild OFI / imbalance signal aligned with next-second latent drift
                    tilt = 1.0 if (sec + 1 < n_sec and latent_drift[sec + 1] > 0) else -1.0
                    bqty = round(max(0.2, float(rng.uniform(1.0, 4.0) + 0.6 * tilt)), 3)
                    aqty = round(max(0.2, float(rng.uniform(1.0, 4.0) - 0.6 * tilt)), 3)
                    q_rows.append([uid, f"{bid:.4f}", f"{bqty:.3f}", f"{ask:.4f}", f"{aqty:.3f}", ts, ts + 2])
                    uid += 1
                    if sub in (300, 900):
                        is_sell = bool(rng.random() < (0.42 if tilt > 0 else 0.58))
                        px = bid if is_sell else ask
                        qty = round(float(rng.uniform(0.5, 3.0)), 3)
                        t_rows.append([tid, f"{px:.4f}", f"{qty:.3f}", tid, tid, ts + 5, str(is_sell).lower()])
                        spot_px = round(px * (1.0 - 0.0005), 4)
                        # Headerless 8-col Spot aggTrades matching real Binance Vision schema
                        s_rows.append([tid, f"{spot_px:.4f}", f"{qty:.3f}", tid, tid, ts + 1, str(is_sell), "True"])
                        tid += 1

            q_key = archive_key(market="futures/um", frequency="daily", dataset="bookTicker", symbol=sym, date_value=day)
            t_key = archive_key(market="futures/um", frequency="daily", dataset="aggTrades", symbol=sym, date_value=day)
            s_key = archive_key(market="spot", frequency="daily", dataset="aggTrades", symbol=sym, date_value=day)
            _write_zip_csv(
                raw_root / q_key,
                f"{sym}-bookTicker-{day}.csv",
                ["update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty", "transaction_time", "event_time"],
                q_rows,
            )
            _write_zip_csv(
                raw_root / t_key,
                f"{sym}-aggTrades-{day}.csv",
                ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"],
                t_rows,
            )
            _write_zip_csv(
                raw_root / s_key,
                f"{sym}-aggTrades-{day}.csv",
                None,
                s_rows,
            )


def test_run_market_study_synthetic_e2e_offline(tmp_path: Path) -> None:
    runner = _load_study_runner()
    symbols = ["BTCUSDT", "ETHUSDT"]
    dev_dates = ["2024-03-25", "2024-03-26"]
    holdout_dates = ["2024-03-27"]
    raw_root = tmp_path / "data" / "raw"
    _populate_synthetic_binance_vision_cache(raw_root, dev_dates + holdout_dates, symbols)

    cfg = {
        "study_name": "synthetic_offline_test",
        "paths": {
            "raw_data_dir": "data/raw",
            "processed_data_dir": "data/processed",
            "holdout_manifest": "data/processed/holdout_manifest.json",
            "summary_json": "docs/study_summary.json",
            "figures_dir": "docs/figures",
        },
        "universe": {
            "symbols": symbols,
            "instruments": {
                "BTCUSDT": {"tick_size": 0.1, "lot_size": 0.001},
                "ETHUSDT": {"tick_size": 0.01, "lot_size": 0.001},
            },
            "perp_market": "futures/um",
            "spot_market": "spot",
            "datasets": {"perp_quotes": "bookTicker", "perp_trades": "aggTrades", "spot_trades": "aggTrades"},
        },
        "dates": {
            "full": {"dev_dates": dev_dates, "holdout_dates": holdout_dates, "rationale": "Synthetic test"},
            "fast": {"dev_dates": dev_dates, "holdout_dates": holdout_dates, "rationale": "Synthetic fast test"},
        },
        "sampling": {"decision_grid_ms": 1000, "max_quote_age_ms": 5000, "verify_checksums": False, "download_workers": 2},
        "study_a_horizon_taker": {
            "horizons_ms": [500, 1000, 2000],
            "latencies_ms": [0, 25],
            "primary_horizon_ms": 2000,
            "primary_latency_ms": 25,
            "taker_fee_tiers_bps": [0.0, 2.0],
            "ridge_alphas": [100.0],
            "purge_gap_ms": 2000,
            "embargo_ms": 2000,
        },
        "study_b_market_making": {
            "alpha_horizon_ms": 1000,
            "strategies": ["naive_mm", "inventory_mm", "alpha_skew_mm"],
            "order_latency_ms": 25,
            "cancel_latency_ms": 25,
            "latency_stress_ms": [25, 100],
            "queue_position_scale": 1.0,
            "cancel_ahead_fraction": 0.5,
            "maker_fee_tiers_bps": [-0.2, 0.0, 0.5],
            "markout_horizons_ms": [100, 1000, 5000],
            "quote_notional_usd": 5000.0,
            "max_inventory_notional_usd": 20000.0,
        },
        "study_c_cross_asset": {
            "cross_feed_delays_ms": [25, 50],
            "primary_delay_ms": 25,
            "btc_lead_targets": ["ETHUSDT"],
            "utc_sessions": {"asia": [0, 8], "europe": [8, 16], "us": [16, 24]},
            "vol_terciles": 3,
        },
        "inference": {"bootstrap_samples": 40, "expected_block_size": 5, "confidence_level": 0.95, "random_seed": 42},
        "cpp_benchmark": {"n_events": 1000, "seed": 42},
    }
    cfg_path = tmp_path / "study.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    summary = runner.run_study_from_config(
        cfg_path,
        fast=True,
        skip_download=True,
        base_dir=tmp_path,
        include_depth_scaling=False,
    )

    summary_path = tmp_path / "docs" / "study_summary.json"
    assert summary_path.is_file()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["metadata"]["archive_count"] == 18
    assert loaded["metadata"]["dev_dates"] == dev_dates
    assert loaded["metadata"]["holdout_dates"] == holdout_dates
    assert set(loaded["study_a_horizon_taker"]["symbols"].keys()) == {"BTCUSDT", "ETHUSDT"}
    assert set(loaded["study_b_market_making"]["symbols"].keys()) == {"BTCUSDT", "ETHUSDT"}
    assert set(loaded["study_c_cross_asset"]["symbols"].keys()) == {"BTCUSDT", "ETHUSDT"}
    assert loaded["cpp_benchmark"]["mismatches"] == 0
    assert (tmp_path / "data" / "processed" / "holdout_manifest.json").is_file()

    for fig_name in (
        "horizon_latency_decay.png",
        "maker_adverse_selection.png",
        "cross_asset_regime_attribution.png",
        "cpp_replay_benchmark.png",
    ):
        fig_path = tmp_path / "docs" / "figures" / fig_name
        assert fig_path.is_file() and fig_path.stat().st_size > 10_000
    assert len(summary["metadata"]["figures"]) == 4
