"""Offline synthetic end-to-end test for scripts/run_market_study.py (zero network calls)."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest
import yaml

from lob_forge import binance_vision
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
        n_sec = 180
        vol_scale = 0.18 if day.startswith("2023-") else 0.35
        latent_drift = rng.normal(0.0, vol_scale, size=n_sec)

        for sym in symbols:
            mid = base_prices[sym]
            tk = ticks[sym]
            q_rows: list[list[object]] = []
            t_rows: list[list[object]] = []
            s_rows: list[list[object]] = []
            uid = 1
            tid = 1
            for sec in range(n_sec):
                step_bps = latent_drift[sec] + float(rng.normal(0.0, vol_scale))
                for sub in (50, 300, 600, 900):
                    ts = day_start_ms + sec * 1000 + sub
                    mid = max(tk * 100.0, round((mid * (1.0 + step_bps * 1e-4 / 4.0)) / tk) * tk)
                    bid = round(mid - tk, 4)
                    ask = round(mid + tk, 4)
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
            _write_zip_csv(raw_root / s_key, f"{sym}-aggTrades-{day}.csv", None, s_rows)


def _populate_synthetic_bybit_l2_cache(raw_root: Path, dates: list[str], symbols: list[str]) -> None:
    rng = np.random.default_rng(77)
    for sym in symbols:
        base_mid = 65_000.0 if sym == "BTCUSDT" else 3_300.0
        tick = 0.1 if sym == "BTCUSDT" else 0.01
        for day in dates:
            start_ts = int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
            zip_path = raw_root / "l2" / "bybit" / sym / f"{day}_{sym}_ob500.data.zip"
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            mid = base_mid
            uid = 100
            seq = 1000
            ts = start_ts
            lines: list[str] = []

            def _ladder(center: float, tk: float = tick) -> tuple[list[list[str]], list[list[str]]]:
                bs = [[f"{center - (k + 1) * tk:.2f}", f"{rng.uniform(0.8, 3.0):.4f}"] for k in range(12)]
                aks = [[f"{center + (k + 1) * tk:.2f}", f"{rng.uniform(0.8, 3.0):.4f}"] for k in range(12)]
                return bs, aks

            bids, asks = _ladder(mid)
            lines.append(
                json.dumps(
                    {
                        "topic": f"orderbook.500.{sym}",
                        "type": "snapshot",
                        "ts": ts + 2,
                        "cts": ts,
                        "data": {"s": sym, "b": bids, "a": asks, "seq": seq, "u": uid},
                    }
                )
            )
            for step in range(1, 220):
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
                            "topic": f"orderbook.500.{sym}",
                            "type": ev_type,
                            "ts": ts + 2,
                            "cts": ts,
                            "data": {"s": sym, "b": b_u, "a": a_u, "seq": seq, "u": uid},
                        }
                    )
                )
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(f"{day}_{sym}_ob500.data", "\n".join(lines) + "\n")


def test_fast_windows_respect_full_development_across_regimes() -> None:
    runner = _load_study_runner()
    cfg = yaml.safe_load((REPO_ROOT / "configs/study.yaml").read_text())
    for mode in ("full", "fast"):
        assert len(runner._extract_regimes(cfg, mode)) == 2

    windows = cfg["regimes"]["volatile_2024q1"]
    windows["fast"]["holdout_dates"] = windows["full"]["holdout_dates"][:1]
    with pytest.raises(ValueError, match="full development"):
        runner._extract_regimes(cfg, "fast")
    with pytest.raises(ValueError, match="full development"):
        runner._extract_regimes({"dates": windows}, "fast")

    # A full test day from one regime cannot train or be scored again in another.
    other = cfg["regimes"]["calm_2023q3"]["full"]
    other["holdout_dates"] = windows["full"]["dev_dates"][:1]
    with pytest.raises(ValueError, match="regimes"):
        runner._extract_regimes(cfg, "full")
    other["holdout_dates"] = windows["full"]["holdout_dates"][:1]
    with pytest.raises(ValueError, match="regimes"):
        runner._extract_regimes(cfg, "full")


@pytest.mark.parametrize("days", [
    ["2024-03-26", "2024-03-25"],
    ["2024-03-25", "2024-03-25"],
    ["2024-02-31"],
    ["2024-3-1"],
])
def test_bad_dates_fail_before_market_data_access(tmp_path: Path, days: list[str]) -> None:
    runner = _load_study_runner()
    cfg = yaml.safe_load((REPO_ROOT / "configs/study.yaml").read_text())
    cfg["regimes"]["volatile_2024q1"]["full"]["dev_dates"] = days
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="dev_dates"):
        runner.run_study_from_config(path, base_dir=tmp_path, skip_download=True)
    assert list(tmp_path.iterdir()) == [path]


def test_study_refresh_rejects_mixed_windows_before_writes(tmp_path: Path) -> None:
    runner = _load_study_runner()
    cfg = REPO_ROOT / "configs/study.yaml"
    pinned = json.loads((REPO_ROOT / "docs/study_summary.json").read_text())
    path = tmp_path / "summary.json"
    args = ["--config", str(cfg), "--update-study-f", "--output-summary", str(path),
            "--figures-dir", str(tmp_path / "figures")]
    path.write_text(json.dumps(pinned))
    with pytest.raises(ValueError, match="mode"):
        runner.main([*args, "--fast"])
    pinned["multi_regime"]["regimes"]["calm_2023q3"]["holdout_dates"] = ["2099-01-01"]
    path.write_text(json.dumps(pinned))
    with pytest.raises(ValueError, match="holdout_dates"):
        runner.main(args)
    assert json.loads(path.read_text()) == pinned
    assert list(tmp_path.iterdir()) == [path]


def test_run_market_study_synthetic_e2e_offline(tmp_path: Path) -> None:
    runner = _load_study_runner()
    symbols = ["BTCUSDT", "ETHUSDT"]
    vol_dev = ["2024-03-25", "2024-03-26"]
    vol_ho = ["2024-03-27"]
    calm_dev = ["2023-08-07", "2023-08-08"]
    calm_ho = ["2023-08-09"]
    raw_root = tmp_path / "data" / "raw"
    _populate_synthetic_binance_vision_cache(raw_root, vol_dev + vol_ho + calm_dev + calm_ho, symbols)
    _populate_synthetic_bybit_l2_cache(raw_root, ["2024-03-25", "2024-03-26"], symbols)

    cfg = {
        "study_name": "synthetic_phase2_offline_test",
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
            "full": {"dev_dates": vol_dev + vol_ho, "holdout_dates": ["2024-03-28"], "rationale": "Synthetic test"},
            "fast": {"dev_dates": vol_dev, "holdout_dates": vol_ho, "rationale": "Synthetic fast test"},
        },
        "regimes": {
            "volatile_2024q1": {
                "label": "Volatile (Mar 2024)",
                "full": {"dev_dates": vol_dev + vol_ho, "holdout_dates": ["2024-03-28"]},
                "fast": {"dev_dates": vol_dev, "holdout_dates": vol_ho},
                "rationale": "Synthetic volatile regime",
            },
            "calm_2023q3": {
                "label": "Calm (Aug 2023)",
                "full": {"dev_dates": calm_dev + calm_ho, "holdout_dates": ["2023-08-10"]},
                "fast": {"dev_dates": calm_dev, "holdout_dates": calm_ho},
                "rationale": "Synthetic calm regime",
            },
        },
        "sampling": {"decision_grid_ms": 1000, "max_quote_age_ms": 5000, "verify_checksums": False, "download_workers": 2},
        "study_a_horizon_taker": {
            "horizons_ms": [500, 1000, 2000],
            "latencies_ms": [0, 25],
            "primary_horizon_ms": 2000,
            "primary_latency_ms": 25,
            "taker_fee_tiers_bps": [0.0, 2.0],
            "ridge_alpha": 100.0,
            "purge_gap_ms": 2000,
            "embargo_ms": 2000,
            "online_rls": {
                "horizon_ms": 1000,
                "latency_ms": 25,
                "half_lives_sec": [1800, 7200],
                "ridge_alpha": 100.0,
                "standardize": "online",
                "clip_z": 10.0,
            },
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
            "alpha_skew_weights": [1.0, 2.0],
            "alpha_cancel_threshold_std_mults": [0.5, 1.0, 1.5],
        },
        "study_b2_mm_frontier": {
            "enabled": True,
            "symbols": ["BTCUSDT"],
            "alpha_horizon_ms": 1000,
            "alpha_latency_ms": 25,
            "event_min_interval_ms": 100,
            "latencies_ms": [0, 25],
            "pareto_latency_ms": 25,
            "passive_offset_grid": [0, 1],
            "vol_spread_grid": [0.0, 0.25],
            "queue_preserve_grid": [0.0, 0.35],
            "maker_fee_tiers_bps": [-0.2, 0.0],
            "markout_horizon_ms": 1000,
            "queue_rebate_frontier": {
                "enabled": True,
                "queue_scales": [0.0, 1.0],
                "maker_fee_tiers_bps": [0.0, -0.2, -0.4],
                "latency_ms": 25,
                "regimes": ["volatile_2024q1", "calm_2023q3"],
            },
        },
        "study_c_cross_asset": {
            "cross_feed_delays_ms": [25, 50],
            "primary_delay_ms": 25,
            "btc_lead_targets": ["ETHUSDT"],
            "utc_sessions": {"asia": [0, 8], "europe": [8, 16], "us": [16, 24]},
            "vol_terciles": 3,
        },
        "study_d_real_l2": {
            "enabled": True,
            "source_id": "bybit",
            "symbols": symbols,
            "session_dates": ["2024-03-25", "2024-03-26"],
            "horizons_ms": [500, 1000],
            "latency_ms": 25,
            "grid_ms": 1000,
            "include_hgb": False,
            "processed_dir": "data/processed/l2",
        },
        "study_e_portfolio_mm": {
            "enabled": True,
            "hedge_symbol": "BTCUSDT",
            "symbols": symbols,
            "modes": ["isolated_mm", "portfolio_beta_skew_mm", "portfolio_btc_hedge_mm"],
            "beta_return_interval_ms": 5000,
            "order_latency_ms": 25,
            "cancel_latency_ms": 25,
            "maker_fee_bps": 0.0,
            "hedge_taker_fee_bps": 2.0,
            "quote_notional_usd": 5000.0,
            "max_inventory_notional_usd": 20000.0,
            "hedge_trigger_usd": 12000.0,
            "hedge_target_usd": 4000.0,
            "hedge_cooldown_ms": 5000,
            "initial_capital_usd": 100000.0,
            "equity_sample_interval_ms": 5000,
        },
        "study_f_dislocation_alpha": {
            "enabled": True,
            "symbols": symbols,
            "modes": ["hysteresis_taker", "timed_taker", "timed_hybrid"],
            "candidate_thresholds_bps": [1.5, 2.5],
            "min_dev_trades": 1,
            "calibration_taker_fee_bps": 1.0,
            "taker_fee_tiers_bps": [0.5, 1.0, 2.0],
            "maker_fee_tiers_bps": [0.0, -0.2],
            "latency_ms": 25,
            "cancel_latency_ms": 25,
            "max_hold_s": 60,
            "cooldown_s": 2,
            "max_passive_wait_ms": 5000,
            "order_notional_usd": 5000.0,
            "queue_position_scale": 1.0,
            "purge_ms": 2000,
            "embargo_ms": 2000,
        },
        "inference": {"bootstrap_samples": 40, "expected_block_size": 5, "confidence_level": 0.95, "random_seed": 42},
        "cpp_benchmark": {"n_events": 1000, "seed": 42},
    }
    cfg_path = tmp_path / "study.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # A quick reproduction must leave the published evidence intact.
    published = [tmp_path / "docs/study_summary.json", tmp_path / "docs/figures/cpp_replay_benchmark.png",
                 tmp_path / "data/processed/holdout_manifest.json"]
    for path in published:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"published")

    summary = runner.run_study_from_config(
        cfg_path,
        fast=True,
        skip_download=True,
        base_dir=tmp_path,
        include_depth_scaling=False,
        workers=1,
    )

    assert all(path.read_bytes() == b"published" for path in published)
    fast_dir = tmp_path / "artifacts/fast"
    summary_path = fast_dir / "study_summary.json"
    assert summary_path.is_file()
    raw_text = summary_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_text
    loaded = json.loads(raw_text)
    assert loaded["metadata"]["archive_count"] == 36
    assert loaded["metadata"]["total_days"] == 6
    assert loaded["metadata"]["dev_dates"] == vol_dev
    assert loaded["metadata"]["holdout_dates"] == vol_ho
    assert set(loaded["multi_regime"]["regimes"].keys()) == {"volatile_2024q1", "calm_2023q3"}
    assert set(loaded["study_a_horizon_taker"]["symbols"].keys()) == {"BTCUSDT", "ETHUSDT"}
    assert set(loaded["study_a_online_rls"]["symbols"].keys()) == {"BTCUSDT", "ETHUSDT"}
    assert set(loaded["study_b_market_making"]["symbols"].keys()) == {"BTCUSDT", "ETHUSDT"}
    assert set(loaded["study_b2_mm_frontier"]["symbols"].keys()) == {"BTCUSDT"}
    assert set(loaded["study_c_cross_asset"]["symbols"].keys()) == {"BTCUSDT", "ETHUSDT"}
    assert loaded["study_d_real_l2"]["pooled_summary"]["telemetry"]["all_parity_passed"] is True
    assert set(loaded["study_e_portfolio_mm"]["modes"].keys()) == {
        "isolated_mm",
        "portfolio_beta_skew_mm",
        "portfolio_btc_hedge_mm",
    }
    assert set(loaded["study_b2_mm_frontier"]["queue_rebate_frontier"]["regimes"].keys()) == {
        "volatile_2024q1",
        "calm_2023q3",
    }
    assert set(loaded["study_f_dislocation_alpha"]["regimes"].keys()) == {"volatile_2024q1", "calm_2023q3"}
    assert set(loaded["study_f_dislocation_alpha"]["pooled_holdout"].keys()) == {
        "hysteresis_taker",
        "timed_taker",
        "timed_hybrid",
    }
    assert loaded["cpp_benchmark"]["mismatches"] == 0
    manifest = json.loads((fast_dir / "holdout_manifest.json").read_text())
    assert manifest["mode"] == loaded["metadata"]["mode"] == "fast"
    assert manifest["input_manifest_sha256"] == loaded["metadata"]["input_manifest_sha256"]
    digest = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    assert manifest["config_sha256"] == loaded["metadata"]["config_sha256"] == digest

    expected_figs = (
        "horizon_latency_decay.png",
        "maker_adverse_selection.png",
        "cross_asset_regime_attribution.png",
        "cpp_replay_benchmark.png",
        "mm_latency_pareto.png",
        "real_l2_multilevel_ofi.png",
        "multi_regime_rls.png",
        "portfolio_mm_hedging.png",
        "dislocation_alpha_hybrid.png",
    )
    for fig_name in expected_figs:
        fig_path = fast_dir / "figures" / fig_name
        assert fig_path.is_file() and fig_path.stat().st_size > 10_000
    assert len(summary["metadata"]["figures"]) == 9


def test_daily_feature_cache_is_rebuilt_only_when_its_inputs_change(tmp_path: Path) -> None:
    runner = _load_study_runner()
    day, symbol = "2024-03-25", "BTCUSDT"
    raw_root, processed = tmp_path / "raw", tmp_path / "processed"
    _populate_synthetic_binance_vision_cache(raw_root, [day], [symbol])
    cfg = yaml.safe_load((REPO_ROOT / "configs/study.yaml").read_text())
    cfg["universe"]["symbols"] = [symbol]
    cfg["study_a_horizon_taker"].update(horizons_ms=[1000, 5000], latencies_ms=[25])

    def _build() -> tuple[int, list[str], float]:
        runner.build_or_load_daily_caches(cfg, dates=[day], raw_root=raw_root, processed_root=processed)
        path = processed / f"{symbol}_{day}_targets.parquet"
        features = pl.read_parquet(processed / f"{symbol}_{day}_features.parquet")
        return path.stat().st_mtime_ns, pl.read_parquet(path).columns, float(features["spot_ret_1s_bps"].fill_nan(0).sum())

    first = _build()
    assert _build() == first  # unchanged inputs reuse the cache
    cfg["study_a_horizon_taker"]["horizons_ms"] = [1000, 2000, 5000]
    second = _build()
    assert "mid_ret_L25_H2000" in second[1]
    cfg["study_c_cross_asset"].update(primary_delay_ms=700, cross_feed_delays_ms=[700])
    third = _build()
    assert third[2] != second[2]
    # The archive itself is an input too.
    _populate_synthetic_binance_vision_cache(raw_root, ["2024-03-24", day], [symbol])
    assert _build()[0] != third[0]


def test_checksums_verified_reports_what_was_checked_in_this_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _load_study_runner()
    day, symbol = "2024-03-25", "BTCUSDT"
    source, raw_root = tmp_path / "source", tmp_path / "raw"
    _populate_synthetic_binance_vision_cache(source, [day], [symbol])
    cfg = yaml.safe_load((REPO_ROOT / "configs/study.yaml").read_text())
    cfg["universe"]["symbols"] = [symbol]
    unpublished: set[str] = set()

    def _download(url: str, destination: Path, **_: object) -> None:
        destination.write_bytes((source / url.removeprefix(binance_vision.PUBLIC_BASE_URL + "/")).read_bytes())

    monkeypatch.delenv(binance_vision.BASE_URL_ENV, raising=False)
    monkeypatch.setattr(binance_vision, "_download_url", _download)
    monkeypatch.setattr(
        binance_vision,
        "fetch_checksum",
        lambda key, **_: None if key in unpublished else binance_vision.sha256_file(source / key),
    )

    def _verified(**kwargs: object) -> bool:
        return bool(runner.ensure_archives(cfg, dates=[day], raw_root=raw_root, **kwargs)["checksums_verified"])

    assert _verified() is True  # every archive was downloaded and matched its published digest
    assert _verified() is False  # all cached, so nothing was compared with a published digest
    assert _verified(skip_download=True) is False
    archives = sorted(raw_root.rglob("*.zip"))
    archives[0].unlink()
    assert _verified() is False  # one fresh archive does not vouch for the cached ones
    for path in archives:
        path.unlink()
    unpublished.add(archives[0].relative_to(raw_root).as_posix())
    assert _verified() is False  # Binance publishes no digest for one archive
    for path in archives:
        path.unlink()
    unpublished.clear()
    cfg["sampling"]["verify_checksums"] = False
    assert _verified() is False


def test_study_a_and_b_use_the_configured_model_settings(tmp_path: Path) -> None:
    runner = _load_study_runner()
    symbol, dev, holdout = "BTCUSDT", ["2024-03-25", "2024-03-26"], ["2024-03-27"]
    raw_root, processed = tmp_path / "raw", tmp_path / "processed"
    _populate_synthetic_binance_vision_cache(raw_root, dev + holdout, [symbol])
    cfg = yaml.safe_load((REPO_ROOT / "configs/study.yaml").read_text())
    cfg["universe"]["symbols"] = [symbol]
    cfg["study_a_horizon_taker"].update(horizons_ms=[1000, 5000], latencies_ms=[25], purge_gap_ms=2000, embargo_ms=2000)
    cfg["inference"]["bootstrap_samples"] = 20
    runner.build_or_load_daily_caches(cfg, dates=dev + holdout, raw_root=raw_root, processed_root=processed)

    def _study_a(ridge_alpha: float) -> object:
        cfg["study_a_horizon_taker"]["ridge_alpha"] = ridge_alpha
        result = runner.run_study_a(cfg, processed_root=processed, dev_dates=dev, holdout_dates=holdout)
        return result["symbols"][symbol]["decay_surface_holdout"]

    assert _study_a(100.0) != _study_a(1e6)

    cfg["study_b_market_making"].update(alpha_skew_weights=[3.0], alpha_cancel_threshold_std_mults=[0.7])
    result = runner.run_study_b(
        cfg, raw_root=raw_root, processed_root=processed, dev_dates=dev, holdout_dates=holdout, include_dev_wf=False
    )
    block = result["symbols"][symbol]
    assert result["calibration_trials_total"] == 1
    assert block["dev_calibrated_params"] == {
        "alpha_skew_weight": 3.0,
        "alpha_cancel_threshold_bps": round(0.7 * block["dev_alpha_std_bps"], 4),
    }


def test_published_study_config_states_the_calibration_grid_in_use() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/study.yaml").read_text())
    published = json.loads((REPO_ROOT / "docs/study_summary.json").read_text())["study_b_market_making"]
    study_b = cfg["study_b_market_making"]
    weights, mults = study_b["alpha_skew_weights"], study_b["alpha_cancel_threshold_std_mults"]
    assert len(weights) * len(mults) * len(published["symbols"]) == published["calibration_trials_total"]
    for block in published["symbols"].values():
        params = block["dev_calibrated_params"]
        assert params["alpha_skew_weight"] in weights
        assert params["alpha_cancel_threshold_bps"] in [round(m * block["dev_alpha_std_bps"], 4) for m in mults]
