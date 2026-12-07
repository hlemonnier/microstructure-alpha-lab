"""Reproducible end-to-end real-market Binance Vision microstructure study runner.

Executes:
  - SHA-256-verified Binance Vision archive download / cache validation (data/raw)
  - Strictly causal single-pass Polars/NumPy feature + target caching (data/processed)
  - Immutable terminal holdout partitioning (dev vs untouched holdout)
  - Study A: 8x5 Horizon x Latency decay surface, log-loss decomposition, and
    purged walk-forward expected-edge taker backtest with HAC/bootstrap/DSR/White RC
  - Study B: FIFO passive market-making & adverse-selection A/B backtest
    (naive_mm vs inventory_mm vs alpha_skew_mm across latencies & maker fee tiers)
  - Study C: Causal Spot-Perp and BTC->ETH/SOL cross-asset lead-lag attribution
    across 25ms/50ms publisher delays, UTC sessions, and volatility terciles
  - C++17 integer-tick L2 engine vs Python parity & depth-scaling benchmark
  - Publication-grade figures (docs/figures/*.png) and compact docs/study_summary.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge

from lob_forge.binance_vision import archive_key, download_archive, sha256_file
from lob_forge.cpp_book import benchmark_l2_replay
from lob_forge.data_pipeline import (
    BASE_FEATURE_COLS,
    SPOT_FEATURE_COLS,
    QuoteTickStream,
    TradeTickStream,
    add_cross_asset_features,
    build_microstructure_features,
    compute_forward_target,
    peer_feature_cols,
    read_agg_trades,
    read_book_ticker,
)
from lob_forge.econometrics import (
    benjamini_hochberg,
    decompose_log_loss,
    deflated_sharpe_ratio,
    newey_west_hac,
    paired_date_cluster_ci,
    stationary_bootstrap_ci,
    whites_reality_check,
)
from lob_forge.holdout import assert_terminal_holdout_partition
from lob_forge.market_maker import (
    AlphaSignalStream,
    MarketMakerConfig,
    MarketMakerResult,
    RawTickStream,
    aggregate_market_maker_sessions,
    compare_mm_strategies,
    prepare_tick_stream,
    reprice_with_maker_fee,
    simulate_market_maker,
)
from lob_forge.models import (
    AlphaBackend,
    AlphaSignalModel,
    FoldStandardizer,
    HGBExpectedEdge,
    PurgedWalkForwardCV,
    RidgeExpectedEdge,
    long_net_edge_bps,
    run_purged_taker_walk_forward,
    short_net_edge_bps,
    simulate_non_overlapping_taker,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "study.yaml"

# Cohesive publication colorblind-safe palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "indigo": "#4338CA",
    "emerald": "#047857",
    "light_gray": "#E2E8F0",
    "grid": "#CBD5E1",
}


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def _safe_pearson(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    val = float(np.corrcoef(x, y)[0, 1])
    return val if math.isfinite(val) else 0.0


def _safe_spearman(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    val = float(stats.spearmanr(x, y).statistic)
    return val if math.isfinite(val) else 0.0


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (base_dir / path)


def _archive_path(raw_root: Path, market: str, dataset: str, symbol: str, date_value: str) -> Path:
    key = archive_key(market=market, frequency="daily", dataset=dataset, symbol=symbol, date_value=date_value)
    return raw_root / key


def ensure_archives(
    cfg: Mapping[str, Any],
    *,
    dates: Sequence[str],
    raw_root: Path,
    skip_download: bool = False,
) -> dict[str, Any]:
    """Download/verify all required Binance Vision archives and compute SHA-256 provenance."""
    symbols: list[str] = list(cfg["universe"]["symbols"])
    perp_market = str(cfg["universe"]["perp_market"])
    spot_market = str(cfg["universe"]["spot_market"])
    ds_cfg = cfg["universe"]["datasets"]
    verify_cs = bool(cfg["sampling"].get("verify_checksums", True))
    workers = int(cfg["sampling"].get("download_workers", 6))

    jobs: list[tuple[str, str, str, str]] = []
    for day in dates:
        for sym in symbols:
            jobs.append((day, perp_market, str(ds_cfg["perp_quotes"]), sym))
            jobs.append((day, perp_market, str(ds_cfg["perp_trades"]), sym))
            jobs.append((day, spot_market, str(ds_cfg["spot_trades"]), sym))

    def _handle_one(job: tuple[str, str, str, str]) -> dict[str, Any]:
        day, market, dataset, sym = job
        key = archive_key(market=market, frequency="daily", dataset=dataset, symbol=sym, date_value=day)
        dest = raw_root / key
        if skip_download:
            if not dest.is_file():
                raise FileNotFoundError(f"Missing cached archive (--skip-download set): {dest}")
        elif not dest.is_file():
            dest = download_archive(
                market=market,
                frequency="daily",
                dataset=dataset,
                symbol=sym,
                date_value=day,
                root=raw_root,
                verify_checksum=verify_cs,
            )
        return {
            "date": day,
            "market": market,
            "dataset": dataset,
            "symbol": sym,
            "key": key,
            "bytes": int(dest.stat().st_size),
            "sha256": sha256_file(dest),
        }

    records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for rec in executor.map(_handle_one, jobs):
            records.append(rec)

    records.sort(key=lambda r: r["key"])
    canonical_manifest = json.dumps(
        [{"key": r["key"], "bytes": r["bytes"], "sha256": r["sha256"]} for r in records],
        sort_keys=True,
    )
    manifest_sha256 = hashlib.sha256(canonical_manifest.encode("utf-8")).hexdigest()
    return {
        "file_count": len(records),
        "total_bytes": int(sum(r["bytes"] for r in records)),
        "manifest_sha256": manifest_sha256,
        "checksums_verified": verify_cs,
        "files": records,
    }


def _symbol_tick_lot(cfg: Mapping[str, Any], symbol: str) -> tuple[float, float]:
    inst = cfg["universe"].get("instruments", {}).get(symbol, {})
    return float(inst.get("tick_size", 0.1)), float(inst.get("lot_size", 0.001))


def build_or_load_daily_caches(
    cfg: Mapping[str, Any],
    *,
    dates: Sequence[str],
    raw_root: Path,
    processed_root: Path,
    recompute: bool = False,
) -> dict[str, Any]:
    """Single-pass daily ingestion into compact cached feature & multi-(L,H) target parquets."""
    processed_root.mkdir(parents=True, exist_ok=True)
    symbols: list[str] = list(cfg["universe"]["symbols"])
    perp_market = str(cfg["universe"]["perp_market"])
    spot_market = str(cfg["universe"]["spot_market"])
    ds_cfg = cfg["universe"]["datasets"]
    grid_ms = int(cfg["sampling"]["decision_grid_ms"])
    max_quote_age_ms = int(cfg["sampling"]["max_quote_age_ms"])
    horizons_ms = [int(h) for h in cfg["study_a_horizon_taker"]["horizons_ms"]]
    latencies_ms = [int(lat) for lat in cfg["study_a_horizon_taker"]["latencies_ms"]]
    primary_lat = int(cfg["study_a_horizon_taker"]["primary_latency_ms"])
    primary_taker_h = int(cfg["study_a_horizon_taker"]["primary_horizon_ms"])
    mm_alpha_h = int(cfg["study_b_market_making"]["alpha_horizon_ms"])
    delays_ms = [int(d) for d in cfg["study_c_cross_asset"]["cross_feed_delays_ms"]]
    primary_delay = int(cfg["study_c_cross_asset"]["primary_delay_ms"])
    secondary_delays = [d for d in delays_ms if d != primary_delay]

    raw_stats: dict[str, dict[str, int]] = {
        sym: {"quote_rows": 0, "perp_trade_rows": 0, "spot_trade_rows": 0, "feature_rows": 0, "stale_rows": 0}
        for sym in symbols
    }

    for day in dates:
        all_cached = all(
            (processed_root / f"{sym}_{day}_features.parquet").is_file()
            and (processed_root / f"{sym}_{day}_targets.parquet").is_file()
            and (processed_root / f"{sym}_{day}_meta.json").is_file()
            for sym in symbols
        )
        if all_cached and not recompute:
            for sym in symbols:
                meta = json.loads((processed_root / f"{sym}_{day}_meta.json").read_text(encoding="utf-8"))
                for key in raw_stats[sym]:
                    raw_stats[sym][key] += int(meta[key])
            continue

        t0 = time.perf_counter()
        day_quotes: dict[str, QuoteTickStream] = {}
        day_trades: dict[str, TradeTickStream] = {}
        day_spot: dict[str, TradeTickStream] = {}
        for sym in symbols:
            q_path = _archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, day)
            t_path = _archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, day)
            s_path = _archive_path(raw_root, spot_market, str(ds_cfg["spot_trades"]), sym, day)
            day_quotes[sym] = read_book_ticker(q_path)
            day_trades[sym] = read_agg_trades(t_path)
            day_spot[sym] = read_agg_trades(s_path)

        btc_quotes = day_quotes.get("BTCUSDT")
        btc_trades = day_trades.get("BTCUSDT")

        for sym in symbols:
            quotes = day_quotes[sym]
            trades = day_trades[sym]
            spot = day_spot[sym]
            tick_size, _ = _symbol_tick_lot(cfg, sym)

            feat_df = build_microstructure_features(
                quotes,
                trades,
                grid_ms=grid_ms,
                max_quote_age_ms=max_quote_age_ms,
                ofi_normalization="rolling_mean_depth",
            )
            # Enforce exact calendar date label matching archive date
            feat_df = feat_df.with_columns(pl.lit(day).alias("source_date"))

            use_btc_peer = sym != "BTCUSDT" and btc_quotes is not None
            feat_df = add_cross_asset_features(
                feat_df,
                spot_trades=spot,
                peer_quotes=btc_quotes if use_btc_peer else None,
                peer_trades=btc_trades if use_btc_peer else None,
                peer_prefix="btc",
                delay_ms=primary_delay,
                max_quote_age_ms=max_quote_age_ms,
            )

            # Attach additional cross-feed delay sensitivity columns (e.g., 50ms)
            slim_base = feat_df.select(["decision_time_ms", "mid"])
            for sec_delay in secondary_delays:
                extra_df = add_cross_asset_features(
                    slim_base,
                    spot_trades=spot,
                    peer_quotes=btc_quotes if use_btc_peer else None,
                    peer_trades=btc_trades if use_btc_peer else None,
                    peer_prefix="btc",
                    delay_ms=sec_delay,
                    max_quote_age_ms=max_quote_age_ms,
                )
                extra_cols = [c for c in extra_df.columns if c not in {"decision_time_ms", "mid"}]
                renamed = extra_df.select([pl.col(c).alias(f"{c}_d{sec_delay}") for c in extra_cols])
                feat_df = feat_df.hstack(renamed)

            d_ts = np.asarray(feat_df["decision_time_ms"].to_numpy(), dtype=np.int64)
            target_cols: dict[str, Any] = {
                "decision_time_ms": d_ts,
                "source_date": feat_df["source_date"],
            }
            for lat in latencies_ms:
                spread_recorded = False
                for hor in horizons_ms:
                    need_labels = lat == primary_lat
                    tgt = compute_forward_target(
                        d_ts,
                        quotes,
                        latency_ms=lat,
                        horizon_ms=hor,
                        min_tick=tick_size,
                        label_mode="half_spread",
                        compute_labels=need_labels,
                    )
                    tag = f"L{lat}_H{hor}"
                    target_cols[f"mid_ret_{tag}"] = tgt.mid_ret_bps.astype(np.float32)
                    target_cols[f"long_gross_{tag}"] = tgt.long_gross_bps.astype(np.float32)
                    target_cols[f"short_gross_{tag}"] = tgt.short_gross_bps.astype(np.float32)
                    target_cols[f"valid_{tag}"] = tgt.valid
                    if not spread_recorded:
                        em = 0.5 * (tgt.entry_bid + tgt.entry_ask)
                        ent_sp = np.where(tgt.valid & (em > 0.0), 10_000.0 * (tgt.entry_ask - tgt.entry_bid) / em, np.nan)
                        target_cols[f"entry_spread_L{lat}"] = ent_sp.astype(np.float32)
                        spread_recorded = True
                    if need_labels and tgt.label is not None:
                        target_cols[f"label_{tag}"] = tgt.label.astype(np.int8)
                    if lat == primary_lat and hor in {primary_taker_h, mm_alpha_h}:
                        target_cols[f"exit_ts_{tag}"] = tgt.exit_ts_ms.astype(np.int64)

            target_df = pl.DataFrame(target_cols)
            feat_df.write_parquet(processed_root / f"{sym}_{day}_features.parquet")
            target_df.write_parquet(processed_root / f"{sym}_{day}_targets.parquet")

            day_meta = {
                "quote_rows": len(quotes),
                "perp_trade_rows": len(trades),
                "spot_trade_rows": len(spot),
                "feature_rows": feat_df.height,
                "stale_rows": int(feat_df["is_stale"].sum()),
            }
            (processed_root / f"{sym}_{day}_meta.json").write_text(
                json.dumps(day_meta, indent=2) + "\n", encoding="utf-8"
            )
            for key in raw_stats[sym]:
                raw_stats[sym][key] += day_meta[key]

        print(f"[cache] Built features+targets for {day} ({len(symbols)} symbols) in {time.perf_counter() - t0:.1f}s", flush=True)

    return raw_stats


def _load_symbol_frames(
    processed_root: Path,
    symbol: str,
    dates: Sequence[str],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    feat_frames = [pl.read_parquet(processed_root / f"{symbol}_{d}_features.parquet") for d in dates]
    tgt_frames = [pl.read_parquet(processed_root / f"{symbol}_{d}_targets.parquet") for d in dates]
    return pl.concat(feat_frames, how="vertical"), pl.concat(tgt_frames, how="vertical")


def _full_causal_feature_cols(symbol: str, *, delay_suffix: str = "") -> list[str]:
    cols = list(BASE_FEATURE_COLS) + [f"{c}{delay_suffix}" for c in SPOT_FEATURE_COLS]
    if symbol != "BTCUSDT":
        cols.extend([f"{c}{delay_suffix}" for c in peer_feature_cols("btc")])
    return cols


def _fit_predict_3class_probs(
    z_train: NDArray[np.float64],
    y_train: NDArray[np.int8],
    z_test: NDArray[np.float64],
    *,
    c_reg: float = 1.0,
) -> NDArray[np.float64]:
    classes = np.unique(y_train)
    n_test = z_test.shape[0]
    if classes.size < 2:
        probs = np.full((n_test, 3), 1e-6, dtype=np.float64)
        probs[:, int(classes[0]) + 1] = 1.0 - 2e-6
        return probs
    clf = LogisticRegression(C=c_reg, max_iter=200, solver="lbfgs")
    clf.fit(z_train, y_train)
    raw = np.asarray(clf.predict_proba(z_test), dtype=np.float64)
    aligned = np.full((n_test, 3), 1e-9, dtype=np.float64)
    for col_idx, cls_val in enumerate(clf.classes_):
        aligned[:, int(cls_val) + 1] = raw[:, col_idx]
    aligned /= np.sum(aligned, axis=1, keepdims=True)
    return aligned


def _evaluate_decay_surface(
    feat_df: pl.DataFrame,
    tgt_df: pl.DataFrame,
    feature_cols: Sequence[str],
    *,
    train_dates: Sequence[str],
    test_dates: Sequence[str],
    horizons_ms: Sequence[int],
    latencies_ms: Sequence[int],
    primary_latency_ms: int,
    ridge_alpha: float,
    embargo_ms: int,
) -> list[dict[str, Any]]:
    non_stale = ~np.asarray(feat_df["is_stale"].to_numpy(), dtype=np.bool_)
    dates = np.asarray(feat_df["source_date"].to_numpy(), dtype=object)
    d_ts = np.asarray(feat_df["decision_time_ms"].to_numpy(), dtype=np.int64)
    x_all = np.column_stack(
        [np.asarray(feat_df[col].cast(pl.Float64).to_numpy(), dtype=np.float64) for col in feature_cols]
    )

    is_train_date = np.isin(dates, list(train_dates)) & non_stale
    is_test_date = np.isin(dates, list(test_dates)) & non_stale
    test_start_ts = int(np.min(d_ts[is_test_date]))

    rows: list[dict[str, Any]] = []
    for lat in latencies_ms:
        ent_sp = np.asarray(tgt_df[f"entry_spread_L{lat}"].to_numpy(), dtype=np.float64)
        for hor in horizons_ms:
            tag = f"L{lat}_H{hor}"
            valid = np.asarray(tgt_df[f"valid_{tag}"].to_numpy(), dtype=np.bool_)
            y_mid = np.asarray(tgt_df[f"mid_ret_{tag}"].to_numpy(), dtype=np.float64)
            lg = np.asarray(tgt_df[f"long_gross_{tag}"].to_numpy(), dtype=np.float64)
            sg = np.asarray(tgt_df[f"short_gross_{tag}"].to_numpy(), dtype=np.float64)

            purge_ok = (d_ts + int(lat) + int(hor)) < (test_start_ts - int(embargo_ms))
            tr_mask = is_train_date & valid & np.isfinite(y_mid) & purge_ok
            te_mask = is_test_date & valid & np.isfinite(y_mid)
            n_tr = int(np.sum(tr_mask))
            n_te = int(np.sum(te_mask))
            if n_tr < 20 or n_te < 20:
                continue

            scaler = FoldStandardizer.fit(x_all[tr_mask])
            z_tr = scaler.transform(x_all[tr_mask])
            z_te = scaler.transform(x_all[te_mask])
            y_tr = y_mid[tr_mask]
            y_te = y_mid[te_mask]

            reg = Ridge(alpha=ridge_alpha, fit_intercept=True)
            reg.fit(z_tr, y_tr)
            preds = np.asarray(reg.predict(z_te), dtype=np.float64)

            y_bar_tr = float(np.mean(y_tr))
            sse = float(np.sum((y_te - preds) ** 2))
            sst = float(np.sum((y_te - y_bar_tr) ** 2))
            oos_r2 = 1.0 - sse / sst if sst > 1e-18 else 0.0

            q10, q90 = np.quantile(preds, [0.10, 0.90])
            top_m = preds >= q90
            bot_m = preds <= q10
            top_mk = float(np.mean(y_te[top_m])) if bool(top_m.any()) else 0.0
            bot_mk = float(np.mean(y_te[bot_m])) if bool(bot_m.any()) else 0.0
            decile_spread = 0.5 * (top_mk - bot_mk)

            lg_te = lg[te_mask]
            sg_te = sg[te_mask]
            top_lg = float(np.mean(lg_te[top_m])) if bool(top_m.any()) else 0.0
            bot_sg = float(np.mean(sg_te[bot_m])) if bool(bot_m.any()) else 0.0
            decile_taker_gross = 0.5 * (top_lg + bot_sg)

            sp_te = ent_sp[te_mask]
            mean_sp = float(np.nanmean(sp_te)) if bool(np.isfinite(sp_te).any()) else 0.0

            decomp_dict: dict[str, Any] = {}
            label_col = f"label_{tag}"
            if lat == primary_latency_ms and label_col in tgt_df.columns:
                y_cls = np.asarray(tgt_df[label_col].to_numpy(), dtype=np.int8)
                probs = _fit_predict_3class_probs(z_tr, y_cls[tr_mask], z_te)
                decomp = decompose_log_loss(y_cls[te_mask], probs)
                decomp_dict = {
                    "total_log_loss": decomp.total_log_loss,
                    "movement_binary_log_loss": decomp.movement_binary_log_loss,
                    "movement_rate": decomp.movement_rate,
                    "conditional_direction_log_loss": decomp.conditional_direction_log_loss,
                    "movement_auc": decomp.movement_auc,
                    "conditional_direction_auc": decomp.conditional_direction_auc,
                    "null_total_log_loss": decomp.null_total_log_loss,
                    "null_movement_log_loss": decomp.null_movement_log_loss,
                    "null_conditional_direction_log_loss": decomp.null_conditional_direction_log_loss,
                }

            rows.append(
                {
                    "latency_ms": int(lat),
                    "horizon_ms": int(hor),
                    "n_train": n_tr,
                    "n_test": n_te,
                    "oos_r2": oos_r2,
                    "pearson_ic": _safe_pearson(preds, y_te),
                    "spearman_ic": _safe_spearman(preds, y_te),
                    "top_decile_markout_bps": top_mk,
                    "bottom_decile_markout_bps": bot_mk,
                    "decile_spread_bps": decile_spread,
                    "mean_entry_spread_bps": mean_sp,
                    "top_decile_long_gross_bps": top_lg,
                    "bottom_decile_short_gross_bps": bot_sg,
                    "decile_taker_gross_bps": decile_taker_gross,
                    **decomp_dict,
                }
            )
    return rows


def _evaluate_frozen_holdout_taker(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    *,
    dev_dates: Sequence[str],
    holdout_dates: Sequence[str],
    model_type: AlphaBackend,
    fee_grid: Sequence[float],
    thresholds: Sequence[float],
    ridge_alpha: float,
    purge_ms: int,
    embargo_ms: int,
    n_trials_for_dsr: int,
    bootstrap_block_size: float,
    bootstrap_samples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select threshold strictly on dev[-1], refit on purged dev, evaluate once on untouched holdout."""
    x_all = np.column_stack(
        [np.asarray(df[col].cast(pl.Float64).to_numpy(), dtype=np.float64) for col in feature_cols]
    )
    d_ts = np.asarray(df["decision_time_ms"].to_numpy(), dtype=np.int64)
    x_ts = np.asarray(df["exit_ts_ms"].to_numpy(), dtype=np.int64)
    dates = np.asarray(df["source_date"].to_numpy(), dtype=object)
    lg_all = np.asarray(df["long_gross_bps"].to_numpy(), dtype=np.float64)
    sg_all = np.asarray(df["short_gross_bps"].to_numpy(), dtype=np.float64)

    val_date = dev_dates[-1]
    tr_val_dates = dev_dates[:-1] if len(dev_dates) > 1 else dev_dates
    val_idx = np.flatnonzero(dates == val_date)
    val_start_ts = int(np.min(d_ts[val_idx]))
    tr_for_val_raw = np.flatnonzero(np.isin(dates, list(tr_val_dates)))
    tr_for_val_idx = tr_for_val_raw[
        (d_ts[tr_for_val_raw] < val_start_ts - purge_ms - embargo_ms)
        & (x_ts[tr_for_val_raw] < val_start_ts - embargo_ms)
    ]

    ho_idx = np.flatnonzero(np.isin(dates, list(holdout_dates)))
    ho_start_ts = int(np.min(d_ts[ho_idx]))
    dev_raw = np.flatnonzero(np.isin(dates, list(dev_dates)))
    dev_purged_idx = dev_raw[
        (d_ts[dev_raw] < ho_start_ts - purge_ms - embargo_ms)
        & (x_ts[dev_raw] < ho_start_ts - embargo_ms)
    ]

    def _fit_model(idx: NDArray[np.int64], s: int) -> RidgeExpectedEdge | HGBExpectedEdge:
        m: RidgeExpectedEdge | HGBExpectedEdge = (
            RidgeExpectedEdge(alpha=ridge_alpha) if model_type == "ridge" else HGBExpectedEdge(random_state=s)
        )
        m.fit(x_all[idx], lg_all[idx], sg_all[idx])
        return m

    val_model = _fit_model(tr_for_val_idx if tr_for_val_idx.size >= 20 else dev_purged_idx, seed)
    va_lg_pred, va_sg_pred = val_model.predict_gross_bps(x_all[val_idx])

    frozen_model = _fit_model(dev_purged_idx, seed + 100)
    ho_lg_pred, ho_sg_pred = frozen_model.predict_gross_bps(x_all[ho_idx])

    summaries: list[dict[str, Any]] = []
    rc_by_fee: dict[str, Any] = {}
    for fee_bps in fee_grid:
        va_net_l = long_net_edge_bps(va_lg_pred, fee_bps)
        va_net_s = short_net_edge_bps(va_sg_pred, fee_bps)
        best_thr = float(thresholds[0])
        best_val_pnl = -math.inf
        for thr in thresholds:
            va_act = np.where(
                (va_net_l > thr) & (va_net_l >= va_net_s),
                1,
                np.where((va_net_s > thr) & (va_net_s > va_net_l), -1, 0),
            ).astype(np.int8)
            _, va_net, _ = simulate_non_overlapping_taker(
                va_act,
                d_ts[val_idx],
                x_ts[val_idx],
                lg_all[val_idx],
                sg_all[val_idx],
                one_way_cost_bps=fee_bps,
            )
            score = float(np.sum(va_net))
            if score > best_val_pnl:
                best_val_pnl = score
                best_thr = float(thr)

        ho_net_l = long_net_edge_bps(ho_lg_pred, fee_bps)
        ho_net_s = short_net_edge_bps(ho_sg_pred, fee_bps)

        # Build strategy matrix across all thresholds for White's Reality Check vs always-flat (0.0)
        strat_cols: list[NDArray[np.float64]] = []
        chosen_gross = np.zeros(ho_idx.size, dtype=np.float64)
        chosen_net = np.zeros(ho_idx.size, dtype=np.float64)
        chosen_side = np.zeros(ho_idx.size, dtype=np.int8)
        for thr in thresholds:
            act = np.where(
                (ho_net_l > thr) & (ho_net_l >= ho_net_s),
                1,
                np.where((ho_net_s > thr) & (ho_net_s > ho_net_l), -1, 0),
            ).astype(np.int8)
            g, net, side = simulate_non_overlapping_taker(
                act,
                d_ts[ho_idx],
                x_ts[ho_idx],
                lg_all[ho_idx],
                sg_all[ho_idx],
                one_way_cost_bps=fee_bps,
            )
            strat_cols.append(net)
            if float(thr) == best_thr:
                chosen_gross, chosen_net, chosen_side = g, net, side

        strat_mat = np.column_stack(strat_cols)
        rc = whites_reality_check(
            np.zeros(ho_idx.size, dtype=np.float64),
            strat_mat,
            expected_block_size=bootstrap_block_size,
            samples=min(1000, bootstrap_samples),
            seed=seed,
        )
        rc_by_fee[f"{fee_bps:.2f}"] = asdict(rc)

        traded = chosen_side != 0
        n_trades = int(np.sum(traded))
        ho_dates = dates[ho_idx]
        daily_net = {str(day): float(np.sum(chosen_net[ho_dates == day])) for day in holdout_dates}
        daily_arr = np.asarray(list(daily_net.values()), dtype=np.float64)
        daily_std = float(np.std(daily_arr, ddof=1)) if daily_arr.size > 1 else 0.0
        sharpe_daily_ann = (float(np.mean(daily_arr)) / daily_std) * math.sqrt(365.0) if daily_std > 1e-12 else 0.0

        bar_std = float(np.std(chosen_net, ddof=1)) if chosen_net.size > 1 else 0.0
        mean_bar = float(np.mean(chosen_net))
        sharpe_bar = mean_bar / bar_std if bar_std > 1e-12 else 0.0
        skew = float(stats.skew(chosen_net)) if bar_std > 1e-12 else 0.0
        ex_kurt = float(stats.kurtosis(chosen_net, fisher=True)) if bar_std > 1e-12 else 0.0

        hac = newey_west_hac(chosen_net)
        boot = stationary_bootstrap_ci(
            chosen_net,
            expected_block_size=bootstrap_block_size,
            samples=bootstrap_samples,
            seed=seed,
        )
        dsr = deflated_sharpe_ratio(
            sharpe_bar,
            n_obs=int(chosen_net.size),
            n_trials=n_trials_for_dsr,
            skewness=skew,
            excess_kurtosis=ex_kurt,
        )
        summaries.append(
            {
                "model_name": f"{model_type}_expected_edge",
                "taker_fee_bps": float(fee_bps),
                "selected_threshold_bps": best_thr,
                "n_oos_bars": int(chosen_net.size),
                "n_trades": n_trades,
                "long_trades": int(np.sum(chosen_side == 1)),
                "short_trades": int(np.sum(chosen_side == -1)),
                "win_rate": float(np.mean(chosen_net[traded] > 0.0)) if n_trades > 0 else 0.0,
                "total_gross_bps": float(np.sum(chosen_gross)),
                "total_net_bps": float(np.sum(chosen_net)),
                "mean_net_bps_per_trade": float(np.sum(chosen_net)) / n_trades if n_trades > 0 else 0.0,
                "mean_net_bps_per_bar": mean_bar,
                "daily_net_bps": daily_net,
                "sharpe_bar": sharpe_bar,
                "sharpe_daily_annualized": sharpe_daily_ann,
                "hac": asdict(hac),
                "bootstrap": asdict(boot),
                "dsr": asdict(dsr),
                "reality_check_p_value": rc.p_value,
            }
        )
    return summaries, rc_by_fee


def run_study_a(
    cfg: Mapping[str, Any],
    *,
    processed_root: Path,
    dev_dates: Sequence[str],
    holdout_dates: Sequence[str],
) -> dict[str, Any]:
    """Study A: Horizon & latency decay + purged walk-forward & holdout taker economics."""
    symbols: list[str] = list(cfg["universe"]["symbols"])
    sa = cfg["study_a_horizon_taker"]
    inf = cfg["inference"]
    horizons_ms = [int(h) for h in sa["horizons_ms"]]
    latencies_ms = [int(lat) for lat in sa["latencies_ms"]]
    primary_h = int(sa["primary_horizon_ms"])
    primary_l = int(sa["primary_latency_ms"])
    fee_grid = [float(f) for f in sa["taker_fee_tiers_bps"]]
    thresholds = (0.0, 0.25, 0.5, 1.0, 2.0)
    purge_ms = int(sa["purge_gap_ms"])
    embargo_ms = int(sa["embargo_ms"])
    boot_samples = int(inf["bootstrap_samples"])
    boot_block = float(inf["expected_block_size"])
    seed = int(inf["random_seed"])
    all_dates = list(dev_dates) + list(holdout_dates)
    ridge_alpha = 100.0
    n_trials_total = max(1, len(symbols) * 2 * len(fee_grid) * len(thresholds))

    per_symbol: dict[str, Any] = {}
    all_bh_labels: list[str] = []
    all_bh_pvals: list[float] = []

    for sym in symbols:
        feat_df, tgt_df = _load_symbol_frames(processed_root, sym, all_dates)
        full_cols = _full_causal_feature_cols(sym)

        # A1: Full 8x5 decay surface (train on dev, test strictly on untouched holdout)
        decay_holdout = _evaluate_decay_surface(
            feat_df,
            tgt_df,
            BASE_FEATURE_COLS,
            train_dates=dev_dates,
            test_dates=holdout_dates,
            horizons_ms=horizons_ms,
            latencies_ms=latencies_ms,
            primary_latency_ms=primary_l,
            ridge_alpha=ridge_alpha,
            embargo_ms=embargo_ms,
        )

        # Prepare primary taker table (L=primary_l, H=primary_h)
        tag = f"L{primary_l}_H{primary_h}"
        taker_df = feat_df.with_columns(
            [
                tgt_df[f"mid_ret_{tag}"].cast(pl.Float64).alias("mid_ret_bps"),
                tgt_df[f"long_gross_{tag}"].cast(pl.Float64).alias("long_gross_bps"),
                tgt_df[f"short_gross_{tag}"].cast(pl.Float64).alias("short_gross_bps"),
                tgt_df[f"exit_ts_{tag}"].cast(pl.Int64).alias("exit_ts_ms"),
                tgt_df[f"valid_{tag}"].alias("target_valid"),
            ]
        ).filter((~pl.col("is_stale")) & pl.col("target_valid"))

        # A2a: Development Walk-Forward OOS (strictly inside dev_dates!)
        dev_only_df = taker_df.filter(pl.col("source_date").is_in(list(dev_dates)))
        splitter = PurgedWalkForwardCV(purge_ms=purge_ms, embargo_ms=embargo_ms)
        dev_date_list = [str(d) for d in dev_only_df["source_date"].to_list()]
        dev_ts = np.asarray(dev_only_df["decision_time_ms"].to_numpy(), dtype=np.int64)
        dev_end = np.asarray(dev_only_df["exit_ts_ms"].to_numpy(), dtype=np.int64)
        min_train = 2 if len(dev_dates) >= 4 else 1
        val_days = 1 if len(dev_dates) >= 3 else 0
        dev_folds = splitter.split_by_dates(
            dev_date_list,
            timestamps_ms=dev_ts,
            label_end_ms=dev_end,
            min_train_days=min_train,
            val_days=val_days,
            test_days=1,
        )

        dev_wf_results: dict[str, Any] = {}
        holdout_results: dict[str, Any] = {}
        for model_name in ("ridge", "hgb"):
            backend: AlphaBackend = "ridge" if model_name == "ridge" else "hgb"
            if dev_folds:
                wf_summaries = run_purged_taker_walk_forward(
                    dev_only_df,
                    full_cols,
                    dev_folds,
                    model_type=backend,
                    taker_fee_bps_grid=fee_grid,
                    edge_thresholds_bps=thresholds,
                    ridge_alpha=ridge_alpha,
                    n_trials_for_dsr=n_trials_total,
                    bootstrap_block_size=boot_block,
                    bootstrap_samples=min(1000, boot_samples),
                    seed=seed,
                )
                dev_wf_results[model_name] = [asdict(s) for s in wf_summaries]
            else:
                dev_wf_results[model_name] = []

            ho_summaries, _ = _evaluate_frozen_holdout_taker(
                taker_df,
                full_cols,
                dev_dates=dev_dates,
                holdout_dates=holdout_dates,
                model_type=backend,
                fee_grid=fee_grid,
                thresholds=thresholds,
                ridge_alpha=ridge_alpha,
                purge_ms=purge_ms,
                embargo_ms=embargo_ms,
                n_trials_for_dsr=n_trials_total,
                bootstrap_block_size=boot_block,
                bootstrap_samples=boot_samples,
                seed=seed,
            )
            holdout_results[model_name] = ho_summaries
            for item in ho_summaries:
                all_bh_labels.append(f"{sym}:{model_name}:fee={item['taker_fee_bps']:.1f}")
                all_bh_pvals.append(float(item["hac"]["p_one_sided"]))

        per_symbol[sym] = {
            "decay_surface_holdout": decay_holdout,
            "taker_dev_walk_forward": dev_wf_results,
            "taker_holdout": holdout_results,
            "always_flat_control": {"total_net_bps": 0.0, "n_trades": 0, "sharpe_bar": 0.0},
        }
        print(f"[study_a] Completed {sym} (40-cell decay + Ridge/HGB taker backtests)", flush=True)

    bh_res = benjamini_hochberg(all_bh_pvals, q=0.05) if all_bh_pvals else None
    return {
        "primary_horizon_ms": primary_h,
        "primary_latency_ms": primary_l,
        "horizons_ms": horizons_ms,
        "latencies_ms": latencies_ms,
        "taker_fee_tiers_bps": fee_grid,
        "n_trials_for_dsr": n_trials_total,
        "benjamini_hochberg_fdr": {
            "labels": all_bh_labels,
            "n_rejected": bh_res.n_rejected if bh_res else 0,
            "adjusted_p_values": list(bh_res.adjusted_p_values) if bh_res else [],
            "rejected": list(bh_res.rejected) if bh_res else [],
        },
        "symbols": per_symbol,
    }


def _train_causal_alpha_for_dates(
    feat_df: pl.DataFrame,
    tgt_df: pl.DataFrame,
    feature_cols: Sequence[str],
    *,
    train_dates: Sequence[str],
    eval_dates: Sequence[str],
    alpha_tag: str,
    ridge_alpha: float = 100.0,
    purge_ms: int = 60_000,
) -> dict[str, AlphaSignalStream]:
    """Train Ridge alpha strictly on purged train_dates and return per-day OOS AlphaSignalStreams."""
    non_stale = ~np.asarray(feat_df["is_stale"].to_numpy(), dtype=np.bool_)
    dates = np.asarray(feat_df["source_date"].to_numpy(), dtype=object)
    d_ts = np.asarray(feat_df["decision_time_ms"].to_numpy(), dtype=np.int64)
    y_all = np.asarray(tgt_df[f"mid_ret_{alpha_tag}"].to_numpy(), dtype=np.float64)
    valid = np.asarray(tgt_df[f"valid_{alpha_tag}"].to_numpy(), dtype=np.bool_)
    vol_all = np.asarray(feat_df["rv_60s_bps"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy(), dtype=np.float64)
    x_all = np.column_stack(
        [np.asarray(feat_df[col].cast(pl.Float64).to_numpy(), dtype=np.float64) for col in feature_cols]
    )

    eval_mask_any = np.isin(dates, list(eval_dates))
    eval_start_ts = int(np.min(d_ts[eval_mask_any]))
    tr_mask = (
        np.isin(dates, list(train_dates))
        & non_stale
        & valid
        & np.isfinite(y_all)
        & (d_ts < eval_start_ts - purge_ms)
    )
    model = AlphaSignalModel(backend="ridge", alpha=ridge_alpha)
    model.fit(x_all[tr_mask], y_all[tr_mask])

    streams: dict[str, AlphaSignalStream] = {}
    for day in eval_dates:
        m = (dates == day) & non_stale
        preds = model.predict_alpha_bps(x_all[m])
        streams[day] = AlphaSignalStream(
            signal_ts_ms=np.ascontiguousarray(d_ts[m], dtype=np.int64),
            alpha_bps=np.ascontiguousarray(preds, dtype=np.float64),
            vol_bps=np.ascontiguousarray(vol_all[m], dtype=np.float64),
        )
    return streams


def _mm_result_summary(res: MarketMakerResult) -> dict[str, Any]:
    raw = res.to_dict()
    raw.pop("fill_records", None)
    return raw


def _hourly_paired_stats(
    res_a: MarketMakerResult,
    res_b: MarketMakerResult,
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired inference on hourly net MTM PnL deltas (strategy A minus strategy B)."""
    n_hours = min(len(res_a.hourly_pnl), len(res_b.hourly_pnl))
    common_days = sorted(set(res_a.daily_pnl.keys()) & set(res_b.daily_pnl.keys()))
    daily_deltas = {d: res_a.daily_pnl[d] - res_b.daily_pnl[d] for d in common_days}
    day_ci = (
        asdict(paired_date_cluster_ci(daily_deltas, block_length=1, samples=min(2000, bootstrap_samples), seed=seed))
        if len(daily_deltas) >= 2
        else None
    )
    if n_hours < 4:
        total_delta = float(sum(res_a.hourly_pnl[:n_hours]) - sum(res_b.hourly_pnl[:n_hours])) if n_hours > 0 else 0.0
        return {
            "n_hours": n_hours,
            "n_days": len(common_days),
            "total_delta_usd": total_delta,
            "mean_hourly_delta_usd": total_delta / n_hours if n_hours > 0 else 0.0,
            "hac": None,
            "bootstrap": None,
            "daily_cluster_ci": day_ci,
        }
    deltas = np.asarray(
        [res_a.hourly_pnl[i] - res_b.hourly_pnl[i] for i in range(n_hours)],
        dtype=np.float64,
    )
    hac = newey_west_hac(deltas)
    boot = stationary_bootstrap_ci(
        deltas,
        expected_block_size=min(6.0, max(2.0, len(deltas) / 6.0)),
        samples=bootstrap_samples,
        seed=seed,
    )
    return {
        "n_hours": n_hours,
        "n_days": len(common_days),
        "total_delta_usd": float(np.sum(deltas)),
        "mean_hourly_delta_usd": float(np.mean(deltas)),
        "hac": asdict(hac),
        "bootstrap": asdict(boot),
        "daily_cluster_ci": day_ci,
    }


def run_study_b(
    cfg: Mapping[str, Any],
    *,
    raw_root: Path,
    processed_root: Path,
    dev_dates: Sequence[str],
    holdout_dates: Sequence[str],
) -> dict[str, Any]:
    """Study B: FIFO Passive Market-Making & Adverse Selection on real raw ticks."""
    symbols: list[str] = list(cfg["universe"]["symbols"])
    perp_market = str(cfg["universe"]["perp_market"])
    ds_cfg = cfg["universe"]["datasets"]
    sb = cfg["study_b_market_making"]
    inf = cfg["inference"]

    alpha_h = int(sb["alpha_horizon_ms"])
    primary_lat = int(sb["order_latency_ms"])
    primary_cxl_lat = int(sb["cancel_latency_ms"])
    latency_stress_list = [int(x) for x in sb["latency_stress_ms"]]
    fee_tiers = [float(f) for f in sb["maker_fee_tiers_bps"]]
    markout_horizons = tuple(int(h) for h in sb["markout_horizons_ms"])
    quote_notional = float(sb["quote_notional_usd"])
    max_inv_notional = float(sb["max_inventory_notional_usd"])
    q_scale = float(sb["queue_position_scale"])
    cxl_ahead = float(sb["cancel_ahead_fraction"])
    boot_samples = int(inf["bootstrap_samples"])
    seed = int(inf["random_seed"])
    alpha_tag = f"L{primary_lat}_H{alpha_h}"

    all_dates = list(dev_dates) + list(holdout_dates)
    per_symbol: dict[str, Any] = {}
    mm_trials_per_symbol = 6

    for sym in symbols:
        t_sym = time.perf_counter()
        tick_size, lot_size = _symbol_tick_lot(cfg, sym)
        feat_df, tgt_df = _load_symbol_frames(processed_root, sym, all_dates)
        full_cols = _full_causal_feature_cols(sym)

        # 1. Calibrate (alpha_skew_weight, alpha_cancel_threshold_bps) strictly on dev[-1]
        cal_day = dev_dates[-1]
        cal_train_dates = dev_dates[:-1] if len(dev_dates) > 1 else dev_dates
        cal_signals = _train_causal_alpha_for_dates(
            feat_df, tgt_df, full_cols, train_dates=cal_train_dates, eval_dates=[cal_day], alpha_tag=alpha_tag
        )[cal_day]
        alpha_std = max(0.05, float(np.std(cal_signals.alpha_bps)))

        q_cal = read_book_ticker(_archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, cal_day))
        t_cal = read_agg_trades(_archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, cal_day))
        prep_cal = prepare_tick_stream(RawTickStream.from_streams(q_cal, t_cal), cal_signals)

        base_cal_cfg = MarketMakerConfig(
            strategy="inventory_mm",
            quote_notional=quote_notional,
            max_inventory_notional=max_inv_notional,
            tick_size=tick_size,
            lot_size=lot_size,
            maker_fee_bps=0.0,
            order_latency_ms=primary_lat,
            cancel_latency_ms=primary_cxl_lat,
            queue_position_scale=q_scale,
            cancel_ahead_fraction=cxl_ahead,
            markout_horizons_ms=markout_horizons,
            initial_capital=max(50_000.0, max_inv_notional * 2.0),
        )
        inv_cal = simulate_market_maker(prep_cal, base_cal_cfg, cal_signals)
        min_fills_guard = max(5, int(0.20 * inv_cal.fills_total))

        best_params = {"alpha_skew_weight": 1.0, "alpha_cancel_threshold_bps": round(alpha_std, 4)}
        best_score = -math.inf
        for weight in (1.0, 2.0):
            for mult in (0.5, 1.0, 1.5):
                thr = round(float(mult * alpha_std), 4)
                cand_cfg = MarketMakerConfig(
                    strategy="alpha_skew_mm",
                    quote_notional=quote_notional,
                    max_inventory_notional=max_inv_notional,
                    tick_size=tick_size,
                    lot_size=lot_size,
                    maker_fee_bps=0.0,
                    order_latency_ms=primary_lat,
                    cancel_latency_ms=primary_cxl_lat,
                    queue_position_scale=q_scale,
                    cancel_ahead_fraction=cxl_ahead,
                    alpha_skew_weight=weight,
                    alpha_cancel_threshold_bps=thr,
                    markout_horizons_ms=markout_horizons,
                    initial_capital=max(50_000.0, max_inv_notional * 2.0),
                )
                cand_res = simulate_market_maker(prep_cal, cand_cfg, cal_signals)
                if cand_res.fills_total < min_fills_guard:
                    continue
                score = float(cand_res.realized_spread_bps.get(1000, -999.0))
                if score > best_score:
                    best_score = score
                    best_params = {"alpha_skew_weight": float(weight), "alpha_cancel_threshold_bps": float(thr)}

        del q_cal, t_cal, prep_cal

        # 2. Generate frozen holdout alpha streams (full cross-asset + perp-only for Study C MM attribution)
        ho_signals_full = _train_causal_alpha_for_dates(
            feat_df, tgt_df, full_cols, train_dates=dev_dates, eval_dates=holdout_dates, alpha_tag=alpha_tag
        )
        ho_signals_perp = _train_causal_alpha_for_dates(
            feat_df, tgt_df, BASE_FEATURE_COLS, train_dates=dev_dates, eval_dates=holdout_dates, alpha_tag=alpha_tag
        )

        # 3. Also run expanding walk-forward OOS across dev_dates[2:] (or dev_dates[-1:] in --fast)
        dev_wf_days = list(dev_dates[2:]) if len(dev_dates) >= 4 else [dev_dates[-1]]
        dev_wf_signals: dict[str, AlphaSignalStream] = {}
        for day in dev_wf_days:
            prior_days = [d for d in dev_dates if d < day]
            if prior_days:
                dev_wf_signals[day] = _train_causal_alpha_for_dates(
                    feat_df, tgt_df, full_cols, train_dates=prior_days, eval_dates=[day], alpha_tag=alpha_tag
                )[day]

        base_cfg_primary = MarketMakerConfig(
            quote_notional=quote_notional,
            max_inventory_notional=max_inv_notional,
            tick_size=tick_size,
            lot_size=lot_size,
            maker_fee_bps=0.0,
            order_latency_ms=primary_lat,
            cancel_latency_ms=primary_cxl_lat,
            queue_position_scale=q_scale,
            cancel_ahead_fraction=cxl_ahead,
            alpha_skew_weight=best_params["alpha_skew_weight"],
            alpha_cancel_threshold_bps=best_params["alpha_cancel_threshold_bps"],
            markout_horizons_ms=markout_horizons,
            initial_capital=max(50_000.0, max_inv_notional * 2.0),
        )

        # Replay Dev WF OOS days at primary latency
        dev_sessions: dict[str, list[MarketMakerResult]] = {
            "naive_mm": [],
            "inventory_mm": [],
            "alpha_skew_mm": [],
        }
        for day in dev_wf_days:
            sig = dev_wf_signals.get(day)
            if sig is None:
                continue
            q_day = read_book_ticker(_archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, day))
            t_day = read_agg_trades(_archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, day))
            prep = prepare_tick_stream(RawTickStream.from_streams(q_day, t_day), sig)
            res_map = compare_mm_strategies(
                prep,
                sig,
                base_config=base_cfg_primary,
                strategies=("naive_mm", "inventory_mm", "alpha_skew_mm"),
                return_fills=True,
            )
            for k, v in res_map.items():
                dev_sessions[k].append(v)
            del q_day, t_day, prep

        # Replay Untouched Terminal Holdout days across primary + stress latencies + perp-only ablation
        ho_sessions_by_lat: dict[int, dict[str, list[MarketMakerResult]]] = {
            lat: {"naive_mm": [], "inventory_mm": [], "alpha_skew_mm": []}
            for lat in latency_stress_list
        }
        ho_sessions_perp_only: list[MarketMakerResult] = []

        for day in holdout_dates:
            sig_full = ho_signals_full[day]
            sig_perp = ho_signals_perp[day]
            q_day = read_book_ticker(_archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, day))
            t_day = read_agg_trades(_archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, day))
            raw_day = RawTickStream.from_streams(q_day, t_day)
            prep_full = prepare_tick_stream(raw_day, sig_full)

            for lat in latency_stress_list:
                lat_cfg = MarketMakerConfig(
                    quote_notional=quote_notional,
                    max_inventory_notional=max_inv_notional,
                    tick_size=tick_size,
                    lot_size=lot_size,
                    maker_fee_bps=0.0,
                    order_latency_ms=lat,
                    cancel_latency_ms=lat,
                    queue_position_scale=q_scale,
                    cancel_ahead_fraction=cxl_ahead,
                    alpha_skew_weight=best_params["alpha_skew_weight"],
                    alpha_cancel_threshold_bps=best_params["alpha_cancel_threshold_bps"],
                    markout_horizons_ms=markout_horizons,
                    initial_capital=max(50_000.0, max_inv_notional * 2.0),
                )
                res_map = compare_mm_strategies(
                    prep_full,
                    sig_full,
                    base_config=lat_cfg,
                    strategies=("naive_mm", "inventory_mm", "alpha_skew_mm"),
                    return_fills=True,
                )
                for k, v in res_map.items():
                    ho_sessions_by_lat[lat][k].append(v)

            # Perp-only alpha ablation at primary latency
            perp_cfg = MarketMakerConfig(
                strategy="alpha_skew_mm",
                quote_notional=quote_notional,
                max_inventory_notional=max_inv_notional,
                tick_size=tick_size,
                lot_size=lot_size,
                maker_fee_bps=0.0,
                order_latency_ms=primary_lat,
                cancel_latency_ms=primary_cxl_lat,
                queue_position_scale=q_scale,
                cancel_ahead_fraction=cxl_ahead,
                alpha_skew_weight=best_params["alpha_skew_weight"],
                alpha_cancel_threshold_bps=best_params["alpha_cancel_threshold_bps"],
                markout_horizons_ms=markout_horizons,
                initial_capital=max(50_000.0, max_inv_notional * 2.0),
            )
            ho_sessions_perp_only.append(simulate_market_maker(prep_full, perp_cfg, sig_perp, return_fills=True))
            del q_day, t_day, raw_day, prep_full

        # Aggregate sessions & compute exact fee-tier sweeps
        dev_agg = {k: aggregate_market_maker_sessions(v) for k, v in dev_sessions.items() if v}
        ho_agg_by_lat: dict[str, dict[str, Any]] = {}
        fee_sweeps_holdout: dict[str, dict[str, dict[str, Any]]] = {}

        for lat in latency_stress_list:
            lat_key = f"{lat}ms"
            agg_map = {k: aggregate_market_maker_sessions(v) for k, v in ho_sessions_by_lat[lat].items()}
            ho_agg_by_lat[lat_key] = {k: _mm_result_summary(v) for k, v in agg_map.items()}

            fee_sweeps_holdout[lat_key] = {}
            for strat_name, sessions in ho_sessions_by_lat[lat].items():
                strat_sweep: dict[str, Any] = {}
                for fee_bps in fee_tiers:
                    repriced_sessions = [reprice_with_maker_fee(s, fee_bps) for s in sessions]
                    agg_fee = aggregate_market_maker_sessions(repriced_sessions)
                    strat_sweep[f"{fee_bps:.1f}"] = {
                        "maker_fee_bps": fee_bps,
                        "net_flattened_pnl_usd": agg_fee.net_flattened_pnl_usd,
                        "net_mtm_pnl_usd": agg_fee.net_mtm_pnl_usd,
                        "net_pnl_bps_on_turnover": agg_fee.net_pnl_bps_on_turnover,
                        "total_fees_usd": agg_fee.total_fees_usd,
                        "daily_sharpe": agg_fee.daily_sharpe,
                        "hourly_sharpe": agg_fee.hourly_sharpe,
                        "net_realized_spread_1s_bps": agg_fee.net_realized_spread_bps.get(1000),
                    }
                fee_sweeps_holdout[lat_key][strat_name] = strat_sweep

        ho_primary_naive = aggregate_market_maker_sessions(ho_sessions_by_lat[primary_lat]["naive_mm"])
        ho_primary_inv = aggregate_market_maker_sessions(ho_sessions_by_lat[primary_lat]["inventory_mm"])
        ho_primary_alpha = aggregate_market_maker_sessions(ho_sessions_by_lat[primary_lat]["alpha_skew_mm"])
        ho_perp_only_alpha = aggregate_market_maker_sessions(ho_sessions_perp_only)

        # Combined OOS (dev_wf + holdout) for larger multi-day paired inference
        comb_naive = aggregate_market_maker_sessions(
            dev_sessions["naive_mm"] + ho_sessions_by_lat[primary_lat]["naive_mm"]
        )
        comb_inv = aggregate_market_maker_sessions(
            dev_sessions["inventory_mm"] + ho_sessions_by_lat[primary_lat]["inventory_mm"]
        )
        comb_alpha = aggregate_market_maker_sessions(
            dev_sessions["alpha_skew_mm"] + ho_sessions_by_lat[primary_lat]["alpha_skew_mm"]
        )

        per_symbol[sym] = {
            "tick_size": tick_size,
            "lot_size": lot_size,
            "dev_calibrated_params": best_params,
            "dev_alpha_std_bps": alpha_std,
            "dev_walk_forward_primary": {k: _mm_result_summary(v) for k, v in dev_agg.items()},
            "holdout_by_latency": ho_agg_by_lat,
            "holdout_perp_only_alpha": _mm_result_summary(ho_perp_only_alpha),
            "holdout_fee_sweep": fee_sweeps_holdout,
            "holdout_paired_inference": {
                "alpha_vs_naive": _hourly_paired_stats(
                    ho_primary_alpha, ho_primary_naive, bootstrap_samples=boot_samples, seed=seed
                ),
                "alpha_vs_inventory": _hourly_paired_stats(
                    ho_primary_alpha, ho_primary_inv, bootstrap_samples=boot_samples, seed=seed + 1
                ),
                "alpha_full_vs_perp_only": _hourly_paired_stats(
                    ho_primary_alpha, ho_perp_only_alpha, bootstrap_samples=boot_samples, seed=seed + 2
                ),
                "as_1s_reduction_vs_naive_bps": (
                    ho_primary_naive.adverse_selection_bps.get(1000, 0.0)
                    - ho_primary_alpha.adverse_selection_bps.get(1000, 0.0)
                ),
                "as_1s_reduction_vs_inventory_bps": (
                    ho_primary_inv.adverse_selection_bps.get(1000, 0.0)
                    - ho_primary_alpha.adverse_selection_bps.get(1000, 0.0)
                ),
            },
            "combined_oos_paired_inference": {
                "alpha_vs_naive": _hourly_paired_stats(
                    comb_alpha, comb_naive, bootstrap_samples=boot_samples, seed=seed + 10
                ),
                "alpha_vs_inventory": _hourly_paired_stats(
                    comb_alpha, comb_inv, bootstrap_samples=boot_samples, seed=seed + 11
                ),
            },
        }
        print(
            f"[study_b] Completed {sym} in {time.perf_counter() - t_sym:.1f}s "
            f"(HO AS_1s: naive={ho_primary_naive.adverse_selection_bps.get(1000, 0.0):.3f}, "
            f"inv={ho_primary_inv.adverse_selection_bps.get(1000, 0.0):.3f}, "
            f"alpha={ho_primary_alpha.adverse_selection_bps.get(1000, 0.0):.3f} bps)",
            flush=True,
        )

    return {
        "alpha_horizon_ms": alpha_h,
        "primary_order_latency_ms": primary_lat,
        "primary_cancel_latency_ms": primary_cxl_lat,
        "latency_stress_ms": latency_stress_list,
        "queue_position_scale": q_scale,
        "cancel_ahead_fraction": cxl_ahead,
        "maker_fee_tiers_bps": fee_tiers,
        "markout_horizons_ms": list(markout_horizons),
        "calibration_trials_total": mm_trials_per_symbol * len(symbols),
        "symbols": per_symbol,
    }


def _eval_feature_set_oos(
    x_tr: NDArray[np.float64],
    y_tr: NDArray[np.float64],
    x_te: NDArray[np.float64],
    y_te: NDArray[np.float64],
    *,
    ridge_alpha: float = 100.0,
) -> tuple[dict[str, float], NDArray[np.float64]]:
    scaler = FoldStandardizer.fit(x_tr)
    reg = Ridge(alpha=ridge_alpha, fit_intercept=True)
    reg.fit(scaler.transform(x_tr), y_tr)
    preds = np.asarray(reg.predict(scaler.transform(x_te)), dtype=np.float64)
    y_bar = float(np.mean(y_tr))
    sse = float(np.sum((y_te - preds) ** 2))
    sst = float(np.sum((y_te - y_bar) ** 2))
    oos_r2 = 1.0 - sse / sst if sst > 1e-18 else 0.0
    q10, q90 = np.quantile(preds, [0.10, 0.90])
    top = float(np.mean(y_te[preds >= q90])) if bool((preds >= q90).any()) else 0.0
    bot = float(np.mean(y_te[preds <= q10])) if bool((preds <= q10).any()) else 0.0
    metrics = {
        "oos_r2": oos_r2,
        "pearson_ic": _safe_pearson(preds, y_te),
        "spearman_ic": _safe_spearman(preds, y_te),
        "decile_spread_bps": 0.5 * (top - bot),
        "mse": float(np.mean((y_te - preds) ** 2)),
    }
    return metrics, preds


def _regime_slice_stats(
    mask: NDArray[np.bool_],
    y_te: NDArray[np.float64],
    p_base: NDArray[np.float64],
    p_full: NDArray[np.float64],
    y_bar_tr: float,
) -> dict[str, Any]:
    n = int(np.sum(mask))
    if n < 20:
        return {"n_obs": n, "base_ic": 0.0, "full_ic": 0.0, "delta_ic": 0.0, "base_r2": 0.0, "full_r2": 0.0, "delta_r2": 0.0}
    ym = y_te[mask]
    pb = p_base[mask]
    pf = p_full[mask]
    sst = float(np.sum((ym - y_bar_tr) ** 2))
    r2_b = 1.0 - float(np.sum((ym - pb) ** 2)) / sst if sst > 1e-18 else 0.0
    r2_f = 1.0 - float(np.sum((ym - pf) ** 2)) / sst if sst > 1e-18 else 0.0
    ic_b = _safe_spearman(pb, ym)
    ic_f = _safe_spearman(pf, ym)
    return {
        "n_obs": n,
        "base_ic": ic_b,
        "full_ic": ic_f,
        "delta_ic": ic_f - ic_b,
        "base_r2": r2_b,
        "full_r2": r2_f,
        "delta_r2": r2_f - r2_b,
    }


def run_study_c(
    cfg: Mapping[str, Any],
    *,
    processed_root: Path,
    dev_dates: Sequence[str],
    holdout_dates: Sequence[str],
) -> dict[str, Any]:
    """Study C: Causal Spot-Perp and BTC->ETH/SOL lead-lag & regime attribution."""
    symbols: list[str] = list(cfg["universe"]["symbols"])
    sc = cfg["study_c_cross_asset"]
    inf = cfg["inference"]
    primary_delay = int(sc["primary_delay_ms"])
    delays = [int(d) for d in sc["cross_feed_delays_ms"]]
    sec_delay = next((d for d in delays if d != primary_delay), primary_delay)
    utc_sessions: dict[str, Sequence[int]] = sc["utc_sessions"]
    boot_samples = int(inf["bootstrap_samples"])
    seed = int(inf["random_seed"])
    all_dates = list(dev_dates) + list(holdout_dates)
    embargo_ms = int(cfg["study_a_horizon_taker"]["embargo_ms"])
    primary_lat = int(cfg["study_a_horizon_taker"]["primary_latency_ms"])
    alpha_h = int(cfg["study_b_market_making"]["alpha_horizon_ms"])
    alpha_tag = f"L{primary_lat}_H{alpha_h}"

    per_symbol: dict[str, Any] = {}
    for sym in symbols:
        feat_df, tgt_df = _load_symbol_frames(processed_root, sym, all_dates)
        non_stale = ~np.asarray(feat_df["is_stale"].to_numpy(), dtype=np.bool_)
        dates = np.asarray(feat_df["source_date"].to_numpy(), dtype=object)
        d_ts = np.asarray(feat_df["decision_time_ms"].to_numpy(), dtype=np.int64)
        utc_hr = np.asarray(feat_df["utc_hour"].to_numpy(), dtype=np.int8)
        rv_60s = np.asarray(feat_df["rv_60s_bps"].cast(pl.Float64).to_numpy(), dtype=np.float64)
        y_all = np.asarray(tgt_df[f"mid_ret_{alpha_tag}"].to_numpy(), dtype=np.float64)
        valid = np.asarray(tgt_df[f"valid_{alpha_tag}"].to_numpy(), dtype=np.bool_)

        ho_mask_all = np.isin(dates, list(holdout_dates)) & non_stale & valid & np.isfinite(y_all)
        ho_start_ts = int(np.min(d_ts[ho_mask_all]))
        tr_mask = (
            np.isin(dates, list(dev_dates))
            & non_stale
            & valid
            & np.isfinite(y_all)
            & (d_ts + primary_lat + alpha_h < ho_start_ts - embargo_ms)
        )

        # Volatility tercile cutoffs fit strictly on dev!
        dev_rv = rv_60s[tr_mask & np.isfinite(rv_60s)]
        q33, q67 = (float(np.quantile(dev_rv, 1.0 / 3.0)), float(np.quantile(dev_rv, 2.0 / 3.0))) if dev_rv.size > 10 else (0.0, 1.0)

        feature_sets: dict[str, list[str]] = {
            "perp_only": list(BASE_FEATURE_COLS),
            f"perp_plus_spot_{primary_delay}ms": list(BASE_FEATURE_COLS) + list(SPOT_FEATURE_COLS),
        }
        if sec_delay != primary_delay:
            feature_sets[f"perp_plus_spot_{sec_delay}ms"] = list(BASE_FEATURE_COLS) + [
                f"{c}_d{sec_delay}" for c in SPOT_FEATURE_COLS
            ]
        if sym != "BTCUSDT":
            feature_sets[f"perp_plus_spot_btc_{primary_delay}ms"] = (
                list(BASE_FEATURE_COLS) + list(SPOT_FEATURE_COLS) + list(peer_feature_cols("btc"))
            )
            if sec_delay != primary_delay:
                feature_sets[f"perp_plus_spot_btc_{sec_delay}ms"] = (
                    list(BASE_FEATURE_COLS)
                    + [f"{c}_d{sec_delay}" for c in SPOT_FEATURE_COLS]
                    + [f"{c}_d{sec_delay}" for c in peer_feature_cols("btc")]
                )

        ablation_metrics: dict[str, Any] = {}
        preds_by_set: dict[str, NDArray[np.float64]] = {}
        y_tr = y_all[tr_mask]
        y_te = y_all[ho_mask_all]
        for set_name, cols in feature_sets.items():
            x_mat = np.column_stack(
                [np.asarray(feat_df[col].cast(pl.Float64).to_numpy(), dtype=np.float64) for col in cols]
            )
            metrics, preds = _eval_feature_set_oos(x_mat[tr_mask], y_tr, x_mat[ho_mask_all], y_te)
            ablation_metrics[set_name] = metrics
            preds_by_set[set_name] = preds

        # Paired hourly MSE-reduction test (best full cross-asset vs perp_only)
        full_key = f"perp_plus_spot_btc_{primary_delay}ms" if sym != "BTCUSDT" else f"perp_plus_spot_{primary_delay}ms"
        sq_err_base = (y_te - preds_by_set["perp_only"]) ** 2
        sq_err_full = (y_te - preds_by_set[full_key]) ** 2
        hour_buckets = d_ts[ho_mask_all] // 3_600_000
        uniq_hours = np.unique(hour_buckets)
        hourly_mse_gain = np.asarray(
            [float(np.mean(sq_err_base[hour_buckets == h] - sq_err_full[hour_buckets == h])) for h in uniq_hours],
            dtype=np.float64,
        )
        mse_gain_hac = asdict(newey_west_hac(hourly_mse_gain)) if hourly_mse_gain.size >= 3 else None
        mse_gain_boot = (
            asdict(
                stationary_bootstrap_ci(
                    hourly_mse_gain,
                    expected_block_size=min(6.0, max(2.0, hourly_mse_gain.size / 6.0)),
                    samples=boot_samples,
                    seed=seed,
                )
            )
            if hourly_mse_gain.size >= 4
            else None
        )

        # Regime breakdown: UTC sessions & volatility terciles
        hr_te = utc_hr[ho_mask_all]
        rv_te = rv_60s[ho_mask_all]
        p_base = preds_by_set["perp_only"]
        p_full = preds_by_set[full_key]
        y_bar_tr = float(np.mean(y_tr))

        session_breakdown = {}
        for sess_name, bounds in utc_sessions.items():
            lo, hi = int(bounds[0]), int(bounds[1])
            session_breakdown[sess_name] = _regime_slice_stats((hr_te >= lo) & (hr_te < hi), y_te, p_base, p_full, y_bar_tr)

        vol_breakdown = {
            "low_vol": _regime_slice_stats(np.isfinite(rv_te) & (rv_te <= q33), y_te, p_base, p_full, y_bar_tr),
            "mid_vol": _regime_slice_stats(np.isfinite(rv_te) & (rv_te > q33) & (rv_te <= q67), y_te, p_base, p_full, y_bar_tr),
            "high_vol": _regime_slice_stats(np.isfinite(rv_te) & (rv_te > q67), y_te, p_base, p_full, y_bar_tr),
        }

        per_symbol[sym] = {
            "ablation": ablation_metrics,
            "full_feature_set": full_key,
            "delta_spearman_ic_full_vs_perp": ablation_metrics[full_key]["spearman_ic"] - ablation_metrics["perp_only"]["spearman_ic"],
            "delta_oos_r2_full_vs_perp": ablation_metrics[full_key]["oos_r2"] - ablation_metrics["perp_only"]["oos_r2"],
            "hourly_mse_reduction_hac": mse_gain_hac,
            "hourly_mse_reduction_bootstrap": mse_gain_boot,
            "vol_tercile_cutoffs_bps": [q33, q67],
            "utc_sessions": session_breakdown,
            "volatility_terciles": vol_breakdown,
        }
        print(
            f"[study_c] Completed {sym}: Perp IC={ablation_metrics['perp_only']['spearman_ic']:.4f} -> "
            f"Full IC={ablation_metrics[full_key]['spearman_ic']:.4f} "
            f"(delta={per_symbol[sym]['delta_spearman_ic_full_vs_perp']:+.4f})",
            flush=True,
        )

    return {
        "horizon_ms": alpha_h,
        "execution_latency_ms": primary_lat,
        "cross_feed_delays_ms": delays,
        "primary_delay_ms": primary_delay,
        "symbols": per_symbol,
    }


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "savefig.dpi": 300,
        }
    )


def _fmt_horizon_label(h_ms: int) -> str:
    return f"{h_ms}ms" if h_ms < 1000 else f"{h_ms // 1000}s"


def generate_all_figures(summary: Mapping[str, Any], figures_dir: Path) -> list[str]:
    """Generate all 4 publication-grade 300-DPI figures directly from verified study summary."""
    _configure_matplotlib()
    figures_dir.mkdir(parents=True, exist_ok=True)
    meta = summary["metadata"]
    date_subtitle = (
        f"Binance USD-M Perpetuals & Spot | Dev: {meta['dev_dates'][0]}..{meta['dev_dates'][-1]} "
        f"| Untouched Holdout: {meta['holdout_dates'][0]}..{meta['holdout_dates'][-1]} (Full 24h UTC)"
    )
    generated: list[str] = []

    # -------------------------------------------------------------------------
    # Figure 1: Signal Horizon & Latency Decay + Movement vs Direction AUC
    # -------------------------------------------------------------------------
    sa = summary["study_a_horizon_taker"]
    symbols = list(sa["symbols"].keys())
    primary_sym = "BTCUSDT" if "BTCUSDT" in sa["symbols"] else symbols[0]
    btc_decay = sa["symbols"][primary_sym]["decay_surface_holdout"]
    horizons = sorted({int(r["horizon_ms"]) for r in btc_decay})
    latencies = sorted({int(r["latency_ms"]) for r in btc_decay})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), constrained_layout=True)
    lat_colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["indigo"], PALETTE["amber"], PALETTE["crimson"]]
    x_pos = np.arange(len(horizons))
    x_labels = [_fmt_horizon_label(h) for h in horizons]

    max_markout = 0.0
    for idx, lat in enumerate(latencies):
        by_h = {int(r["horizon_ms"]): r for r in btc_decay if int(r["latency_ms"]) == lat}
        ys = [float(by_h[h]["decile_spread_bps"]) for h in horizons if h in by_h]
        xs = [i for i, h in enumerate(horizons) if h in by_h]
        if ys:
            max_markout = max(max_markout, max(ys))
        ax1.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.1,
            markersize=5.4,
            color=lat_colors[idx % len(lat_colors)],
            label=f"Latency = {lat}ms",
        )

    y_top = max(1.18, max_markout * 1.35)
    ax1.axhline(1.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.6, label="Min Taker Fee Hurdle (1.0 bps RT)")
    ax1.axhspan(1.0, y_top, color=PALETTE["crimson"], alpha=0.08)
    ax1.text(
        0.5,
        1.035,
        "Unprofitable Taker Fee Wall (VIP RT = 1.0–4.0 bps; Retail VIP0 = 8.0 bps)",
        color=PALETTE["crimson"],
        fontsize=8.3,
        fontweight="bold",
        va="bottom",
    )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(0.0, y_top)
    ax1.set_xlabel("Forecast Horizon")
    ax1.set_ylabel("Top/Bottom Decile Expected Markout (bps)")
    ax1.set_title(f"A. {primary_sym} Markout Decay Across Execution Latencies")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.3, bbox_to_anchor=(0.0, 0.82))

    sym_colors = {"BTCUSDT": PALETTE["navy"], "ETHUSDT": PALETTE["teal"], "SOLUSDT": PALETTE["amber"]}
    primary_lat = int(sa["primary_latency_ms"])
    for sym in symbols:
        s_rows = [r for r in sa["symbols"][sym]["decay_surface_holdout"] if int(r["latency_ms"]) == primary_lat]
        by_h = {int(r["horizon_ms"]): r for r in s_rows}
        xs = [i for i, h in enumerate(horizons) if h in by_h and by_h[h].get("movement_auc") is not None]
        mv_auc = [float(by_h[horizons[i]]["movement_auc"]) for i in xs]
        dr_auc = [float(by_h[horizons[i]]["conditional_direction_auc"]) for i in xs]
        col = sym_colors.get(sym, PALETTE["slate"])
        ax2.plot(xs, mv_auc, marker="s", linewidth=2.1, markersize=5.2, color=col, linestyle="-", label=f"{sym} Movement AUC")
        ax2.plot(xs, dr_auc, marker="o", linewidth=1.9, markersize=5.0, color=col, linestyle="--", alpha=0.9, label=f"{sym} Direction AUC")

    ax2.axhline(0.5, color="#94A3B8", linestyle=":", linewidth=1.2)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylim(0.46, 1.00)
    ax2.set_xlabel(f"Forecast Horizon (Execution Latency = {primary_lat}ms)")
    ax2.set_ylabel("Out-of-Sample ROC AUC")
    ax2.set_title("B. Volatility/Movement vs Conditional Direction AUC")
    ax2.legend(loc="lower left", ncol=2, fontsize=8.0)

    fig.suptitle(f"Study A: Microstructure Signal Decay & Volatility vs Direction Decomposition\n{date_subtitle}", fontsize=12, fontweight="bold")
    p1 = figures_dir / "horizon_latency_decay.png"
    fig.savefig(p1)
    plt.close(fig)
    generated.append(p1.name)

    # -------------------------------------------------------------------------
    # Figure 2: Passive Market-Making Adverse Selection & Holdout Net PnL
    # -------------------------------------------------------------------------
    sb = summary["study_b_market_making"]
    mk_horizons = [int(h) for h in sb["markout_horizons_ms"]]
    mk_x = np.arange(len(mk_horizons))
    mk_labels = [_fmt_horizon_label(h) for h in mk_horizons]
    lat_primary_key = f"{int(sb['primary_order_latency_ms'])}ms"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), constrained_layout=True)
    strat_styles = {
        "naive_mm": ("Naive MM (Symmetric)", PALETTE["crimson"], "o", "-"),
        "inventory_mm": ("Inventory MM (A-S Skew)", PALETTE["amber"], "s", "--"),
        "alpha_skew_mm": ("Alpha-Skew MM (Causal + Cancel)", PALETTE["teal"], "^", "-"),
    }

    # Panel A: BTCUSDT Post-Fill Adverse Selection Curve (cleanly showing Alpha-Skew < Inventory MM and rebate gap)
    btc_mm_ho = sb["symbols"][primary_sym]["holdout_by_latency"][lat_primary_key]
    max_as = 0.0
    for strat_key, (label, color, marker, ls) in strat_styles.items():
        ys = [float(btc_mm_ho[strat_key]["adverse_selection_bps"].get(str(h), 0.0)) for h in mk_horizons]
        if ys:
            max_as = max(max_as, max(ys))
        ax1.plot(mk_x, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=6)

    ax1.axhline(0.20, color=PALETTE["emerald"], linestyle=":", linewidth=1.6, label="VIP9 Maker Rebate Breakeven (0.20 bps)")
    ax1.axhline(0.0, color="#64748B", linestyle="-", linewidth=0.9, alpha=0.6)
    ax1.set_xticks(mk_x)
    ax1.set_xticklabels(mk_labels)
    ax1.set_ylim(-0.02, max(0.82, max_as * 1.18))
    ax1.set_xlabel("Post-Fill Markout Horizon")
    ax1.set_ylabel("Mean Post-Fill Adverse Selection (bps)")
    ax1.set_title(f"A. {primary_sym} Post-Fill Adverse Selection ({lat_primary_key} Latency)")
    ax1.legend(loc="upper left", fontsize=8.4)

    # Panel B: Holdout Net Flattened PnL ($k) Across Assets & Strategies (0.0 bps vs -0.2 bps VIP rebate)
    x_sym = np.arange(len(symbols))
    w_mm = 0.25
    strat_order = ["naive_mm", "inventory_mm", "alpha_skew_mm"]
    min_pnl_k = 0.0
    for s_idx, strat_key in enumerate(strat_order):
        label, color, _, _ = strat_styles[strat_key]
        pnl_0 = [
            float(sb["symbols"][sym]["holdout_fee_sweep"][lat_primary_key][strat_key]["0.0"]["net_flattened_pnl_usd"]) / 1e3
            for sym in symbols
        ]
        pnl_reb = [
            float(sb["symbols"][sym]["holdout_fee_sweep"][lat_primary_key][strat_key]["-0.2"]["net_flattened_pnl_usd"]) / 1e3
            for sym in symbols
        ]
        min_pnl_k = min(min_pnl_k, min(pnl_0), min(pnl_reb))
        pos = x_sym + (s_idx - 1) * w_mm
        ax2.bar(pos, pnl_0, width=w_mm * 0.92, color=color, alpha=0.88, label=f"{label.split(' (')[0]} (0 bps)", edgecolor="white")
        ax2.scatter(pos, pnl_reb, color="white", edgecolor=color, s=46, zorder=5, linewidth=1.8, label="_nolegend_")

    # Add legend proxy for VIP rebate markers and annotate paired HAC t-stats cleanly above y=0
    ax2.scatter([], [], color="white", edgecolor="#1E293B", s=46, linewidth=1.8, label="With -0.2 bps VIP Rebate")
    y_top_mm = max(36.0, abs(min_pnl_k) * 0.22)
    for idx, sym in enumerate(symbols):
        pi = sb["symbols"][sym]["holdout_paired_inference"]["alpha_vs_naive"]
        hac_t = pi["hac"]["t_stat"] if pi.get("hac") else None
        delta_k = float(pi["total_delta_usd"]) / 1e3
        naive_0 = float(sb["symbols"][sym]["holdout_fee_sweep"][lat_primary_key]["naive_mm"]["0.0"]["net_flattened_pnl_usd"]) / 1e3
        pct_red = (100.0 * delta_k / abs(naive_0)) if abs(naive_0) > 1e-6 else 0.0
        txt = f"+${delta_k:.0f}k (-{pct_red:.0f}%)\nHAC t={hac_t:+.1f}" if hac_t is not None else f"+${delta_k:.0f}k"
        ax2.text(
            x_sym[idx],
            y_top_mm * 0.14,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["navy"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.96},
        )

    ax2.axhline(0.0, color="#334155", linewidth=1.0)
    ax2.set_xticks(x_sym)
    ax2.set_xticklabels(symbols)
    ax2.set_ylim(min(min_pnl_k * 1.18, -10.0), y_top_mm)
    ax2.set_ylabel("Untouched Holdout Net Flattened PnL ($ thousands)")
    ax2.set_title(f"B. Holdout Net PnL Reduction vs Naive MM ({lat_primary_key} Latency)")
    ax2.legend(loc="lower left", fontsize=8.2, ncol=2)

    fig.suptitle(f"Study B: FIFO Passive Market-Making & Adverse Selection (Back-of-Queue Scale = 1.0)\n{date_subtitle}", fontsize=12, fontweight="bold")
    p2 = figures_dir / "maker_adverse_selection.png"
    fig.savefig(p2)
    plt.close(fig)
    generated.append(p2.name)

    # -------------------------------------------------------------------------
    # Figure 3: Cross-Asset & Spot-Perp Lead-Lag + Regime Attribution
    # -------------------------------------------------------------------------
    sc = summary["study_c_cross_asset"]
    p_delay = int(sc["primary_delay_ms"])
    delays = [int(d) for d in sc["cross_feed_delays_ms"]]
    s_delay = next((d for d in delays if d != p_delay), p_delay)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), constrained_layout=True)
    x_sym = np.arange(len(symbols))
    bar_w = 0.19
    delta_specs = [
        (f"perp_plus_spot_{p_delay}ms", f"+Spot ({p_delay}ms)", PALETTE["teal"]),
        (f"perp_plus_spot_{s_delay}ms", f"+Spot ({s_delay}ms)", "#5EEAD4"),
        (f"perp_plus_spot_btc_{p_delay}ms", f"+Spot +BTC ({p_delay}ms)", PALETTE["navy"]),
        (f"perp_plus_spot_btc_{s_delay}ms", f"+Spot +BTC ({s_delay}ms)", "#6366F1"),
    ]
    max_dr2 = 0.0
    labeled_keys: set[str] = set()
    for sym_idx, sym in enumerate(symbols):
        abl = sc["symbols"][sym]["ablation"]
        base_r2 = float(abl["perp_only"]["oos_r2"])
        present = [(k, lbl, col) for (k, lbl, col) in delta_specs if k in abl]
        n_p = len(present)
        for p_idx, (key, lbl, color) in enumerate(present):
            val = (float(abl[key]["oos_r2"]) - base_r2) * 1e4
            max_dr2 = max(max_dr2, val)
            offset = (p_idx - 0.5 * (n_p - 1)) * bar_w
            ax1.bar(
                x_sym[sym_idx] + offset,
                val,
                width=bar_w * 0.90,
                color=color,
                label=lbl if key not in labeled_keys else "_nolegend_",
                edgecolor="white",
                linewidth=0.7,
            )
            labeled_keys.add(key)

    for idx, sym in enumerate(symbols):
        base_r2_pct = 100.0 * float(sc["symbols"][sym]["ablation"]["perp_only"]["oos_r2"])
        hac = sc["symbols"][sym].get("hourly_mse_reduction_hac")
        t_str = f"t={hac['t_stat']:+.2f}" if hac is not None else ""
        top_val = max(
            (float(v["oos_r2"]) - float(sc["symbols"][sym]["ablation"]["perp_only"]["oos_r2"])) * 1e4
            for v in sc["symbols"][sym]["ablation"].values()
        )
        ax1.text(
            x_sym[idx],
            max(top_val, 0.0) + max(0.8, max_dr2 * 0.05),
            f"Base $R^2$={base_r2_pct:.2f}%\nMSE HAC {t_str}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1E293B",
        )

    ax1.axhline(0.0, color="#334155", linewidth=0.9)
    ax1.set_xticks(x_sym)
    ax1.set_xticklabels(symbols)
    ax1.set_ylim(min(0.0, -1.0), max(5.0, max_dr2 * 1.38))
    ax1.set_ylabel(r"Incremental OOS $\Delta R^2$ vs Perp-Only (bps of variance, $\times 10^{-4}$)")
    ax1.set_title(f"A. Causal Spot-Perp & BTC Lead-Lag Lift ({_fmt_horizon_label(int(sc['horizon_ms']))})")
    ax1.legend(loc="upper right", fontsize=8.2)

    # Panel B: Regime Breakdown (Baseline IC bars + annotated cross-asset ΔIC lift!)
    regimes = ["Asia\n(00-08)", "Europe\n(08-16)", "US\n(16-24)", "Low Vol\nTercile", "Mid Vol\nTercile", "High Vol\nTercile"]
    reg_x = np.arange(len(regimes))
    base_reg_ic: list[float] = []
    full_reg_ic: list[float] = []
    delta_reg_ic: list[float] = []
    for key_grp, subkey in [
        ("utc_sessions", "asia"),
        ("utc_sessions", "europe"),
        ("utc_sessions", "us"),
        ("volatility_terciles", "low_vol"),
        ("volatility_terciles", "mid_vol"),
        ("volatility_terciles", "high_vol"),
    ]:
        b_vals = [float(sc["symbols"][s][key_grp][subkey]["base_ic"]) for s in symbols]
        f_vals = [float(sc["symbols"][s][key_grp][subkey]["full_ic"]) for s in symbols]
        base_reg_ic.append(float(np.mean(b_vals)))
        full_reg_ic.append(float(np.mean(f_vals)))
        delta_reg_ic.append(float(np.mean(f_vals) - np.mean(b_vals)))

    w2 = 0.34
    ax2.bar(reg_x - w2 / 2, base_reg_ic, width=w2, color=PALETTE["slate"], label="Perp Only", edgecolor="white")
    ax2.bar(reg_x + w2 / 2, full_reg_ic, width=w2, color=PALETTE["navy"], label=f"Full Cross-Asset ({p_delay}ms)", edgecolor="white")
    max_reg_ic = max(full_reg_ic + base_reg_ic) if full_reg_ic else 0.4
    for i, (f_ic, d_ic) in enumerate(zip(full_reg_ic, delta_reg_ic, strict=True)):
        ax2.text(
            reg_x[i],
            max(f_ic, base_reg_ic[i]) + 0.009,
            f"Δ={d_ic:+.4f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["teal"] if d_ic > 0.001 else "#475569",
        )
    ax2.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.1)
    ax2.set_xticks(reg_x)
    ax2.set_xticklabels(regimes, fontsize=8.8)
    ax2.set_ylim(0.0, max(0.45, max_reg_ic * 1.26))
    ax2.set_ylabel("Mean OOS Spearman IC (3-Asset Avg)")
    ax2.set_title("B. Predictability & Cross-Asset Lift Across Regimes")
    ax2.legend(loc="upper right", fontsize=8.4)

    fig.suptitle(f"Study C: Cross-Asset Lead-Lag & Intraday Regime Attribution\n{date_subtitle}", fontsize=12, fontweight="bold")
    p3 = figures_dir / "cross_asset_regime_attribution.png"
    fig.savefig(p3)
    plt.close(fig)
    generated.append(p3.name)

    # -------------------------------------------------------------------------
    # Figure 4: C++17 Integer-Tick Atomic L2 Engine Benchmark
    # -------------------------------------------------------------------------
    cpp = summary["cpp_benchmark"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1), constrained_layout=True)

    impl_labels = ["Pure Python\nAtomic Replayer", "C++17 Per-Event\nctypes FFI", "C++17 Zero-Copy\nBatch Stream"]
    eps_m = [
        float(cpp["python_events_per_sec"]) / 1e6,
        float(cpp["cpp_per_event_events_per_sec"] or 0.0) / 1e6,
        float(cpp["cpp_batch_events_per_sec"] or 0.0) / 1e6,
    ]
    ns_vals = [
        float(cpp["python_ns_per_event"]),
        float(cpp["cpp_per_event_ns_per_event"] or 0.0),
        float(cpp["cpp_batch_ns_per_event"] or 0.0),
    ]
    sp_vals = [
        1.0,
        float(cpp["speedup_per_event_vs_python"] or 0.0),
        float(cpp["speedup_batch_vs_python"] or 0.0),
    ]
    bar_colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["teal"]]
    bars = ax1.bar(np.arange(3), eps_m, color=bar_colors, width=0.54, edgecolor="white")
    ax1.set_yscale("log")
    ax1.set_xticks(np.arange(3))
    ax1.set_xticklabels(impl_labels)
    ax1.set_ylabel("Throughput (Millions of Events / sec, log scale)")
    ax1.set_ylim(0.03, max(eps_m) * 4.5)
    ax1.set_title(f"A. Replay Throughput ({int(cpp['num_events']):,d} Events, Depth={int(cpp['depth'])}, 0 Mismatches)")
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        if h > 0:
            suffix = f", {sp_vals[idx]:.1f}x" if idx > 0 else " (1.0x)"
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.18,
                f"{h:.2f}M/s\n({ns_vals[idx]:.0f} ns/ev{suffix})",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color="#1E293B",
            )

    scaling = cpp.get("depth_scaling") or []
    if scaling:
        depths = [int(pt["depth"]) for pt in scaling]
        py_ns_d = [float(pt["python_ns_per_event"]) for pt in scaling]
        cpp_ns_d = [float(pt["cpp_batch_ns_per_event"]) for pt in scaling]
        speedups = [float(pt["speedup_batch_vs_python"]) for pt in scaling]
        ax2.plot(depths, py_ns_d, marker="o", linewidth=2.2, color=PALETTE["slate"], label="Python Latency (ns/ev)")
        ax2.plot(depths, cpp_ns_d, marker="^", linewidth=2.2, color=PALETTE["teal"], label="C++17 Batch Latency (ns/ev)")
        ax2.set_yscale("log")
        ax2.set_xticks(depths)
        ax2.set_ylim(55.0, max(py_ns_d) * 2.2)
        ax2.set_xlabel("Order-Book Depth (Levels per Side)")
        ax2.set_ylabel("Per-Event Latency (ns/event, log scale)")
        ax2.set_title("B. Latency Scaling & Speedup vs Book Depth")
        for d, c_ns, sp in zip(depths, cpp_ns_d, speedups, strict=True):
            ax2.annotate(
                f"{sp:.0f}x",
                xy=(d, c_ns),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=9.2,
                fontweight="bold",
                color=PALETTE["navy"],
            )
        ax2.legend(loc="center right")
    else:
        ax2.text(0.5, 0.5, "Depth scaling disabled", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("B. Depth Scaling")

    fig.suptitle(
        "C++17 Integer-Tick Atomic L2 Order-Book Engine vs Pure-Python Reference (Exact Parity Verified)",
        fontsize=12,
        fontweight="bold",
    )
    p4 = figures_dir / "cpp_replay_benchmark.png"
    fig.savefig(p4)
    plt.close(fig)
    generated.append(p4.name)

    return generated


def run_study_from_config(
    config_path: Path,
    *,
    fast: bool = False,
    skip_download: bool = False,
    recompute_features: bool = False,
    output_summary: Path | None = None,
    figures_dir: Path | None = None,
    base_dir: Path | None = None,
    include_depth_scaling: bool = True,
) -> dict[str, Any]:
    """Execute the full reproducible microstructure study from a YAML config file."""
    t_start = time.perf_counter()
    cfg: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = base_dir.resolve() if base_dir is not None else REPO_ROOT

    raw_root = _resolve_path(cfg["paths"]["raw_data_dir"], root)
    processed_root = _resolve_path(cfg["paths"]["processed_data_dir"], root)
    holdout_manifest_path = _resolve_path(cfg["paths"]["holdout_manifest"], root)
    summary_path = output_summary if output_summary is not None else _resolve_path(cfg["paths"]["summary_json"], root)
    figs_path = figures_dir if figures_dir is not None else _resolve_path(cfg["paths"]["figures_dir"], root)

    mode = "fast" if fast else "full"
    date_cfg = cfg["dates"][mode]
    dev_dates = [str(d) for d in date_cfg["dev_dates"]]
    holdout_dates = [str(d) for d in date_cfg["holdout_dates"]]
    assert_terminal_holdout_partition(dev_dates, holdout_dates)
    all_dates = dev_dates + holdout_dates

    # 1. Verify / download raw archives & record SHA-256 manifest
    provenance = ensure_archives(cfg, dates=all_dates, raw_root=raw_root, skip_download=skip_download)

    # Persist cryptographic holdout partition manifest inside gitignored data/processed/
    holdout_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_payload = {
        "study_name": cfg["study_name"],
        "mode": mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dev_dates": dev_dates,
        "holdout_dates": holdout_dates,
        "input_manifest_sha256": provenance["manifest_sha256"],
        "archive_count": provenance["file_count"],
        "total_bytes": provenance["total_bytes"],
    }
    holdout_manifest_path.write_text(json.dumps(holdout_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 2. Build / load daily causal feature & target caches
    raw_stats = build_or_load_daily_caches(
        cfg,
        dates=all_dates,
        raw_root=raw_root,
        processed_root=processed_root,
        recompute=recompute_features,
    )

    # 3. Study A
    study_a = run_study_a(cfg, processed_root=processed_root, dev_dates=dev_dates, holdout_dates=holdout_dates)

    # 4. Study B
    study_b = run_study_b(
        cfg,
        raw_root=raw_root,
        processed_root=processed_root,
        dev_dates=dev_dates,
        holdout_dates=holdout_dates,
    )

    # 5. Study C
    study_c = run_study_c(cfg, processed_root=processed_root, dev_dates=dev_dates, holdout_dates=holdout_dates)

    # 6. C++17 L2 Engine Benchmark
    cpp_cfg = cfg["cpp_benchmark"]
    cpp_bench = benchmark_l2_replay(
        num_events=int(cpp_cfg["n_events"]),
        depth=20,
        ofi_levels=5,
        seed=int(cpp_cfg["seed"]),
        inject_faults=True,
        include_depth_scaling=include_depth_scaling,
    ).to_dict()

    # Compact SHA-256 summary by archive key (portable, zero workstation paths)
    compact_checksums = {item["key"]: item["sha256"] for item in provenance["files"]}

    summary: dict[str, Any] = _sanitize_json(
        {
            "metadata": {
                "study_name": cfg["study_name"],
                "mode": mode,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "symbols": list(cfg["universe"]["symbols"]),
                "dev_dates": dev_dates,
                "holdout_dates": holdout_dates,
                "date_rationale": str(date_cfg.get("rationale", "")).strip(),
                "decision_grid_ms": int(cfg["sampling"]["decision_grid_ms"]),
                "elapsed_seconds": round(time.perf_counter() - t_start, 2),
                "archive_count": provenance["file_count"],
                "total_archive_bytes": provenance["total_bytes"],
                "input_manifest_sha256": provenance["manifest_sha256"],
                "checksums_verified": provenance["checksums_verified"],
                "raw_volume_by_symbol": raw_stats,
            },
            "study_a_horizon_taker": study_a,
            "study_b_market_making": study_b,
            "study_c_cross_asset": study_c,
            "cpp_benchmark": cpp_bench,
            "input_archive_sha256": compact_checksums,
        }
    )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    figures = generate_all_figures(summary, figs_path)
    summary["metadata"]["figures"] = figures
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[done] Study summary written to {summary_path} ({summary_path.stat().st_size / 1024:.1f} KB); figures={figures}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the reproducible real-market Binance Vision microstructure study.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Study YAML config path.")
    parser.add_argument("--fast", action="store_true", help="Run 3-day fast reproduction subset inside dev window.")
    parser.add_argument("--skip-download", action="store_true", help="Fail if any archive is missing from local cache.")
    parser.add_argument("--recompute-features", action="store_true", help="Ignore cached feature/target parquets.")
    parser.add_argument("--figures-only", action="store_true", help="Regenerate figures from existing summary JSON.")
    parser.add_argument("--output-summary", type=Path, default=None, help="Override summary JSON destination.")
    parser.add_argument("--figures-dir", type=Path, default=None, help="Override figures output directory.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.figures_only:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        summary_path = args.output_summary or _resolve_path(cfg["paths"]["summary_json"], REPO_ROOT)
        figs_path = args.figures_dir or _resolve_path(cfg["paths"]["figures_dir"], REPO_ROOT)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        figs = generate_all_figures(summary, figs_path)
        print(f"[figures-only] Regenerated {figs} in {figs_path}")
        return 0

    run_study_from_config(
        args.config,
        fast=args.fast,
        skip_download=args.skip_download,
        recompute_features=args.recompute_features,
        output_summary=args.output_summary,
        figures_dir=args.figures_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
