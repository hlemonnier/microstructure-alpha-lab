"""Reproducible end-to-end real-market microstructure study runner (Phase 2).

Executes:
  - SHA-256-verified Binance Vision archive download / cache validation (data/raw)
    across two contrasting 10-day regimes (volatile Mar 2024 + calm Aug 2023 =
    20 full 24h UTC days, 14 dev + 6 untouched terminal holdout days)
  - Strictly causal single-pass Polars/NumPy feature + target caching (data/processed)
  - Immutable terminal holdout partitioning per regime
  - Study A (Multi-Regime): 8x5 Horizon x Latency decay surface, log-loss decomposition,
    purged walk-forward expected-edge taker backtest (HAC/bootstrap/DSR/White RC/BH-FDR),
    and strictly causal delayed-release Online RLS vs Daily Batch Ridge comparison
  - Study B + B2: FIFO passive market-making A/B attribution, event-driven sub-second
    causal alpha, queue-preserving hysteresis (`queue_preserve_mm`), latency breakeven
    curve (0..100ms), and Realized Spread vs Fill Rate / Turnover Pareto frontier
  - Study C (Multi-Regime): Causal Spot-Perp and BTC->ETH/SOL cross-asset lead-lag
    attribution across 25ms/50ms publisher delays, UTC sessions, and volatility terciles
  - Study D: Real multi-level 500-level L2 exchange replay wired directly through the
    C++17 integer-tick atomic L2 engine (`libl2_replay`) + depth-band OOS attribution
  - Study E: Synchronized multi-asset beta-neutral portfolio MM & BTC-perp delta hedging
    (`isolated_mm` vs `portfolio_beta_skew_mm` vs `portfolio_btc_hedge_mm`)
  - C++17 integer-tick L2 engine vs Python parity & depth-scaling benchmark
  - 8 publication-grade 300-DPI figures (docs/figures/*.png) & compact docs/study_summary.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray
from scipy import stats
from sklearn.linear_model import Ridge

from lob_forge.binance_vision import archive_key, download_key_with_status, sha256_file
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
from lob_forge.dislocation_strategy import (
    DislocationBacktestResult,
    DislocationConfig,
    DislocationPortfolioResult,
    ExecutableQuoteGrid,
    ExecutionMode,
    aggregate_dislocation_portfolio,
    apply_study_f_bh_fdr,
    build_dislocation_feature_matrices,
    extract_executable_quotes_at_latency,
    fit_dual_horizon_model,
    generate_walkforward_dual_predictions,
    make_dev_walkforward_folds,
    reprice_dislocation_result,
    select_threshold_on_dev_portfolio,
    simulate_dislocation_strategy,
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
from lob_forge.l2_study import L2StudyConfig, run_real_l2_study
from lob_forge.market_maker import (
    AlphaSignalStream,
    EventDrivenAlphaWeights,
    MarketMakerConfig,
    MarketMakerResult,
    MMLatencyParetoSweepResult,
    MMQueueRebateFrontierResult,
    RawTickStream,
    aggregate_market_maker_sessions,
    aggregate_mm_latency_pareto_sweeps,
    aggregate_mm_queue_rebate_frontiers,
    compare_mm_strategies,
    fit_event_driven_alpha_weights,
    predict_event_driven_alpha,
    prepare_tick_stream,
    rebate_fee_key,
    reprice_with_maker_fee,
    run_mm_latency_pareto_sweep,
    run_mm_queue_rebate_frontier,
    simulate_market_maker,
)
from lob_forge.models import (
    AlphaBackend,
    AlphaSignalModel,
    CVFold,
    FoldStandardizer,
    HGBExpectedEdge,
    PurgedWalkForwardCV,
    RidgeExpectedEdge,
    RLSModelMetrics,
    _predict_3class_probs,
    compare_batch_vs_online_rls,
    long_net_edge_bps,
    run_purged_taker_walk_forward,
    short_net_edge_bps,
    simulate_non_overlapping_taker,
)
from lob_forge.portfolio_mm import (
    PortfolioMMConfig,
    PortfolioMMResult,
    aggregate_portfolio_mm_sessions,
    compare_portfolio_mm_modes,
    estimate_causal_betas,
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
        return obj.name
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


def _study_outputs(cfg: Mapping[str, Any], root: Path, fast: bool) -> tuple[Path, Path, Path]:
    """Keep short development runs separate from the published full study."""
    paths = cfg["paths"]
    if fast:
        directory = _resolve_path(paths.get("fast_output_dir", "artifacts/fast"), root)
        return directory / "study_summary.json", directory / "figures", directory / "holdout_manifest.json"
    return (
        _resolve_path(paths["summary_json"], root),
        _resolve_path(paths["figures_dir"], root),
        _resolve_path(paths["holdout_manifest"], root),
    )


def _study_dates(block: Mapping[str, Any], key: str) -> list[str]:
    # Some folds fit on a prefix and validate on the last day. Never silently reorder it.
    days = [str(d) for d in block[key]]
    try:
        canonical = [date.fromisoformat(d).isoformat() for d in days]
    except ValueError as exc:
        raise ValueError(f"{key} must contain valid YYYY-MM-DD dates") from exc
    if days != canonical or days != sorted(set(days)):
        raise ValueError(f"{key} must contain unique YYYY-MM-DD dates in chronological order")
    return days


def _extract_regimes(cfg: Mapping[str, Any], mode: str) -> dict[str, dict[str, Any]]:
    """Check selected windows before downloads, feature construction or partial refreshes."""
    blocks = cfg.get("regimes") or {"volatile_2024q1": {**cfg["dates"], "label": "Primary Regime"}}
    # Validate the full schedule too, so another regime cannot expose a terminal day.
    full = _extract_regimes(cfg, "full") if mode == "fast" else {}
    regimes: dict[str, dict[str, Any]] = {}
    seen_dev: set[str] = set()
    seen_holdout: set[str] = set()
    for reg_id, rcfg in blocks.items():
        block = rcfg[mode]
        dev = _study_dates(block, "dev_dates")
        ho = _study_dates(block, "holdout_dates")
        assert_terminal_holdout_partition(dev, ho)
        if seen_holdout.intersection(dev + ho) or seen_dev.intersection(ho):
            raise ValueError(f"{reg_id}: holdout dates cannot be reused across regimes")
        if mode == "fast" and not set(dev + ho).issubset(full[str(reg_id)]["dev_dates"]):
            raise ValueError(f"{reg_id}: fast dates must lie within the full development window")
        seen_dev.update(dev)
        seen_holdout.update(ho)
        regimes[str(reg_id)] = {
            "label": str(rcfg.get("label", reg_id)),
            "dev_dates": dev,
            "holdout_dates": ho,
            "rationale": str(rcfg.get("rationale", block.get("rationale", ""))).strip(),
        }
    return regimes


def _check_refresh(
    summary: Mapping[str, Any], mode: str, regimes: Mapping[str, Any], config_sha256: str,
) -> None:
    metadata = summary["metadata"]
    if metadata["mode"] != mode:
        raise ValueError("Study mode differs from the saved summary")
    saved = summary["multi_regime"]["regimes"]
    if set(saved) != set(regimes):
        raise ValueError("Study regimes differ from the saved summary")
    for name, window in regimes.items():
        for key in ("dev_dates", "holdout_dates"):
            if saved[name][key] != window[key]:
                raise ValueError(f"{name}: {key} differ from the saved summary")
    # Earlier published summaries predate the configuration digest.
    if metadata.get("config_sha256", config_sha256) != config_sha256:
        raise ValueError("Study configuration changed. Regenerate the complete summary first.")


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

    unique_dates = sorted(set(dates))
    jobs: list[tuple[str, str, str, str]] = []
    for day in unique_dates:
        for sym in symbols:
            jobs.append((day, perp_market, str(ds_cfg["perp_quotes"]), sym))
            jobs.append((day, perp_market, str(ds_cfg["perp_trades"]), sym))
            jobs.append((day, spot_market, str(ds_cfg["spot_trades"]), sym))

    def _handle_one(job: tuple[str, str, str, str]) -> dict[str, Any]:
        day, market, dataset, sym = job
        key = archive_key(market=market, frequency="daily", dataset=dataset, symbol=sym, date_value=day)
        dest = raw_root / key
        checksum_verified = False
        if skip_download:
            if not dest.is_file():
                raise FileNotFoundError(f"Missing cached archive (--skip-download set): {dest}")
        elif not dest.is_file():
            dest, checksum_verified = download_key_with_status(key, raw_root, verify_checksum=verify_cs)
        return {
            "date": day,
            "market": market,
            "dataset": dataset,
            "symbol": sym,
            "key": key,
            "bytes": int(dest.stat().st_size),
            "sha256": sha256_file(dest),
            "checksum_verified": checksum_verified,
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
        # True only when this run compared every archive with its published digest. Cached files are not rechecked.
        "checksums_verified": bool(records) and all(r["checksum_verified"] for r in records),
        "files": records,
    }


def _symbol_tick_lot(cfg: Mapping[str, Any], symbol: str) -> tuple[float, float]:
    inst = cfg["universe"].get("instruments", {}).get(symbol, {})
    return float(inst.get("tick_size", 0.1)), float(inst.get("lot_size", 0.001))


def _daily_cache_signature(
    cfg: Mapping[str, Any], *, symbol: str, day: str, raw_root: Path, archive_sha256: Mapping[str, str]
) -> str:
    """Digest every configured value and raw archive that determines one cached symbol-day."""
    universe, study_a, study_b = cfg["universe"], cfg["study_a_horizon_taker"], cfg["study_b_market_making"]
    archives: dict[str, str] = {}
    for sym in sorted({symbol, "BTCUSDT"} & set(universe["symbols"])):
        for market, dataset in (
            (universe["perp_market"], universe["datasets"]["perp_quotes"]),
            (universe["perp_market"], universe["datasets"]["perp_trades"]),
            (universe["spot_market"], universe["datasets"]["spot_trades"]),
        ):
            path = _archive_path(raw_root, str(market), str(dataset), sym, day)
            key = path.relative_to(raw_root).as_posix()
            archives[key] = archive_sha256.get(key) or sha256_file(path)
    payload = {
        "v": 1,
        "archives": archives,
        "tick_size": _symbol_tick_lot(cfg, symbol)[0],
        "decision_grid_ms": cfg["sampling"]["decision_grid_ms"],
        "max_quote_age_ms": cfg["sampling"]["max_quote_age_ms"],
        "horizons_ms": study_a["horizons_ms"],
        "latencies_ms": study_a["latencies_ms"],
        "primary_latency_ms": study_a["primary_latency_ms"],
        "exit_horizons_ms": [
            study_a["primary_horizon_ms"], study_b["alpha_horizon_ms"], study_a.get("online_rls", {}).get("horizon_ms")
        ],
        "cross_feed_delays_ms": cfg["study_c_cross_asset"]["cross_feed_delays_ms"],
        "primary_delay_ms": cfg["study_c_cross_asset"]["primary_delay_ms"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def build_or_load_daily_caches(
    cfg: Mapping[str, Any],
    *,
    dates: Sequence[str],
    raw_root: Path,
    processed_root: Path,
    recompute: bool = False,
    archive_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Single-pass daily ingestion into compact cached feature & multi-(L,H) target parquets.

    A cached day is reused only while its archives and sampling configuration are unchanged.
    """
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
    rls_h = int(cfg["study_a_horizon_taker"].get("online_rls", {}).get("horizon_ms", mm_alpha_h))
    delays_ms = [int(d) for d in cfg["study_c_cross_asset"]["cross_feed_delays_ms"]]
    primary_delay = int(cfg["study_c_cross_asset"]["primary_delay_ms"])
    secondary_delays = [d for d in delays_ms if d != primary_delay]

    raw_stats: dict[str, dict[str, int]] = {
        sym: {"quote_rows": 0, "perp_trade_rows": 0, "spot_trade_rows": 0, "feature_rows": 0, "stale_rows": 0}
        for sym in symbols
    }

    for day in sorted(set(dates)):
        signatures = {
            sym: _daily_cache_signature(
                cfg, symbol=sym, day=day, raw_root=raw_root, archive_sha256=archive_sha256 or {}
            )
            for sym in symbols
        }
        all_cached = all(
            (processed_root / f"{sym}_{day}_features.parquet").is_file()
            and (processed_root / f"{sym}_{day}_targets.parquet").is_file()
            and (processed_root / f"{sym}_{day}_meta.json").is_file()
            for sym in symbols
        )
        if all_cached and not recompute:
            metas = {
                sym: json.loads((processed_root / f"{sym}_{day}_meta.json").read_text(encoding="utf-8"))
                for sym in symbols
            }
            if all(metas[sym].get("cache_signature") == signatures[sym] for sym in symbols):
                for sym in symbols:
                    for key in raw_stats[sym]:
                        raw_stats[sym][key] += int(metas[sym][key])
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
                    if lat == primary_lat and hor in {primary_taker_h, mm_alpha_h, rls_h}:
                        target_cols[f"exit_ts_{tag}"] = tgt.exit_ts_ms.astype(np.int64)

            target_df = pl.DataFrame(target_cols)
            feat_df.write_parquet(processed_root / f"{sym}_{day}_features.parquet")
            target_df.write_parquet(processed_root / f"{sym}_{day}_targets.parquet")

            day_meta = {
                "cache_signature": signatures[sym],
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
                raw_stats[sym][key] += int(day_meta[key])

        print(f"[cache] Built features+targets for {day} ({len(symbols)} symbols) in {time.perf_counter() - t0:.1f}s", flush=True)

    return raw_stats


def _compute_regime_stats(
    processed_root: Path,
    symbols: Sequence[str],
    dates: Sequence[str],
) -> dict[str, Any]:
    """Compute per-symbol volume and realized volatility stats across a regime window."""
    by_symbol: dict[str, Any] = {}
    rv_pct_list: list[float] = []
    rv_60s_list: list[float] = []
    for sym in symbols:
        vol_totals = {"quote_rows": 0, "perp_trade_rows": 0, "spot_trade_rows": 0, "feature_rows": 0, "stale_rows": 0}
        daily_1m_rv: dict[str, float] = {}
        rv_60s_vals: list[NDArray[np.float64]] = []
        spread_vals: list[NDArray[np.float64]] = []
        for day in dates:
            meta = json.loads((processed_root / f"{sym}_{day}_meta.json").read_text(encoding="utf-8"))
            for key in vol_totals:
                vol_totals[key] += int(meta[key])
            df = pl.read_parquet(
                processed_root / f"{sym}_{day}_features.parquet",
                columns=["decision_time_ms", "mid", "spread_bps", "rv_60s_bps", "is_stale"],
            ).filter(~pl.col("is_stale"))
            rv_arr = np.asarray(df["rv_60s_bps"].cast(pl.Float64).to_numpy(), dtype=np.float64)
            sp_arr = np.asarray(df["spread_bps"].cast(pl.Float64).to_numpy(), dtype=np.float64)
            mid_arr = np.asarray(df["mid"].cast(pl.Float64).to_numpy(), dtype=np.float64)
            rv_60s_vals.append(rv_arr[np.isfinite(rv_arr)])
            spread_vals.append(sp_arr[np.isfinite(sp_arr)])
            # 1-minute subsampled realized daily volatility (%).
            stride = 60 if mid_arr.size >= 120 else max(1, mid_arr.size // 10)
            m_1m = mid_arr[::stride]
            if m_1m.size >= 2:
                r_1m = np.diff(m_1m) / np.where(m_1m[:-1] > 0.0, m_1m[:-1], 1.0)
                r_1m = r_1m[np.isfinite(r_1m)]
                daily_1m_rv[day] = float(math.sqrt(float(np.sum(r_1m * r_1m))) * 100.0)
            else:
                daily_1m_rv[day] = 0.0

        all_rv = np.concatenate(rv_60s_vals) if rv_60s_vals else np.empty(0, dtype=np.float64)
        all_sp = np.concatenate(spread_vals) if spread_vals else np.empty(0, dtype=np.float64)
        mean_1m_rv = float(np.mean(list(daily_1m_rv.values()))) if daily_1m_rv else 0.0
        mean_rv_60s = float(np.mean(all_rv)) if all_rv.size > 0 else 0.0
        rv_pct_list.append(mean_1m_rv)
        rv_60s_list.append(mean_rv_60s)
        by_symbol[sym] = {
            "raw_volume": vol_totals,
            "mean_daily_1m_rv_pct": mean_1m_rv,
            "daily_1m_rv_pct": daily_1m_rv,
            "mean_rv_60s_bps": mean_rv_60s,
            "median_rv_60s_bps": float(np.median(all_rv)) if all_rv.size > 0 else 0.0,
            "mean_spread_bps": float(np.mean(all_sp)) if all_sp.size > 0 else 0.0,
        }

    return {
        "by_symbol": by_symbol,
        "avg_daily_1m_rv_pct": float(np.mean(rv_pct_list)) if rv_pct_list else 0.0,
        "avg_rv_60s_bps": float(np.mean(rv_60s_list)) if rv_60s_list else 0.0,
    }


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
                probs = _predict_3class_probs(z_tr, y_cls[tr_mask], z_te)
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
    regime_tag: str = "",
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
    ridge_alpha = float(sa["ridge_alpha"])
    n_trials_total = max(1, len(symbols) * 2 * len(fee_grid) * len(thresholds))

    per_symbol: dict[str, Any] = {}
    all_bh_labels: list[str] = []
    all_bh_pvals: list[float] = []

    for sym in symbols:
        feat_df, tgt_df = _load_symbol_frames(processed_root, sym, all_dates)
        full_cols = _full_causal_feature_cols(sym)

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
        prefix = f"[study_a:{regime_tag}]" if regime_tag else "[study_a]"
        print(f"{prefix} Completed {sym} ({len(decay_holdout)}-cell decay + Ridge/HGB taker backtests)", flush=True)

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


def _rls_metrics_dict(m: RLSModelMetrics) -> dict[str, Any]:
    return asdict(m)


def run_study_a_online_rls(
    cfg: Mapping[str, Any],
    *,
    processed_root: Path,
    dev_dates: Sequence[str],
    holdout_dates: Sequence[str],
    regime_tag: str = "",
) -> dict[str, Any]:
    """Compare strictly causal delayed-release Online RLS vs daily-retrained Batch Ridge."""
    symbols: list[str] = list(cfg["universe"]["symbols"])
    sa = cfg["study_a_horizon_taker"]
    rls_cfg = sa.get("online_rls", {})
    horizon_ms = int(rls_cfg.get("horizon_ms", cfg["study_b_market_making"]["alpha_horizon_ms"]))
    latency_ms = int(rls_cfg.get("latency_ms", sa["primary_latency_ms"]))
    half_lives = tuple(float(h) for h in rls_cfg.get("half_lives_sec", [1800.0, 7200.0, 28800.0, 86400.0]))
    ridge_alpha = float(rls_cfg.get("ridge_alpha", 100.0))
    std_mode = cast(Literal["online", "warm_start", "none"], str(rls_cfg.get("standardize", "online")))
    clip_z = float(rls_cfg.get("clip_z", 10.0))
    purge_ms = int(sa["purge_gap_ms"])
    embargo_ms = int(sa["embargo_ms"])
    tag = f"L{latency_ms}_H{horizon_ms}"
    all_dates = list(dev_dates) + list(holdout_dates)

    per_symbol: dict[str, Any] = {}
    for sym in symbols:
        t0 = time.perf_counter()
        feat_df, tgt_df = _load_symbol_frames(processed_root, sym, all_dates)
        full_cols = _full_causal_feature_cols(sym)
        if f"mid_ret_{tag}" not in tgt_df.columns:
            continue

        d_ts_raw = np.asarray(feat_df["decision_time_ms"].to_numpy(), dtype=np.int64)
        valid_raw = np.asarray(tgt_df[f"valid_{tag}"].to_numpy(), dtype=np.bool_)
        if f"exit_ts_{tag}" in tgt_df.columns:
            ex_ts_raw = np.asarray(tgt_df[f"exit_ts_{tag}"].to_numpy(), dtype=np.int64)
        else:
            ex_ts_raw = np.where(valid_raw, d_ts_raw + latency_ms + horizon_ms, -1).astype(np.int64)
        y_raw = np.asarray(tgt_df[f"mid_ret_{tag}"].cast(pl.Float64).to_numpy(), dtype=np.float64)
        y_clean = np.where(valid_raw & np.isfinite(y_raw), y_raw, np.nan)

        rls_df = feat_df.with_columns(
            [
                pl.Series("mid_ret_bps", y_clean),
                pl.Series("exit_ts_ms", ex_ts_raw),
            ]
        ).filter(~pl.col("is_stale"))

        # 1) Strictly inside development window: select half-life via expanding daily walk-forward.
        dev_only_df = rls_df.filter(pl.col("source_date").is_in(list(dev_dates)))
        dev_date_list = [str(d) for d in dev_only_df["source_date"].to_list()]
        dev_ts = np.asarray(dev_only_df["decision_time_ms"].to_numpy(), dtype=np.int64)
        dev_ex = np.asarray(dev_only_df["exit_ts_ms"].to_numpy(), dtype=np.int64)
        # Ensure purge uses conservative positive exit_ts for invalid sentinel rows.
        dev_ex_purge = np.where(dev_ex >= dev_ts, dev_ex, dev_ts + latency_ms + horizon_ms)
        splitter = PurgedWalkForwardCV(purge_ms=purge_ms, embargo_ms=embargo_ms)
        dev_folds = splitter.split_by_dates(
            dev_date_list,
            timestamps_ms=dev_ts,
            label_end_ms=dev_ex_purge,
            min_train_days=2 if len(dev_dates) >= 4 else 1,
            val_days=0,
            test_days=1,
        )
        dev_summary: dict[str, Any] = {}
        dev_selected_hl = half_lives[-1]
        if dev_folds:
            dev_comp = compare_batch_vs_online_rls(
                dev_only_df,
                full_cols,
                dev_folds,
                target_col="mid_ret_bps",
                half_lives_sec=half_lives,
                ridge_alpha=ridge_alpha,
                standardize=std_mode,
                clip_z=clip_z,
            )
            if dev_comp.best_online_rls.half_life_seconds is not None:
                dev_selected_hl = float(dev_comp.best_online_rls.half_life_seconds)
            dev_summary = {
                "batch_ridge": _rls_metrics_dict(dev_comp.batch_ridge),
                "online_rls": [_rls_metrics_dict(m) for m in dev_comp.online_rls],
                "best_online_rls": _rls_metrics_dict(dev_comp.best_online_rls),
                "dev_selected_half_life_sec": dev_selected_hl,
            }

        # 2) Untouched terminal holdout: daily expanding folds (dev + prior holdout days -> day h_i).
        all_date_arr = np.asarray(rls_df["source_date"].to_numpy(), dtype=object)
        all_d_ts = np.asarray(rls_df["decision_time_ms"].to_numpy(), dtype=np.int64)
        all_ex_ts = np.asarray(rls_df["exit_ts_ms"].to_numpy(), dtype=np.int64)
        all_ex_purge = np.where(all_ex_ts >= all_d_ts, all_ex_ts, all_d_ts + latency_ms + horizon_ms)

        ho_folds: list[CVFold] = []
        for ho_idx, ho_day in enumerate(holdout_dates):
            tr_days = list(dev_dates) + list(holdout_dates[:ho_idx])
            te_idx = np.flatnonzero(all_date_arr == ho_day)
            if te_idx.size == 0:
                continue
            test_start_ts = int(np.min(all_d_ts[te_idx]))
            tr_raw = np.flatnonzero(np.isin(all_date_arr, tr_days))
            tr_ok = (all_d_ts[tr_raw] < test_start_ts - purge_ms - embargo_ms) & (
                all_ex_purge[tr_raw] < test_start_ts - embargo_ms
            )
            tr_idx = tr_raw[tr_ok]
            if tr_idx.size < 20:
                continue
            ho_folds.append(
                CVFold(
                    fold=ho_idx,
                    train_idx=tr_idx,
                    val_idx=np.empty(0, dtype=np.int64),
                    test_idx=te_idx,
                    train_purged=int(tr_raw.size - tr_idx.size),
                    val_purged=0,
                    train_dates=tuple(tr_days),
                    val_dates=(),
                    test_dates=(ho_day,),
                )
            )

        ho_comp = compare_batch_vs_online_rls(
            rls_df,
            full_cols,
            ho_folds,
            target_col="mid_ret_bps",
            half_lives_sec=half_lives,
            ridge_alpha=ridge_alpha,
            standardize=std_mode,
            clip_z=clip_z,
        )
        selected_ho_metric = next(
            (m for m in ho_comp.online_rls if m.half_life_seconds is not None and abs(m.half_life_seconds - dev_selected_hl) < 1e-6),
            ho_comp.best_online_rls,
        )
        selected_name = selected_ho_metric.model_name
        per_symbol[sym] = {
            "dev_walk_forward": dev_summary,
            "dev_selected_half_life_sec": dev_selected_hl,
            "holdout": {
                "batch_ridge": _rls_metrics_dict(ho_comp.batch_ridge),
                "online_rls": [_rls_metrics_dict(m) for m in ho_comp.online_rls],
                "best_online_rls": _rls_metrics_dict(ho_comp.best_online_rls),
                "dev_selected_online_rls": _rls_metrics_dict(selected_ho_metric),
                "intraday_hourly_mse_diff_selected": {
                    str(hr): float(val) for hr, val in ho_comp.intraday_hourly_mse_diff.get(selected_name, {}).items()
                },
                "intraday_hourly_ic_batch": {
                    str(hr): float(val) for hr, val in ho_comp.intraday_hourly_ic.get("batch_ridge", {}).items()
                },
                "intraday_hourly_ic_selected": {
                    str(hr): float(val) for hr, val in ho_comp.intraday_hourly_ic.get(selected_name, {}).items()
                },
            },
        }
        hac_t = selected_ho_metric.mse_improvement_hac.t_stat if selected_ho_metric.mse_improvement_hac else 0.0
        prefix = f"[online_rls:{regime_tag}]" if regime_tag else "[online_rls]"
        print(
            f"{prefix} {sym} ({time.perf_counter() - t0:.1f}s): "
            f"Batch R2={100*ho_comp.batch_ridge.oos_r2:.2f}% -> "
            f"RLS(hl={int(dev_selected_hl)}s) R2={100*selected_ho_metric.oos_r2:.2f}% "
            f"(dMSE={selected_ho_metric.mse_improvement_pct:+.3f}%, HAC t={hac_t:+.2f})",
            flush=True,
        )

    return {
        "horizon_ms": horizon_ms,
        "latency_ms": latency_ms,
        "half_lives_sec": [float(h) for h in half_lives],
        "ridge_alpha": ridge_alpha,
        "standardize": std_mode,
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


def _portfolio_hourly_paired_stats(
    res_a: PortfolioMMResult,
    res_b: PortfolioMMResult,
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired hourly portfolio PnL delta statistics (mode A minus mode B)."""
    n_hours = min(len(res_a.portfolio_hourly_pnl), len(res_b.portfolio_hourly_pnl))
    if n_hours < 4:
        total_delta = (
            float(sum(res_a.portfolio_hourly_pnl[:n_hours]) - sum(res_b.portfolio_hourly_pnl[:n_hours]))
            if n_hours > 0
            else 0.0
        )
        return {
            "n_hours": n_hours,
            "total_delta_usd": total_delta,
            "mean_hourly_delta_usd": total_delta / n_hours if n_hours > 0 else 0.0,
            "hac": None,
            "bootstrap": None,
        }
    deltas = np.asarray(
        [res_a.portfolio_hourly_pnl[i] - res_b.portfolio_hourly_pnl[i] for i in range(n_hours)],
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
        "total_delta_usd": float(np.sum(deltas)),
        "mean_hourly_delta_usd": float(np.mean(deltas)),
        "hac": asdict(hac),
        "bootstrap": asdict(boot),
    }


def run_study_b(
    cfg: Mapping[str, Any],
    *,
    raw_root: Path,
    processed_root: Path,
    dev_dates: Sequence[str],
    holdout_dates: Sequence[str],
    include_dev_wf: bool = True,
    include_stress_latencies: bool = True,
    regime_tag: str = "",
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
    latency_stress_list = [int(x) for x in sb["latency_stress_ms"]] if include_stress_latencies else [primary_lat]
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
    skew_weights = [float(w) for w in sb["alpha_skew_weights"]]
    # Multiples of the alpha's standard deviation on the calibration day, so the bps threshold adapts to each symbol.
    threshold_mults = [float(m) for m in sb["alpha_cancel_threshold_std_mults"]]
    mm_trials_per_symbol = len(skew_weights) * len(threshold_mults)

    for sym in symbols:
        t_sym = time.perf_counter()
        tick_size, lot_size = _symbol_tick_lot(cfg, sym)
        feat_df, tgt_df = _load_symbol_frames(processed_root, sym, all_dates)
        full_cols = _full_causal_feature_cols(sym)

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
        for weight in skew_weights:
            for mult in threshold_mults:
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

        ho_signals_full = _train_causal_alpha_for_dates(
            feat_df, tgt_df, full_cols, train_dates=dev_dates, eval_dates=holdout_dates, alpha_tag=alpha_tag
        )
        ho_signals_perp = _train_causal_alpha_for_dates(
            feat_df, tgt_df, BASE_FEATURE_COLS, train_dates=dev_dates, eval_dates=holdout_dates, alpha_tag=alpha_tag
        )

        dev_sessions: dict[str, list[MarketMakerResult]] = {
            "naive_mm": [],
            "inventory_mm": [],
            "alpha_skew_mm": [],
        }
        if include_dev_wf:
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

        combined_paired: dict[str, Any] = {}
        if dev_sessions["naive_mm"]:
            comb_naive = aggregate_market_maker_sessions(
                dev_sessions["naive_mm"] + ho_sessions_by_lat[primary_lat]["naive_mm"]
            )
            comb_inv = aggregate_market_maker_sessions(
                dev_sessions["inventory_mm"] + ho_sessions_by_lat[primary_lat]["inventory_mm"]
            )
            comb_alpha = aggregate_market_maker_sessions(
                dev_sessions["alpha_skew_mm"] + ho_sessions_by_lat[primary_lat]["alpha_skew_mm"]
            )
            combined_paired = {
                "alpha_vs_naive": _hourly_paired_stats(
                    comb_alpha, comb_naive, bootstrap_samples=boot_samples, seed=seed + 10
                ),
                "alpha_vs_inventory": _hourly_paired_stats(
                    comb_alpha, comb_inv, bootstrap_samples=boot_samples, seed=seed + 11
                ),
            }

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
            "combined_oos_paired_inference": combined_paired,
        }
        prefix = f"[study_b:{regime_tag}]" if regime_tag else "[study_b]"
        print(
            f"{prefix} Completed {sym} in {time.perf_counter() - t_sym:.1f}s "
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


def _run_b2_day_worker(task: dict[str, Any]) -> tuple[str, str, MMLatencyParetoSweepResult, int, float]:
    """Top-level picklable worker executing one (symbol, holdout_day) Study B2 sweep."""
    sym: str = task["symbol"]
    day: str = task["day"]
    q_path = Path(task["q_path"])
    t_path = Path(task["t_path"])
    weights: EventDrivenAlphaWeights = task["weights"]
    sig_1hz: AlphaSignalStream = task["sig_1hz"]
    base_cfg: MarketMakerConfig = task["base_cfg"]
    latencies_ms: tuple[int, ...] = task["latencies_ms"]
    passive_offsets: tuple[int, ...] = task["passive_offsets"]
    vol_spreads: tuple[float, ...] = task["vol_spreads"]
    queue_preserves: tuple[float, ...] = task["queue_preserves"]
    fee_tiers: tuple[float, ...] = task["fee_tiers"]
    pareto_latency_ms: int = task["pareto_latency_ms"]
    markout_horizon_ms: int = task["markout_horizon_ms"]

    t0 = time.perf_counter()
    raw_day = RawTickStream.from_streams(read_book_ticker(q_path), read_agg_trades(t_path))
    sig_ev = predict_event_driven_alpha(raw_day, weights)
    n_sig = int(len(sig_ev.signal_ts_ms))
    sig_std = float(np.std(sig_ev.alpha_bps)) if n_sig > 1 else 0.0
    sweep = run_mm_latency_pareto_sweep(
        raw_day,
        base_config=base_cfg,
        signals_1hz=sig_1hz,
        signals_event=sig_ev,
        latencies_ms=latencies_ms,
        passive_offset_grid=passive_offsets,
        vol_spread_grid=vol_spreads,
        queue_preserve_grid=queue_preserves,
        maker_fee_tiers_bps=fee_tiers,
        pareto_latency_ms=pareto_latency_ms,
        markout_horizon_ms=markout_horizon_ms,
    )
    print(f"[study_b2] Finished {sym} {day} ({n_sig:,d} event signals) in {time.perf_counter() - t0:.1f}s", flush=True)
    return sym, day, sweep, n_sig, sig_std


def run_study_b2_mm_frontier(
    cfg: Mapping[str, Any],
    *,
    raw_root: Path,
    processed_root: Path,
    dev_dates: Sequence[str],
    holdout_dates: Sequence[str],
    workers: int = 1,
) -> dict[str, Any] | None:
    """Study B2: Event-driven alpha, queue-preserving hysteresis, latency frontier, & Pareto sweep."""
    b2_cfg = cfg.get("study_b2_mm_frontier")
    if not isinstance(b2_cfg, Mapping) or not b2_cfg.get("enabled", True):
        return None

    t_all = time.perf_counter()
    perp_market = str(cfg["universe"]["perp_market"])
    ds_cfg = cfg["universe"]["datasets"]
    sb = cfg["study_b_market_making"]

    symbols = [str(s) for s in b2_cfg.get("symbols", cfg["universe"]["symbols"]) if str(s) in cfg["universe"]["symbols"]]
    alpha_h = int(b2_cfg.get("alpha_horizon_ms", sb["alpha_horizon_ms"]))
    alpha_lat = int(b2_cfg.get("alpha_latency_ms", sb["order_latency_ms"]))
    ev_min_ms = int(b2_cfg.get("event_min_interval_ms", 50))
    latencies_ms = tuple(int(x) for x in b2_cfg.get("latencies_ms", [0, 1, 2, 5, 10, 25, 100]))
    pareto_lat = int(b2_cfg.get("pareto_latency_ms", sb["order_latency_ms"]))
    passive_offsets = tuple(int(x) for x in b2_cfg.get("passive_offset_grid", [0, 1, 2]))
    vol_spreads = tuple(float(x) for x in b2_cfg.get("vol_spread_grid", [0.0, 0.25, 0.5]))
    queue_preserves = tuple(float(x) for x in b2_cfg.get("queue_preserve_grid", [0.0, 0.35, 0.7]))
    fee_tiers = tuple(float(x) for x in b2_cfg.get("maker_fee_tiers_bps", [-0.2, 0.0]))
    markout_h = int(b2_cfg.get("markout_horizon_ms", 1000))
    inv_skew_bps = float(b2_cfg.get("inventory_skew_bps", 0.15))
    alpha_skew_w = float(b2_cfg.get("alpha_skew_weight", 0.5))
    qpf_default = float(b2_cfg.get("queue_preserve_fraction", 0.35))
    hyst_mult = float(b2_cfg.get("hysteresis_override_mult", 1.5))

    quote_notional = float(sb["quote_notional_usd"])
    max_inv_notional = float(sb["max_inventory_notional_usd"])
    q_scale = float(sb["queue_position_scale"])
    cxl_ahead = float(sb["cancel_ahead_fraction"])
    alpha_tag = f"L{int(sb['order_latency_ms'])}_H{int(sb['alpha_horizon_ms'])}"
    all_dates = list(dev_dates) + list(holdout_dates)

    # Fit strictly OOS event-driven weights & dev-calibrate thresholds per symbol.
    sym_meta: dict[str, dict[str, Any]] = {}
    tasks: list[dict[str, Any]] = []

    for sym in symbols:
        tick_size, lot_size = _symbol_tick_lot(cfg, sym)
        feat_df, tgt_df = _load_symbol_frames(processed_root, sym, all_dates)
        full_cols = _full_causal_feature_cols(sym)
        ho_signals_1hz = _train_causal_alpha_for_dates(
            feat_df, tgt_df, full_cols, train_dates=dev_dates, eval_dates=holdout_dates, alpha_tag=alpha_tag
        )

        # Dev-only calibration on dev[-1] using event weights fitted strictly on prior dev days.
        cal_day = dev_dates[-1]
        cal_train_days = list(dev_dates[-3:-1]) if len(dev_dates) >= 3 else list(dev_dates[:-1] or dev_dates)
        cal_train_streams = [
            RawTickStream.from_streams(
                read_book_ticker(_archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, d)),
                read_agg_trades(_archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, d)),
            )
            for d in cal_train_days
        ]
        cal_weights = fit_event_driven_alpha_weights(
            cal_train_streams,
            horizon_ms=alpha_h,
            latency_ms=alpha_lat,
            min_interval_ms=ev_min_ms,
            purge_tail_ms=60_000,
        )
        del cal_train_streams
        gc.collect()

        cal_raw = RawTickStream.from_streams(
            read_book_ticker(_archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, cal_day)),
            read_agg_trades(_archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, cal_day)),
        )
        cal_sig_ev = predict_event_driven_alpha(cal_raw, cal_weights)
        ev_std = max(0.05, float(np.std(cal_sig_ev.alpha_bps))) if len(cal_sig_ev.alpha_bps) > 1 else 0.25
        prep_cal = prepare_tick_stream(cal_raw, cal_sig_ev)

        inv_cal = simulate_market_maker(
            prep_cal,
            MarketMakerConfig(
                strategy="inventory_mm",
                quote_notional=quote_notional,
                max_inventory_notional=max_inv_notional,
                tick_size=tick_size,
                lot_size=lot_size,
                maker_fee_bps=0.0,
                order_latency_ms=pareto_lat,
                cancel_latency_ms=pareto_lat,
                queue_position_scale=q_scale,
                cancel_ahead_fraction=cxl_ahead,
                inventory_skew_bps=inv_skew_bps,
                markout_horizons_ms=(markout_h,),
                initial_capital=max(50_000.0, max_inv_notional * 2.0),
            ),
            cal_sig_ev,
        )
        min_fills_guard = max(5, int(0.15 * inv_cal.fills_total))
        best_thr = round(1.25 * ev_std, 4)
        best_hyst = round(best_thr * hyst_mult, 4)
        best_score = -math.inf
        for mult in (0.75, 1.25, 1.75):
            thr = round(float(mult * ev_std), 4)
            hyst_ov = round(float(thr * hyst_mult), 4)
            cand = simulate_market_maker(
                prep_cal,
                MarketMakerConfig(
                    strategy="queue_preserve_mm",
                    quote_notional=quote_notional,
                    max_inventory_notional=max_inv_notional,
                    tick_size=tick_size,
                    lot_size=lot_size,
                    maker_fee_bps=0.0,
                    order_latency_ms=pareto_lat,
                    cancel_latency_ms=pareto_lat,
                    queue_position_scale=q_scale,
                    cancel_ahead_fraction=cxl_ahead,
                    inventory_skew_bps=inv_skew_bps,
                    alpha_skew_weight=alpha_skew_w,
                    alpha_cancel_threshold_bps=thr,
                    queue_preserve_fraction=qpf_default,
                    hysteresis_override_bps=hyst_ov,
                    markout_horizons_ms=(markout_h,),
                    initial_capital=max(50_000.0, max_inv_notional * 2.0),
                ),
                cal_sig_ev,
            )
            if cand.fills_total < min_fills_guard:
                continue
            sc = float(cand.realized_spread_bps.get(markout_h, -999.0))
            if sc > best_score:
                best_score = sc
                best_thr = thr
                best_hyst = hyst_ov

        del cal_raw, prep_cal, cal_sig_ev
        gc.collect()

        # Refit frozen holdout event-driven alpha strictly on trailing dev days (zero holdout leakage).
        ho_train_days = list(dev_dates[-3:]) if len(dev_dates) >= 3 else list(dev_dates)
        ho_train_streams = [
            RawTickStream.from_streams(
                read_book_ticker(_archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, d)),
                read_agg_trades(_archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, d)),
            )
            for d in ho_train_days
        ]
        ho_weights = fit_event_driven_alpha_weights(
            ho_train_streams,
            horizon_ms=alpha_h,
            latency_ms=alpha_lat,
            min_interval_ms=ev_min_ms,
            purge_tail_ms=60_000,
        )
        del ho_train_streams
        gc.collect()

        base_cfg = MarketMakerConfig(
            strategy="queue_preserve_mm",
            quote_notional=quote_notional,
            max_inventory_notional=max_inv_notional,
            tick_size=tick_size,
            lot_size=lot_size,
            maker_fee_bps=0.0,
            order_latency_ms=pareto_lat,
            cancel_latency_ms=pareto_lat,
            queue_position_scale=q_scale,
            cancel_ahead_fraction=cxl_ahead,
            inventory_skew_bps=inv_skew_bps,
            alpha_skew_weight=alpha_skew_w,
            alpha_cancel_threshold_bps=best_thr,
            queue_preserve_fraction=qpf_default,
            hysteresis_override_bps=best_hyst,
            markout_horizons_ms=(markout_h,),
            initial_capital=max(50_000.0, max_inv_notional * 2.0),
        )
        sym_meta[sym] = {
            "train_dates": ho_train_days,
            "dev_calibrated_params": {
                "inventory_skew_bps": inv_skew_bps,
                "alpha_skew_weight": alpha_skew_w,
                "alpha_cancel_threshold_bps": best_thr,
                "hysteresis_override_bps": best_hyst,
                "queue_preserve_fraction": qpf_default,
                "dev_event_alpha_std_bps": ev_std,
            },
            "event_alpha_weights": ho_weights.to_dict(),
        }
        for day in holdout_dates:
            tasks.append(
                {
                    "symbol": sym,
                    "day": day,
                    "q_path": str(_archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, day)),
                    "t_path": str(_archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, day)),
                    "weights": ho_weights,
                    "sig_1hz": ho_signals_1hz[day],
                    "base_cfg": base_cfg,
                    "latencies_ms": latencies_ms,
                    "passive_offsets": passive_offsets,
                    "vol_spreads": vol_spreads,
                    "queue_preserves": queue_preserves,
                    "fee_tiers": fee_tiers,
                    "pareto_latency_ms": pareto_lat,
                    "markout_horizon_ms": markout_h,
                }
            )

    sweeps_by_sym: dict[str, list[tuple[str, MMLatencyParetoSweepResult, int, float]]] = {s: [] for s in symbols}
    use_workers = min(max(1, workers), len(tasks))
    if use_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=use_workers) as pool:
            for sym, day, sweep, n_sig, sig_std in pool.map(_run_b2_day_worker, tasks):
                sweeps_by_sym[sym].append((day, sweep, n_sig, sig_std))
    else:
        for task in tasks:
            sym, day, sweep, n_sig, sig_std = _run_b2_day_worker(task)
            sweeps_by_sym[sym].append((day, sweep, n_sig, sig_std))

    per_symbol: dict[str, Any] = {}
    for sym in symbols:
        entries = sorted(sweeps_by_sym[sym], key=lambda item: item[0])
        agg = aggregate_mm_latency_pareto_sweeps([item[1] for item in entries])
        total_sigs = sum(item[2] for item in entries)
        mean_std = float(np.mean([item[3] for item in entries])) if entries else 0.0
        per_symbol[sym] = {
            **sym_meta[sym],
            "holdout_event_signal_count": total_sigs,
            "holdout_event_alpha_std_bps": mean_std,
            "holdout_sweep": agg.to_dict(),
        }

    print(f"[study_b2] Completed {len(symbols)} symbols x {len(holdout_dates)} holdout days in {time.perf_counter() - t_all:.1f}s", flush=True)
    return {
        "symbols_evaluated": symbols,
        "holdout_dates": list(holdout_dates),
        "latencies_ms": list(latencies_ms),
        "pareto_latency_ms": pareto_lat,
        "passive_offset_grid": list(passive_offsets),
        "vol_spread_grid": list(vol_spreads),
        "queue_preserve_grid": list(queue_preserves),
        "maker_fee_tiers_bps": list(fee_tiers),
        "markout_horizon_ms": markout_h,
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
    regime_tag: str = "",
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
        prefix = f"[study_c:{regime_tag}]" if regime_tag else "[study_c]"
        print(
            f"{prefix} Completed {sym}: Perp IC={ablation_metrics['perp_only']['spearman_ic']:.4f} -> "
            f"Full IC={ablation_metrics[full_key]['spearman_ic']:.4f} "
            f"(dR2={1e4 * per_symbol[sym]['delta_oos_r2_full_vs_perp']:+.1f} bps)",
            flush=True,
        )

    return {
        "horizon_ms": alpha_h,
        "execution_latency_ms": primary_lat,
        "cross_feed_delays_ms": delays,
        "primary_delay_ms": primary_delay,
        "symbols": per_symbol,
    }


def run_study_d_real_l2(
    cfg: Mapping[str, Any],
    *,
    root: Path,
    raw_root: Path,
    skip_download: bool = False,
    recompute: bool = False,
    fast: bool = False,
) -> dict[str, Any] | None:
    """Study D: Real multi-level exchange L2 replay through C++17 engine & depth-band OOS study."""
    sd = cfg.get("study_d_real_l2")
    if not isinstance(sd, Mapping) or not sd.get("enabled", True):
        return None
    t0 = time.perf_counter()
    processed_l2 = _resolve_path(str(sd.get("processed_dir", "data/processed/l2")), root)
    max_events = int(sd["fast_max_events_per_archive"]) if fast and sd.get("fast_max_events_per_archive") else None
    l2_cfg = L2StudyConfig(
        source_id=str(sd.get("source_id", "bybit")),
        symbols=tuple(str(s) for s in sd.get("symbols", ["BTCUSDT", "ETHUSDT"])),
        session_dates=tuple(str(d) for d in sd.get("session_dates", ["2024-03-25", "2024-03-26"])),
        horizons_ms=tuple(int(h) for h in sd.get("horizons_ms", [100, 500, 1000, 5000])),
        latency_ms=int(sd.get("latency_ms", 25)),
        grid_ms=int(sd.get("grid_ms", 1000)),
        include_hgb=bool(sd.get("include_hgb", True)),
        max_events_per_archive=max_events,
    )
    res = run_real_l2_study(
        l2_cfg,
        raw_root=raw_root,
        processed_root=processed_l2,
        download_missing=not skip_download,
        recompute=recompute,
        require_cpp=True,
    )
    tel = res.pooled_summary["telemetry"]
    print(
        f"[study_d] Completed real L2 study ({l2_cfg.source_id}) in {time.perf_counter() - t0:.1f}s: "
        f"{tel['total_atomic_events']:,d} events, {tel['total_level_updates']:,d} lvl updates, "
        f"{tel['cpp_levels_per_sec'] / 1e6:.2f}M lvl/s, parity={tel['all_parity_passed']}",
        flush=True,
    )
    return res.to_dict()


def _run_study_e_day_worker(task: dict[str, Any]) -> tuple[str, dict[str, PortfolioMMResult]]:
    """Top-level picklable worker executing synchronized 3-asset portfolio MM for one holdout day."""
    day: str = task["day"]
    q_paths: dict[str, str] = task["q_paths"]
    t_paths: dict[str, str] = task["t_paths"]
    signals: dict[str, AlphaSignalStream | None] = task["signals"]
    port_cfg: PortfolioMMConfig = task["port_cfg"]
    modes: tuple[str, ...] = task["modes"]

    t0 = time.perf_counter()
    streams: dict[str, RawTickStream] = {}
    for sym in q_paths:
        streams[sym] = RawTickStream.from_streams(
            read_book_ticker(Path(q_paths[sym])),
            read_agg_trades(Path(t_paths[sym])),
        )
    res = compare_portfolio_mm_modes(streams, signals, base_config=port_cfg, modes=modes)
    print(f"[study_e] Completed synchronized portfolio MM for {day} in {time.perf_counter() - t0:.1f}s", flush=True)
    return day, res


def _downsample_portfolio_series(res: PortfolioMMResult, max_points: int = 144) -> dict[str, list[float]]:
    """Downsample stitched portfolio equity & net beta-delta curves compactly for reproducible plotting."""
    ts = res.sampled_ts_ms
    eq = res.sampled_equity_usd
    delta = res.sampled_net_beta_delta_usd
    gross = res.sampled_gross_inventory_usd
    n = len(ts)
    if n == 0:
        return {"elapsed_hours": [], "equity_usd": [], "drawdown_usd": [], "net_beta_delta_usd": [], "gross_inventory_usd": []}
    step = max(1, n // max_points)
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    t0 = ts[0]
    eq_arr = np.asarray(eq, dtype=np.float64)
    running_peak = np.maximum.accumulate(eq_arr)
    dd_arr = running_peak - eq_arr
    return {
        "elapsed_hours": [round((ts[i] - t0) / 3_600_000.0, 3) for i in idxs],
        "equity_usd": [round(float(eq[i]), 2) for i in idxs],
        "drawdown_usd": [round(float(dd_arr[i]), 2) for i in idxs],
        "net_beta_delta_usd": [round(float(delta[i]), 2) for i in idxs],
        "gross_inventory_usd": [round(float(gross[i]), 2) for i in idxs],
    }


def run_study_e_portfolio_mm(
    cfg: Mapping[str, Any],
    *,
    raw_root: Path,
    processed_root: Path,
    dev_dates: Sequence[str],
    holdout_dates: Sequence[str],
    study_b_result: Mapping[str, Any] | None = None,
    workers: int = 1,
    regime_tag: str = "",
) -> dict[str, Any] | None:
    """Study E: Synchronized multi-asset beta-neutral portfolio MM & BTC-perp delta hedging."""
    se = cfg.get("study_e_portfolio_mm")
    if not isinstance(se, Mapping) or not se.get("enabled", True):
        return None

    t0 = time.perf_counter()
    symbols = [str(s) for s in se.get("symbols", cfg["universe"]["symbols"]) if str(s) in cfg["universe"]["symbols"]]
    hedge_symbol = str(se.get("hedge_symbol", "BTCUSDT"))
    if hedge_symbol not in symbols or len(symbols) < 2:
        return None

    perp_market = str(cfg["universe"]["perp_market"])
    ds_cfg = cfg["universe"]["datasets"]
    sb = cfg["study_b_market_making"]
    inf = cfg["inference"]
    boot_samples = int(inf["bootstrap_samples"])
    seed = int(inf["random_seed"])
    modes = tuple(str(m) for m in se.get("modes", ["isolated_mm", "portfolio_beta_skew_mm", "portfolio_btc_hedge_mm"]))
    alpha_tag = f"L{int(sb['order_latency_ms'])}_H{int(sb['alpha_horizon_ms'])}"
    all_dates = list(dev_dates) + list(holdout_dates)

    # 1. Estimate strictly causal OLS betas on dev_dates from cached 1s non-stale quotes (< holdout_start_ts).
    ho_start_ts: int | None = None
    for sym in symbols:
        df_ho0 = pl.read_parquet(processed_root / f"{sym}_{holdout_dates[0]}_features.parquet", columns=["decision_time_ms"])
        if df_ho0.height > 0:
            first_ts = int(df_ho0["decision_time_ms"][0])
            ho_start_ts = first_ts if ho_start_ts is None else min(ho_start_ts, first_ts)

    dev_beta_sessions: list[dict[str, RawTickStream]] = []
    for day in dev_dates:
        sess: dict[str, RawTickStream] = {}
        for sym in symbols:
            df_d = pl.read_parquet(
                processed_root / f"{sym}_{day}_features.parquet",
                columns=["decision_time_ms", "bid", "ask", "bid_qty", "ask_qty", "is_stale"],
            ).filter(~pl.col("is_stale"))
            sess[sym] = RawTickStream(
                quote_ts_ms=np.asarray(df_d["decision_time_ms"].to_numpy(), dtype=np.int64),
                bid=np.asarray(df_d["bid"].cast(pl.Float64).to_numpy(), dtype=np.float64),
                ask=np.asarray(df_d["ask"].cast(pl.Float64).to_numpy(), dtype=np.float64),
                bid_qty=np.asarray(df_d["bid_qty"].cast(pl.Float64).to_numpy(), dtype=np.float64),
                ask_qty=np.asarray(df_d["ask_qty"].cast(pl.Float64).to_numpy(), dtype=np.float64),
                trade_ts_ms=np.empty(0, dtype=np.int64),
                trade_price=np.empty(0, dtype=np.float64),
                trade_qty=np.empty(0, dtype=np.float64),
                trade_is_sell=np.empty(0, dtype=np.bool_),
            )
        dev_beta_sessions.append(sess)

    beta_interval_ms = int(se.get("beta_return_interval_ms", 60_000))
    # For short synthetic tests (< 10 minutes per day), adapt interval if needed.
    first_h = dev_beta_sessions[0][hedge_symbol]
    span_ms = int(first_h.quote_ts_ms[-1] - first_h.quote_ts_ms[0]) if len(first_h.quote_ts_ms) >= 2 else 0
    if span_ms > 0 and span_ms < beta_interval_ms * 10:
        beta_interval_ms = max(1000, span_ms // 20)
    beta_est = estimate_causal_betas(
        dev_beta_sessions,
        hedge_symbol=hedge_symbol,
        return_interval_ms=beta_interval_ms,
        cutoff_ts_ms=ho_start_ts,
    )

    # 2. Build frozen holdout alpha streams + per-asset dev-calibrated alpha_skew_mm configs.
    ho_signals_by_day: dict[str, dict[str, AlphaSignalStream | None]] = {d: {} for d in holdout_dates}
    asset_configs: dict[str, MarketMakerConfig] = {}
    tick_sizes: dict[str, float] = {}
    lot_sizes: dict[str, float] = {}
    order_lat = int(se.get("order_latency_ms", sb["order_latency_ms"]))
    cancel_lat = int(se.get("cancel_latency_ms", sb["cancel_latency_ms"]))
    maker_fee = float(se.get("maker_fee_bps", 0.0))
    quote_notional = float(se.get("quote_notional_usd", sb["quote_notional_usd"]))
    max_inv = float(se.get("max_inventory_notional_usd", sb["max_inventory_notional_usd"]))
    q_scale = float(sb["queue_position_scale"])
    cxl_ahead = float(sb["cancel_ahead_fraction"])
    markout_horizons = tuple(int(h) for h in sb["markout_horizons_ms"])

    for sym in symbols:
        tk, lt = _symbol_tick_lot(cfg, sym)
        tick_sizes[sym] = tk
        lot_sizes[sym] = lt
        feat_df, tgt_df = _load_symbol_frames(processed_root, sym, all_dates)
        full_cols = _full_causal_feature_cols(sym)
        sym_sigs = _train_causal_alpha_for_dates(
            feat_df, tgt_df, full_cols, train_dates=dev_dates, eval_dates=holdout_dates, alpha_tag=alpha_tag
        )
        for day in holdout_dates:
            ho_signals_by_day[day][sym] = sym_sigs[day]

        b_params = (
            study_b_result["symbols"][sym]["dev_calibrated_params"]
            if study_b_result is not None and sym in study_b_result.get("symbols", {})
            else {"alpha_skew_weight": 1.0, "alpha_cancel_threshold_bps": 0.5}
        )
        asset_configs[sym] = MarketMakerConfig(
            strategy="alpha_skew_mm",
            quote_notional=quote_notional,
            max_inventory_notional=max_inv,
            tick_size=tk,
            lot_size=lt,
            maker_fee_bps=maker_fee,
            order_latency_ms=order_lat,
            cancel_latency_ms=cancel_lat,
            queue_position_scale=q_scale,
            cancel_ahead_fraction=cxl_ahead,
            alpha_skew_weight=float(b_params["alpha_skew_weight"]),
            alpha_cancel_threshold_bps=float(b_params["alpha_cancel_threshold_bps"]),
            markout_horizons_ms=markout_horizons,
            initial_capital=max(50_000.0, max_inv * 2.0),
        )

    port_cfg = PortfolioMMConfig(
        hedge_symbol=hedge_symbol,
        base_config=asset_configs[hedge_symbol],
        asset_configs=asset_configs,
        asset_tick_sizes=tick_sizes,
        asset_lot_sizes=lot_sizes,
        betas=beta_est.betas,
        local_inv_weight=float(se.get("local_inv_weight", 0.5)),
        portfolio_delta_weight=float(se.get("portfolio_delta_weight", 0.5)),
        max_portfolio_beta_delta_usd=float(se.get("max_portfolio_beta_delta_usd", 35_000.0)),
        hedge_trigger_usd=float(se.get("hedge_trigger_usd", 35_000.0)),
        hedge_target_usd=float(se.get("hedge_target_usd", 15_000.0)),
        hedge_cooldown_ms=int(se.get("hedge_cooldown_ms", 15_000)),
        hedge_taker_fee_bps=float(se.get("hedge_taker_fee_bps", 2.0)),
        initial_capital=float(se.get("initial_capital_usd", 150_000.0)),
        equity_sample_interval_ms=int(se.get("equity_sample_interval_ms", 60_000)),
    )

    tasks: list[dict[str, Any]] = []
    for day in holdout_dates:
        tasks.append(
            {
                "day": day,
                "q_paths": {
                    sym: str(_archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, day))
                    for sym in symbols
                },
                "t_paths": {
                    sym: str(_archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, day))
                    for sym in symbols
                },
                "signals": ho_signals_by_day[day],
                "port_cfg": port_cfg,
                "modes": modes,
            }
        )

    day_outputs: list[tuple[str, dict[str, PortfolioMMResult]]] = []
    use_workers = min(max(1, workers), len(tasks))
    if use_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=use_workers) as pool:
            day_outputs = list(pool.map(_run_study_e_day_worker, tasks))
    else:
        for task in tasks:
            day_outputs.append(_run_study_e_day_worker(task))

    day_outputs.sort(key=lambda item: item[0])
    agg_by_mode: dict[str, PortfolioMMResult] = {}
    iso_sessions = [item[1]["isolated_mm"] for item in day_outputs if "isolated_mm" in item[1]]
    iso_agg = aggregate_portfolio_mm_sessions(iso_sessions) if iso_sessions else None
    for mode in modes:
        sess_list = [item[1][mode] for item in day_outputs]
        agg_by_mode[mode] = aggregate_portfolio_mm_sessions(sess_list, baseline=iso_agg)

    paired: dict[str, Any] = {}
    if "isolated_mm" in agg_by_mode and "portfolio_beta_skew_mm" in agg_by_mode:
        paired["beta_skew_vs_isolated"] = _portfolio_hourly_paired_stats(
            agg_by_mode["portfolio_beta_skew_mm"], agg_by_mode["isolated_mm"], bootstrap_samples=boot_samples, seed=seed
        )
    if "isolated_mm" in agg_by_mode and "portfolio_btc_hedge_mm" in agg_by_mode:
        paired["btc_hedge_vs_isolated"] = _portfolio_hourly_paired_stats(
            agg_by_mode["portfolio_btc_hedge_mm"], agg_by_mode["isolated_mm"], bootstrap_samples=boot_samples, seed=seed + 1
        )
    if "portfolio_beta_skew_mm" in agg_by_mode and "portfolio_btc_hedge_mm" in agg_by_mode:
        paired["btc_hedge_vs_beta_skew"] = _portfolio_hourly_paired_stats(
            agg_by_mode["portfolio_btc_hedge_mm"],
            agg_by_mode["portfolio_beta_skew_mm"],
            bootstrap_samples=boot_samples,
            seed=seed + 2,
        )

    prefix = f"[study_e:{regime_tag}]" if regime_tag else "[study_e]"
    if "isolated_mm" in agg_by_mode and "portfolio_beta_skew_mm" in agg_by_mode and "portfolio_btc_hedge_mm" in agg_by_mode:
        iso_r = agg_by_mode["isolated_mm"]
        skew_r = agg_by_mode["portfolio_beta_skew_mm"]
        hdg_r = agg_by_mode["portfolio_btc_hedge_mm"]
        print(
            f"{prefix} Completed in {time.perf_counter() - t0:.1f}s | "
            f"PeakDelta: iso=${iso_r.peak_abs_net_beta_delta_usd:,.0f} -> "
            f"skew=${skew_r.peak_abs_net_beta_delta_usd:,.0f} ({skew_r.beta_delta_reduction_pct:+.1f}%) -> "
            f"hedge=${hdg_r.peak_abs_net_beta_delta_usd:,.0f} ({hdg_r.beta_delta_reduction_pct:+.1f}%) | "
            f"MaxDD: iso=${iso_r.portfolio_max_drawdown_usd:,.0f} -> skew=${skew_r.portfolio_max_drawdown_usd:,.0f} -> "
            f"hedge=${hdg_r.portfolio_max_drawdown_usd:,.0f} (hedgeCost=${hdg_r.total_hedge_cost_usd:,.0f})",
            flush=True,
        )

    return {
        "symbols": symbols,
        "hedge_symbol": hedge_symbol,
        "holdout_dates": list(holdout_dates),
        "config": {
            "order_latency_ms": order_lat,
            "cancel_latency_ms": cancel_lat,
            "maker_fee_bps": maker_fee,
            "hedge_taker_fee_bps": port_cfg.hedge_taker_fee_bps,
            "local_inv_weight": port_cfg.local_inv_weight,
            "portfolio_delta_weight": port_cfg.portfolio_delta_weight,
            "max_portfolio_beta_delta_usd": port_cfg.max_portfolio_beta_delta_usd,
            "hedge_trigger_usd": port_cfg.hedge_trigger_usd,
            "hedge_target_usd": port_cfg.hedge_target_usd,
            "hedge_cooldown_ms": port_cfg.hedge_cooldown_ms,
            "initial_capital_usd": port_cfg.initial_capital,
        },
        "causal_betas": beta_est.to_dict(),
        "modes": {mode: res.to_dict(include_series=False) for mode, res in agg_by_mode.items()},
        "paired_hourly_inference": paired,
        "plot_series": {mode: _downsample_portfolio_series(res) for mode, res in agg_by_mode.items()},
    }


def _run_queue_rebate_day_worker(task: dict[str, Any]) -> tuple[str, str, str, MMQueueRebateFrontierResult]:
    reg_id: str = task["reg_id"]
    sym: str = task["symbol"]
    day: str = task["day"]
    q_path = Path(task["q_path"])
    t_path = Path(task["t_path"])
    weights: EventDrivenAlphaWeights = task["weights"]
    base_cfg: MarketMakerConfig = task["base_cfg"]
    q_scales: tuple[float, ...] = task["queue_scales"]
    fee_tiers: tuple[float, ...] = task["maker_fee_tiers_bps"]
    markout_h: int = task["markout_horizon_ms"]

    raw_day = RawTickStream.from_streams(read_book_ticker(q_path), read_agg_trades(t_path))
    sig_ev = predict_event_driven_alpha(raw_day, weights)
    frontier = run_mm_queue_rebate_frontier(
        raw_day,
        base_config=base_cfg,
        signals=sig_ev,
        queue_scales=q_scales,
        maker_fee_tiers_bps=fee_tiers,
        markout_horizon_ms=markout_h,
    )
    return reg_id, sym, day, frontier


def run_queue_rebate_frontier(
    cfg: Mapping[str, Any],
    *,
    raw_root: Path,
    regimes: Mapping[str, Mapping[str, Any]],
    workers: int = 1,
) -> dict[str, Any] | None:
    """Compute passive MM queue-priority vs maker-rebate profitability boundary across regimes."""
    b2_cfg = cfg.get("study_b2_mm_frontier")
    if not isinstance(b2_cfg, Mapping) or not bool(b2_cfg.get("enabled", True)):
        return None
    qr_cfg = b2_cfg.get("queue_rebate_frontier")
    if not isinstance(qr_cfg, Mapping) or not bool(qr_cfg.get("enabled", True)):
        return None

    t0 = time.perf_counter()
    symbols = [str(s) for s in b2_cfg.get("symbols", cfg["universe"]["symbols"]) if str(s) in cfg["universe"]["symbols"]]
    perp_market = str(cfg["universe"]["perp_market"])
    ds_cfg = cfg["universe"]["datasets"]
    b_cfg = cfg["study_b_market_making"]

    q_scales = tuple(float(v) for v in qr_cfg.get("queue_scales", [0.0, 0.25, 0.5, 1.0]))
    fee_tiers = tuple(float(v) for v in qr_cfg.get("maker_fee_tiers_bps", [0.0, -0.1, -0.2, -0.3, -0.4, -0.5]))
    lat_ms = int(qr_cfg.get("latency_ms", 25))
    markout_h = int(b2_cfg.get("markout_horizon_ms", 1000))
    alpha_h = int(b2_cfg.get("alpha_horizon_ms", 1000))
    alpha_l = int(b2_cfg.get("alpha_latency_ms", 25))
    ev_min_ms = int(b2_cfg.get("event_min_interval_ms", 50))
    target_regimes = [str(r) for r in qr_cfg.get("regimes", list(regimes.keys())) if str(r) in regimes]
    if not target_regimes:
        target_regimes = list(regimes.keys())

    tasks: list[dict[str, Any]] = []
    for reg_id in target_regimes:
        rinfo = regimes[reg_id]
        dev_dates = [str(d) for d in rinfo["dev_dates"]]
        ho_dates = [str(d) for d in rinfo["holdout_dates"]]
        train_days = dev_dates[-2:] if len(dev_dates) >= 2 else dev_dates
        for sym in symbols:
            tick, lot = _symbol_tick_lot(cfg, sym)
            train_streams = [
                RawTickStream.from_streams(
                    read_book_ticker(_archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, d)),
                    read_agg_trades(_archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, d)),
                )
                for d in train_days
            ]
            weights = fit_event_driven_alpha_weights(
                train_streams,
                horizon_ms=alpha_h,
                latency_ms=alpha_l,
                ridge_alpha=100.0,
                min_interval_ms=ev_min_ms,
                purge_tail_ms=60_000 if len(train_streams[0].quote_ts_ms) > 5_000 else 0,
            )
            cal_sig = predict_event_driven_alpha(train_streams[-1], weights)
            cal_std = float(np.std(cal_sig.alpha_bps)) if len(cal_sig.alpha_bps) > 1 else 0.25
            cxl_thr = max(0.20, min(1.5, 1.5 * cal_std))
            base_cfg = MarketMakerConfig(
                strategy="queue_preserve_mm",
                quote_notional=float(b_cfg["quote_notional_usd"]),
                max_inventory_notional=float(b_cfg["max_inventory_notional_usd"]),
                tick_size=tick,
                lot_size=lot,
                maker_fee_bps=0.0,
                order_latency_ms=lat_ms,
                cancel_latency_ms=lat_ms,
                queue_position_scale=1.0,
                cancel_ahead_fraction=float(b_cfg["cancel_ahead_fraction"]),
                inventory_skew_bps=float(b2_cfg.get("inventory_skew_bps", 0.15)),
                alpha_skew_weight=float(b2_cfg.get("alpha_skew_weight", 0.5)),
                alpha_cancel_threshold_bps=cxl_thr,
                queue_preserve_fraction=0.0,
                hysteresis_override_bps=cxl_thr * float(b2_cfg.get("hysteresis_override_mult", 1.5)),
                markout_horizons_ms=(markout_h,),
            )
            for day in ho_dates:
                tasks.append(
                    {
                        "reg_id": reg_id,
                        "symbol": sym,
                        "day": day,
                        "q_path": str(_archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, day)),
                        "t_path": str(_archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, day)),
                        "weights": weights,
                        "base_cfg": base_cfg,
                        "queue_scales": q_scales,
                        "maker_fee_tiers_bps": fee_tiers,
                        "markout_horizon_ms": markout_h,
                    }
                )

    collected: dict[tuple[str, str], list[tuple[str, MMQueueRebateFrontierResult]]] = {}
    use_workers = min(max(1, workers), max(1, len(tasks)))
    if use_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=use_workers) as pool:
            for reg_id, sym, day, fr in pool.map(_run_queue_rebate_day_worker, tasks):
                collected.setdefault((reg_id, sym), []).append((day, fr))
    else:
        for task in tasks:
            reg_id, sym, day, fr = _run_queue_rebate_day_worker(task)
            collected.setdefault((reg_id, sym), []).append((day, fr))

    out_regimes: dict[str, Any] = {}
    for reg_id in target_regimes:
        per_sym: dict[str, Any] = {}
        for sym in symbols:
            entries = sorted(collected.get((reg_id, sym), []), key=lambda item: item[0])
            if not entries:
                continue
            agg = aggregate_mm_queue_rebate_frontiers([item[1] for item in entries])
            per_sym[sym] = agg.to_dict()
        out_regimes[reg_id] = {
            "label": str(regimes[reg_id]["label"]),
            "holdout_dates": list(regimes[reg_id]["holdout_dates"]),
            "symbols": per_sym,
        }

    print(
        f"[queue_rebate_frontier] Completed {len(target_regimes)} regimes x {len(symbols)} symbols in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {
        "queue_scales": list(q_scales),
        "maker_fee_tiers_bps": list(fee_tiers),
        "latency_ms": lat_ms,
        "markout_horizon_ms": markout_h,
        "regimes": out_regimes,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _select_target_column(tgt_df: pl.DataFrame, preferred_h_ms: int, latency_ms: int) -> tuple[str, int]:
    exact = f"mid_ret_L{latency_ms}_H{preferred_h_ms}"
    if exact in tgt_df.columns:
        return exact, preferred_h_ms
    prefix = f"mid_ret_L{latency_ms}_H"
    candidates: list[tuple[int, str]] = []
    for col in tgt_df.columns:
        if col.startswith(prefix):
            try:
                candidates.append((int(col[len(prefix) :]), col))
            except ValueError:
                continue
    if not candidates:
        raise ValueError(f"No mid_ret target columns found for latency L={latency_ms}ms")
    candidates.sort()
    chosen_h, chosen_col = min(candidates, key=lambda item: abs(item[0] - preferred_h_ms))
    return chosen_col, chosen_h


def run_study_f_dislocation_alpha(
    cfg: Mapping[str, Any],
    *,
    raw_root: Path,
    processed_root: Path,
    regimes: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Study F: Two-Horizon Dislocation Alpha & Hybrid Taker-Entry / FIFO Passive-Unwind."""
    f_cfg = cfg.get("study_f_dislocation_alpha")
    if not isinstance(f_cfg, Mapping) or not bool(f_cfg.get("enabled", True)):
        return None

    t0 = time.perf_counter()
    symbols = [str(s) for s in f_cfg.get("symbols", cfg["universe"]["symbols"]) if str(s) in cfg["universe"]["symbols"]]
    modes_raw = [str(m) for m in f_cfg.get("modes", ["hysteresis_taker", "timed_taker", "timed_hybrid"])]
    modes: list[ExecutionMode] = [cast(ExecutionMode, m) for m in modes_raw]
    cand_thresholds = [float(v) for v in f_cfg.get("candidate_thresholds_bps", [2.5, 3.0, 3.5, 4.0, 4.5])]
    min_dev_trades = int(f_cfg.get("min_dev_trades", 25))
    cal_taker_fee = float(f_cfg.get("calibration_taker_fee_bps", 1.0))
    taker_fees = [float(v) for v in f_cfg.get("taker_fee_tiers_bps", [0.5, 1.0, 1.7, 2.0])]
    maker_fees = [float(v) for v in f_cfg.get("maker_fee_tiers_bps", [0.0, -0.2])]
    lat_ms = int(f_cfg.get("latency_ms", 25))
    cxl_lat_ms = int(f_cfg.get("cancel_latency_ms", 25))
    max_hold_s = int(f_cfg.get("max_hold_s", 300))
    cooldown_s = int(f_cfg.get("cooldown_s", 5))
    max_passive_wait_ms = int(f_cfg.get("max_passive_wait_ms", 30_000))
    order_notional = float(f_cfg.get("order_notional_usd", 10_000.0))
    q_scale = float(f_cfg.get("queue_position_scale", 1.0))
    cxl_frac = float(f_cfg.get("cancel_ahead_fraction", 0.5))
    fast_alpha = float(f_cfg.get("fast_ridge_alpha", 500.0))
    slow_alpha = float(f_cfg.get("slow_ridge_alpha", 10_000.0))
    b_fast_hl = float(f_cfg.get("basis_fast_halflife_s", 300.0))
    b_slow_hl = float(f_cfg.get("basis_slow_halflife_s", 1_800.0))
    cross_delay_ms = int(f_cfg.get("cross_asset_delay_ms", 1_000))
    purge_ms = int(f_cfg.get("purge_ms", 60_000))
    embargo_ms = int(f_cfg.get("embargo_ms", 60_000))
    boot_samples = int(cfg["inference"]["bootstrap_samples"])
    seed = int(cfg["inference"]["random_seed"])
    perp_market = str(cfg["universe"]["perp_market"])
    ds_cfg = cfg["universe"]["datasets"]

    n_trials_dsr = max(1, len(cand_thresholds) * len(modes) * len(taker_fees))

    regimes_out: dict[str, Any] = {}
    all_bh_cells: list[tuple[str, float]] = []
    pooled_hourly_store: dict[tuple[str, float, float], list[tuple[int, float]]] = {}
    pooled_daily_store: dict[tuple[str, float, float], dict[str, float]] = {}
    pooled_trades_count: dict[tuple[str, float, float], int] = {}
    pooled_passive_sum: dict[tuple[str, float, float], float] = {}
    pooled_gross_sum: dict[tuple[str, float, float], float] = {}

    for reg_id, rinfo in regimes.items():
        dev_dates = [str(d) for d in rinfo["dev_dates"]]
        ho_dates = [str(d) for d in rinfo["holdout_dates"]]
        all_dates = dev_dates + ho_dates
        dev_set = set(dev_dates)
        ho_set = set(ho_dates)

        feat_by_sym: dict[str, pl.DataFrame] = {}
        tgt_by_sym: dict[str, pl.DataFrame] = {}
        eq_by_sym: dict[str, ExecutableQuoteGrid] = {}
        raw_by_sym_day: dict[str, dict[str, tuple[QuoteTickStream, TradeTickStream]]] = {}

        for sym in symbols:
            fdf, tdf = _load_symbol_frames(processed_root, sym, all_dates)
            joined_f = fdf.sort("decision_time_ms")
            joined_t = tdf.sort("decision_time_ms")
            feat_by_sym[sym] = joined_f
            tgt_by_sym[sym] = joined_t

            raw_day_map: dict[str, tuple[QuoteTickStream, TradeTickStream]] = {}
            q_parts: list[ExecutableQuoteGrid] = []
            for d in all_dates:
                q_path = _archive_path(raw_root, perp_market, str(ds_cfg["perp_quotes"]), sym, d)
                t_path = _archive_path(raw_root, perp_market, str(ds_cfg["perp_trades"]), sym, d)
                q_stream = read_book_ticker(q_path)
                t_stream = read_agg_trades(t_path)
                raw_day_map[d] = (q_stream, t_stream)
                day_ts = (
                    joined_f.filter(pl.col("source_date") == d)["decision_time_ms"]
                    .to_numpy()
                    .astype(np.int64)
                )
                q_parts.append(extract_executable_quotes_at_latency(day_ts, q_stream, latency_ms=lat_ms))

            raw_by_sym_day[sym] = raw_day_map
            eq_by_sym[sym] = ExecutableQuoteGrid(
                decision_time_ms=np.concatenate([p.decision_time_ms for p in q_parts]),
                bid=np.concatenate([p.bid for p in q_parts]),
                ask=np.concatenate([p.ask for p in q_parts]),
                bid_qty=np.concatenate([p.bid_qty for p in q_parts]),
                ask_qty=np.concatenate([p.ask_qty for p in q_parts]),
                valid=np.concatenate([p.valid for p in q_parts]),
            )

        btc_ref = feat_by_sym.get("BTCUSDT")
        fast_col, fast_h_ms = _select_target_column(tgt_by_sym[symbols[0]], 1000, lat_ms)
        slow_col, slow_h_ms = _select_target_column(tgt_by_sym[symbols[0]], 60_000, lat_ms)

        dev_data: dict[str, dict[str, Any]] = {}
        ho_data: dict[str, dict[str, Any]] = {}
        model_diagnostics: dict[str, dict[str, Any]] = {}

        for sym in symbols:
            fdf = feat_by_sym[sym]
            tdf = tgt_by_sym[sym]
            eq = eq_by_sym[sym]
            ts_all = fdf["decision_time_ms"].to_numpy().astype(np.int64)
            sd_all = [str(d) for d in fdf["source_date"].to_list()]
            y_fast_all = tdf[fast_col].to_numpy().astype(np.float64)
            y_slow_all = tdf[slow_col].to_numpy().astype(np.float64)

            x_fast_all, x_slow_all = build_dislocation_feature_matrices(
                fdf,
                btc_reference_df=btc_ref if sym != "BTCUSDT" else None,
                basis_fast_halflife_s=b_fast_hl,
                basis_slow_halflife_s=b_slow_hl,
                cross_asset_delay_ms=cross_delay_ms,
            )

            dev_idx = np.array([i for i, d in enumerate(sd_all) if d in dev_set], dtype=np.int64)
            ho_idx = np.array([i for i, d in enumerate(sd_all) if d in ho_set], dtype=np.int64)
            ho_start_ts = int(ts_all[ho_idx[0]])

            min_tr_days = 2 if len(dev_dates) >= 3 else 1
            eff_purge = purge_ms if int(ts_all[dev_idx[-1]] - ts_all[dev_idx[0]]) > 4 * purge_ms else min(purge_ms, 2_000)
            dev_folds = make_dev_walkforward_folds(
                [sd_all[int(i)] for i in dev_idx],
                ts_all[dev_idx],
                min_train_days=min_tr_days,
                purge_ms=eff_purge,
                embargo_ms=min(embargo_ms, eff_purge),
            )
            p1_dev_oof, p60_dev_oof = generate_walkforward_dual_predictions(
                x_fast_all[dev_idx],
                y_fast_all[dev_idx],
                x_slow_all[dev_idx],
                y_slow_all[dev_idx],
                dev_folds,
                fast_ridge_alpha=fast_alpha,
                slow_ridge_alpha=slow_alpha,
            )
            oof_mask = np.isfinite(p1_dev_oof) & np.isfinite(p60_dev_oof)
            oof_sub = dev_idx[oof_mask]
            dev_data[sym] = {
                "dates": [sd_all[int(i)] for i in oof_sub],
                "ts": ts_all[oof_sub],
                "p1": p1_dev_oof[oof_mask],
                "p60": p60_dev_oof[oof_mask],
                "eq": ExecutableQuoteGrid(
                    decision_time_ms=eq.decision_time_ms[oof_sub],
                    bid=eq.bid[oof_sub],
                    ask=eq.ask[oof_sub],
                    bid_qty=eq.bid_qty[oof_sub],
                    ask_qty=eq.ask_qty[oof_sub],
                    valid=eq.valid[oof_sub],
                ),
            }

            purged_dev_mask = ts_all[dev_idx] < (ho_start_ts - eff_purge)
            tr_idx = dev_idx[purged_dev_mask]
            if len(tr_idx) < 40:
                tr_idx = dev_idx
            frozen_model = fit_dual_horizon_model(
                x_fast_all[tr_idx],
                y_fast_all[tr_idx],
                x_slow_all[tr_idx],
                y_slow_all[tr_idx],
                fast_ridge_alpha=fast_alpha,
                slow_ridge_alpha=slow_alpha,
            )
            p1_ho, p60_ho = frozen_model.predict(x_fast_all[ho_idx], x_slow_all[ho_idx])
            ho_data[sym] = {
                "dates": [sd_all[int(i)] for i in ho_idx],
                "ts": ts_all[ho_idx],
                "p1": p1_ho,
                "p60": p60_ho,
                "eq": ExecutableQuoteGrid(
                    decision_time_ms=eq.decision_time_ms[ho_idx],
                    bid=eq.bid[ho_idx],
                    ask=eq.ask[ho_idx],
                    bid_qty=eq.bid_qty[ho_idx],
                    ask_qty=eq.ask_qty[ho_idx],
                    valid=eq.valid[ho_idx],
                ),
            }

            y60_ho = y_slow_all[ho_idx]
            y1_ho = y_fast_all[ho_idx]
            ok60 = np.isfinite(y60_ho) & np.isfinite(p60_ho)
            ok1 = np.isfinite(y1_ho) & np.isfinite(p1_ho)
            ss_tot60 = float(np.sum((y60_ho[ok60] - np.mean(y60_ho[ok60])) ** 2)) if int(np.sum(ok60)) > 2 else 0.0
            r2_60 = (
                1.0 - float(np.sum((y60_ho[ok60] - p60_ho[ok60]) ** 2)) / ss_tot60
                if ss_tot60 > 1e-12
                else 0.0
            )
            top_idx = np.argsort(np.abs(frozen_model.slow_coef))[::-1][:5]
            model_diagnostics[sym] = {
                "n_train_purged_dev": int(frozen_model.n_train_slow),
                "holdout_fast_ic": _safe_pearson(p1_ho[ok1], y1_ho[ok1]) if int(np.sum(ok1)) > 2 else 0.0,
                "holdout_slow_ic": _safe_pearson(p60_ho[ok60], y60_ho[ok60]) if int(np.sum(ok60)) > 2 else 0.0,
                "holdout_slow_r2": float(r2_60),
                "holdout_p60_std_bps": float(np.std(p60_ho[ok60])) if int(np.sum(ok60)) > 2 else 0.0,
                "top_slow_drivers": [
                    {"feature": frozen_model.slow_feature_names[int(j)], "coef": float(frozen_model.slow_coef[int(j)])}
                    for j in top_idx
                ],
            }

        dev_cal_candidates: dict[float, DislocationPortfolioResult] = {}
        cal_mode: ExecutionMode = "timed_hybrid" if "timed_hybrid" in modes else modes[-1]
        for thr in cand_thresholds:
            sym_res: dict[str, DislocationBacktestResult] = {}
            for sym in symbols:
                tick, lot = _symbol_tick_lot(cfg, sym)
                d_cfg = DislocationConfig(
                    mode=cal_mode,
                    enter_threshold_bps=thr,
                    taker_fee_bps=cal_taker_fee,
                    maker_fee_bps=0.0,
                    latency_ms=lat_ms,
                    cancel_latency_ms=cxl_lat_ms,
                    max_hold_s=max_hold_s,
                    cooldown_s=cooldown_s,
                    max_passive_wait_ms=max_passive_wait_ms,
                    order_notional=order_notional,
                    tick_size=tick,
                    lot_size=lot,
                    queue_position_scale=q_scale,
                    cancel_ahead_fraction=cxl_frac,
                )
                sym_res[sym] = simulate_dislocation_strategy(
                    symbol=sym,
                    session_dates=dev_data[sym]["dates"],
                    decision_time_ms=dev_data[sym]["ts"],
                    p1_bps=dev_data[sym]["p1"],
                    p60_bps=dev_data[sym]["p60"],
                    exec_quotes=dev_data[sym]["eq"],
                    config=d_cfg,
                    raw_ticks_by_day=raw_by_sym_day[sym] if cal_mode == "timed_hybrid" else None,
                    n_trials_dsr=n_trials_dsr,
                    bootstrap_n_boot=min(boot_samples, 500),
                    bootstrap_seed=seed,
                )
            dev_cal_candidates[thr] = aggregate_dislocation_portfolio(
                sym_res,
                n_trials_dsr=n_trials_dsr,
                bootstrap_n_boot=min(boot_samples, 500),
                bootstrap_seed=seed,
            )

        eff_min_trades = min_dev_trades if len(dev_dates) >= 4 else 1
        selected_thr, selected_dev_port = select_threshold_on_dev_portfolio(
            dev_cal_candidates, min_trades=eff_min_trades
        )

        dev_ablation_out: dict[str, Any] = {}
        for m_mode in modes:
            base_sym_dev: dict[str, DislocationBacktestResult] = {}
            for sym in symbols:
                tick, lot = _symbol_tick_lot(cfg, sym)
                d_cfg = DislocationConfig(
                    mode=m_mode,
                    enter_threshold_bps=selected_thr,
                    taker_fee_bps=cal_taker_fee,
                    maker_fee_bps=0.0,
                    latency_ms=lat_ms,
                    cancel_latency_ms=cxl_lat_ms,
                    max_hold_s=max_hold_s,
                    cooldown_s=cooldown_s,
                    max_passive_wait_ms=max_passive_wait_ms,
                    order_notional=order_notional,
                    tick_size=tick,
                    lot_size=lot,
                    queue_position_scale=q_scale,
                    cancel_ahead_fraction=cxl_frac,
                )
                base_sym_dev[sym] = simulate_dislocation_strategy(
                    symbol=sym,
                    session_dates=dev_data[sym]["dates"],
                    decision_time_ms=dev_data[sym]["ts"],
                    p1_bps=dev_data[sym]["p1"],
                    p60_bps=dev_data[sym]["p60"],
                    exec_quotes=dev_data[sym]["eq"],
                    config=d_cfg,
                    raw_ticks_by_day=raw_by_sym_day[sym] if m_mode == "timed_hybrid" else None,
                    n_trials_dsr=n_trials_dsr,
                    bootstrap_n_boot=min(boot_samples, 500),
                    bootstrap_seed=seed,
                )
            dev_ablation_out[m_mode] = {}
            for t_fee in taker_fees:
                m_list = maker_fees if m_mode == "timed_hybrid" else [0.0]
                for mk_fee in m_list:
                    fkey = f"taker_{t_fee:.1f}_maker_{mk_fee:+.1f}"
                    repriced = {
                        sym: reprice_dislocation_result(
                            res,
                            taker_fee_bps=t_fee,
                            maker_fee_bps=mk_fee,
                            n_trials_dsr=n_trials_dsr,
                            bootstrap_n_boot=min(boot_samples, 500),
                            bootstrap_seed=seed,
                        )
                        for sym, res in base_sym_dev.items()
                    }
                    dev_dict = aggregate_dislocation_portfolio(
                        repriced,
                        n_trials_dsr=n_trials_dsr,
                        bootstrap_n_boot=min(boot_samples, 500),
                        bootstrap_seed=seed,
                    ).to_dict()
                    dev_dict.pop("hourly_epochs", None)
                    dev_dict.pop("hourly_pnl_bps", None)
                    dev_ablation_out[m_mode][fkey] = dev_dict

        holdout_modes_out: dict[str, Any] = {}
        for m_mode in modes:
            base_sym_ho: dict[str, DislocationBacktestResult] = {}
            for sym in symbols:
                tick, lot = _symbol_tick_lot(cfg, sym)
                d_cfg = DislocationConfig(
                    mode=m_mode,
                    enter_threshold_bps=selected_thr,
                    taker_fee_bps=cal_taker_fee,
                    maker_fee_bps=0.0,
                    latency_ms=lat_ms,
                    cancel_latency_ms=cxl_lat_ms,
                    max_hold_s=max_hold_s,
                    cooldown_s=cooldown_s,
                    max_passive_wait_ms=max_passive_wait_ms,
                    order_notional=order_notional,
                    tick_size=tick,
                    lot_size=lot,
                    queue_position_scale=q_scale,
                    cancel_ahead_fraction=cxl_frac,
                )
                base_sym_ho[sym] = simulate_dislocation_strategy(
                    symbol=sym,
                    session_dates=ho_data[sym]["dates"],
                    decision_time_ms=ho_data[sym]["ts"],
                    p1_bps=ho_data[sym]["p1"],
                    p60_bps=ho_data[sym]["p60"],
                    exec_quotes=ho_data[sym]["eq"],
                    config=d_cfg,
                    raw_ticks_by_day=raw_by_sym_day[sym] if m_mode == "timed_hybrid" else None,
                    n_trials_dsr=n_trials_dsr,
                    bootstrap_n_boot=boot_samples,
                    bootstrap_seed=seed,
                )

            holdout_modes_out[m_mode] = {}
            m_list = maker_fees if m_mode == "timed_hybrid" else [0.0]
            for t_fee in taker_fees:
                for mk_fee in m_list:
                    fkey = f"taker_{t_fee:.1f}_maker_{mk_fee:+.1f}"
                    repriced = {
                        sym: reprice_dislocation_result(
                            res,
                            taker_fee_bps=t_fee,
                            maker_fee_bps=mk_fee,
                            n_trials_dsr=n_trials_dsr,
                            bootstrap_n_boot=boot_samples,
                            bootstrap_seed=seed,
                        )
                        for sym, res in base_sym_ho.items()
                    }
                    port = aggregate_dislocation_portfolio(
                        repriced,
                        n_trials_dsr=n_trials_dsr,
                        bootstrap_n_boot=boot_samples,
                        bootstrap_seed=seed,
                    )
                    holdout_modes_out[m_mode][fkey] = port.to_dict()
                    all_bh_cells.append((f"{reg_id}:{m_mode}:{fkey}", float(port.hourly_hac.p_one_sided)))

                    pkey = (m_mode, t_fee, mk_fee)
                    pooled_hourly_store.setdefault(pkey, []).extend(
                        zip(port.hourly_epochs, port.hourly_pnl_bps, strict=True)
                    )
                    pooled_daily_store.setdefault(pkey, {}).update(port.daily_pnl_bps)
                    pooled_trades_count[pkey] = pooled_trades_count.get(pkey, 0) + port.total_trades
                    pooled_passive_sum[pkey] = (
                        pooled_passive_sum.get(pkey, 0.0) + port.mean_passive_exit_fraction * port.total_trades
                    )
                    pooled_gross_sum[pkey] = pooled_gross_sum.get(pkey, 0.0) + port.portfolio_gross_bps

        regimes_out[reg_id] = {
            "label": str(rinfo["label"]),
            "dev_dates": dev_dates,
            "holdout_dates": ho_dates,
            "selected_threshold_bps": float(selected_thr),
            "dev_calibration_grid": {
                f"{thr:.1f}": {
                    "portfolio_net_bps": float(res.portfolio_net_bps),
                    "total_trades": int(res.total_trades),
                    "hac_t": float(res.hourly_hac.t_stat),
                    "hac_p": float(res.hourly_hac.p_one_sided),
                    "annualized_sharpe": float(res.annualized_sharpe),
                }
                for thr, res in sorted(dev_cal_candidates.items())
            },
            "dev_selected_summary": {
                "threshold_bps": float(selected_thr),
                "portfolio_net_bps": float(selected_dev_port.portfolio_net_bps),
                "total_trades": int(selected_dev_port.total_trades),
                "hac_t": float(selected_dev_port.hourly_hac.t_stat),
            },
            "model_diagnostics": model_diagnostics,
            "dev_ablation": dev_ablation_out,
            "holdout_modes": holdout_modes_out,
        }
        hyb_1bp = holdout_modes_out.get("timed_hybrid", {}).get("taker_1.0_maker_+0.0", {})
        hyb_2bp = holdout_modes_out.get("timed_hybrid", {}).get("taker_2.0_maker_+0.0", {})
        print(
            f"[study_f:{reg_id}] dev_thr={selected_thr:.1f}bp | "
            f"holdout timed_hybrid 1.0bp/0.0bp: {float(hyb_1bp.get('portfolio_net_bps', 0.0)):+.1f}bp "
            f"(trades={hyb_1bp.get('total_trades', 0)}, t={float(hyb_1bp.get('hourly_hac', {}).get('t_stat', 0.0)):+.2f}) | "
            f"2.0bp/0.0bp: {float(hyb_2bp.get('portfolio_net_bps', 0.0)):+.1f}bp",
            flush=True,
        )

    pooled_out: dict[str, Any] = {}
    pooled_bh_cells: list[tuple[str, float]] = []
    for (p_mode, t_fee, mk_fee), ep_vals in sorted(pooled_hourly_store.items()):
        ep_vals_sorted = sorted(ep_vals, key=lambda item: item[0])
        hr_arr = np.asarray([v for _, v in ep_vals_sorted], dtype=np.float64)
        hac = newey_west_hac(hr_arr) if len(hr_arr) >= 4 else None
        boot = (
            stationary_bootstrap_ci(
                hr_arr,
                expected_block_size=6.0,
                samples=boot_samples,
                seed=seed,
                annualization_factor=8_760.0,
            )
            if len(hr_arr) >= 4
            else None
        )
        std_hr = float(np.std(hr_arr, ddof=1)) if len(hr_arr) >= 2 else 0.0
        ann_sr = float(np.mean(hr_arr) / std_hr * math.sqrt(8_760.0)) if std_hr > 1e-12 else 0.0
        sr_obs = float(np.mean(hr_arr) / std_hr) if std_hr > 1e-12 else 0.0
        if len(hr_arr) >= 4 and std_hr > 1e-12:
            centered = hr_arr - float(np.mean(hr_arr))
            var_c = float(np.mean(centered * centered))
            s_c = math.sqrt(var_c) if var_c > 1e-24 else 1.0
            skew = float(np.mean((centered / s_c) ** 3))
            ex_kurt = float(np.mean((centered / s_c) ** 4) - 3.0)
            dsr_v = float(
                deflated_sharpe_ratio(
                    observed_sharpe=sr_obs,
                    n_obs=len(hr_arr),
                    n_trials=n_trials_dsr,
                    skewness=skew,
                    excess_kurtosis=ex_kurt,
                ).dsr
            )
        else:
            dsr_v = 0.0
        eq_curve = np.cumsum(hr_arr)
        peak = np.maximum.accumulate(np.insert(eq_curve, 0, 0.0))[1:] if len(eq_curve) > 0 else np.zeros(0)
        max_dd = float(np.max(peak - eq_curve)) if len(eq_curve) > 0 else 0.0
        n_tr = pooled_trades_count[(p_mode, t_fee, mk_fee)]
        mean_pas = pooled_passive_sum[(p_mode, t_fee, mk_fee)] / n_tr if n_tr > 0 else 0.0
        daily_map = pooled_daily_store[(p_mode, t_fee, mk_fee)]
        fkey = f"taker_{t_fee:.1f}_maker_{mk_fee:+.1f}"
        p_one = float(hac.p_one_sided) if hac is not None else 1.0
        pooled_bh_cells.append((f"pooled:{p_mode}:{fkey}", p_one))
        pooled_out.setdefault(p_mode, {})[fkey] = {
            "total_trades": int(n_tr),
            "mean_passive_exit_fraction": float(mean_pas),
            "portfolio_gross_bps": float(pooled_gross_sum[(p_mode, t_fee, mk_fee)]),
            "portfolio_net_bps": float(np.sum(hr_arr)),
            "max_drawdown_bps": float(max_dd),
            "annualized_sharpe": float(ann_sr),
            "deflated_sharpe": float(dsr_v),
            "hourly_hac": {
                "mean_bps": float(hac.mean) if hac is not None else 0.0,
                "se_bps": float(hac.se) if hac is not None else 0.0,
                "t_stat": float(hac.t_stat) if hac is not None else 0.0,
                "p_one_sided": p_one,
                "lags": int(hac.lags) if hac is not None else 0,
                "n_obs": int(len(hr_arr)),
            },
            "hourly_bootstrap": {
                "mean_bps": float(boot.mean) if boot is not None else 0.0,
                "ci_low_bps": float(boot.mean_ci_low) if boot is not None else 0.0,
                "ci_high_bps": float(boot.mean_ci_high) if boot is not None else 0.0,
                "p_one_sided": float(boot.p_one_sided) if boot is not None else 1.0,
            },
            "daily_pnl_bps": {k: float(v) for k, v in sorted(daily_map.items())},
            "positive_days": int(sum(1 for v in daily_map.values() if v > 0.0)),
            "total_days": int(len(daily_map)),
            "hourly_epochs": [int(ep) for ep, _ in ep_vals_sorted],
            "hourly_pnl_bps": [float(v) for _, v in ep_vals_sorted],
        }

    bh_per_regime = apply_study_f_bh_fdr(all_bh_cells, alpha=0.05)
    bh_pooled = apply_study_f_bh_fdr(pooled_bh_cells, alpha=0.05)

    return {
        "symbols": symbols,
        "modes": list(modes),
        "fast_horizon_ms": int(fast_h_ms),
        "slow_horizon_ms": int(slow_h_ms),
        "latency_ms": lat_ms,
        "cancel_latency_ms": cxl_lat_ms,
        "order_notional_usd": order_notional,
        "queue_position_scale": q_scale,
        "candidate_thresholds_bps": cand_thresholds,
        "calibration_taker_fee_bps": cal_taker_fee,
        "taker_fee_tiers_bps": taker_fees,
        "maker_fee_tiers_bps": maker_fees,
        "n_trials_dsr": n_trials_dsr,
        "regimes": regimes_out,
        "pooled_holdout": pooled_out,
        "bh_fdr_per_regime": {
            "alpha": 0.05,
            "n_tested": len(all_bh_cells),
            "n_rejected": sum(1 for item in bh_per_regime.values() if bool(item["rejected"])),
            "cells": bh_per_regime,
        },
        "bh_fdr_pooled": {
            "alpha": 0.05,
            "n_tested": len(pooled_bh_cells),
            "n_rejected": sum(1 for item in bh_pooled.values() if bool(item["rejected"])),
            "cells": bh_pooled,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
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
            "legend.fontsize": 8.6,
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


def _fmt_hl_label(hl_sec: float) -> str:
    if hl_sec < 3600.0:
        return f"{int(round(hl_sec / 60.0))}m"
    return f"{hl_sec / 3600.0:.0f}h"


def generate_all_figures(summary: Mapping[str, Any], figures_dir: Path) -> list[str]:
    """Generate all publication-grade 300-DPI figures directly from verified study summary."""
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

    # -------------------------------------------------------------------------
    # Figure 5 (NEW): Study B2 — MM Latency Breakeven Curve & Pareto Frontier
    # -------------------------------------------------------------------------
    sb2 = summary.get("study_b2_mm_frontier")
    if isinstance(sb2, Mapping) and sb2.get("symbols"):
        b2_syms = list(sb2["symbols"].keys())
        b2_sym = "BTCUSDT" if "BTCUSDT" in sb2["symbols"] else b2_syms[0]
        sw = sb2["symbols"][b2_sym]["holdout_sweep"]
        curve = sw.get("latency_curve", [])
        pareto_grid = sw.get("pareto_grid", [])
        pareto_front = sw.get("pareto_frontier", [])
        lats = sorted({int(pt["latency_ms"]) for pt in curve})
        lx = np.arange(len(lats))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), constrained_layout=True)
        b2_styles = {
            "naive_mm": ("Naive MM", PALETTE["crimson"], "o", ":"),
            "inventory_mm": ("Inventory MM", PALETTE["amber"], "s", "--"),
            "alpha_skew_mm_1hz": ("Alpha-Skew (1Hz)", PALETTE["slate"], "D", "--"),
            "alpha_skew_mm_event": ("Alpha-Skew (Event-Driven)", PALETTE["indigo"], "^", "-"),
            "queue_preserve_mm": ("Queue-Preserve (Event + Hyst)", PALETTE["teal"], "P", "-"),
        }
        all_rs: list[float] = []
        for skey, (lbl, col, mk, ls) in b2_styles.items():
            pts = {int(pt["latency_ms"]): pt for pt in curve if pt["strategy_label"] == skey}
            if not pts:
                continue
            xs = [i for i, lat in enumerate(lats) if lat in pts]
            ys = [float(pts[lats[i]]["net_realized_spread_bps_by_fee"].get("-0.20", pts[lats[i]]["realized_spread_bps"])) for i in xs]
            all_rs.extend(ys)
            ax1.plot(xs, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.2, markersize=6.0)

        ax1.axhline(0.0, color=PALETTE["emerald"], linestyle="--", linewidth=1.5, label="Net Breakeven (w/ -0.2 bps Rebate)")
        ax1.set_xticks(lx)
        ax1.set_xticklabels([f"{lat}ms" for lat in lats])
        if all_rs:
            ymin, ymax = min(all_rs), max(all_rs)
            pad = max(0.08, 0.18 * (ymax - ymin + 0.1))
            ax1.set_ylim(ymin - pad, max(0.08, ymax + pad * 1.4))
        ax1.set_xlabel("Order & Cancel Round-Trip Flight Latency")
        ax1.set_ylabel("Net 1s Realized Spread w/ -0.2 bps Rebate (bps)")
        ax1.set_title(f"A. {b2_sym} Passive MM Latency Frontier (0ms to 100ms)")
        ax1.legend(loc="lower left", fontsize=8.0, ncol=2)

        # Panel B: Realized Spread vs Turnover ($M) Pareto Frontier at L = pareto_latency_ms
        offset_colors = {0: PALETTE["crimson"], 1: PALETTE["amber"], 2: PALETTE["teal"]}
        offset_markers = {0: "o", 1: "s", 2: "^"}
        for off in sorted({int(pt["passive_offset_ticks"]) for pt in pareto_grid}):
            sub = [pt for pt in pareto_grid if int(pt["passive_offset_ticks"]) == off and pt["fills_total"] > 0]
            if not sub:
                continue
            tx = [float(pt["turnover_notional"]) / 1e6 for pt in sub]
            ry = [float(pt["net_realized_spread_bps_by_fee"].get("-0.20", pt["realized_spread_bps"])) for pt in sub]
            ax2.scatter(
                tx,
                ry,
                color=offset_colors.get(off, PALETTE["navy"]),
                marker=offset_markers.get(off, "o"),
                s=52,
                alpha=0.72,
                edgecolor="white",
                linewidth=0.7,
                label=f"Offset = {off} tick{'s' if off != 1 else ''}",
            )

        if pareto_front:
            pf_sorted = sorted(pareto_front, key=lambda pt: float(pt["turnover_notional"]))
            fx = [float(pt["turnover_notional"]) / 1e6 for pt in pf_sorted]
            fy = [float(pt["net_realized_spread_bps_by_fee"].get("-0.20", pt["realized_spread_bps"])) for pt in pf_sorted]
            ax2.plot(fx, fy, color=PALETTE["navy"], linewidth=2.2, linestyle="-", zorder=4, label="Pareto Frontier")
            ax2.scatter(fx, fy, facecolors="none", edgecolors=PALETTE["navy"], s=110, linewidth=1.8, zorder=5)
            # Annotate at most 3 non-overlapping representative points (low, mid, high turnover)
            pick_idxs = sorted({0, len(pf_sorted) // 2, len(pf_sorted) - 1})
            for k_idx, pi in enumerate(pick_idxs):
                pt = pf_sorted[pi]
                lbl = f"off={pt['passive_offset_ticks']}, v={pt['vol_spread_mult']}, q={pt['queue_preserve_fraction']}"
                dx = -28 if pi == len(pf_sorted) - 1 else 0
                dy = 13 if k_idx % 2 == 0 else -18
                ax2.annotate(
                    lbl,
                    xy=(fx[pi], fy[pi]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.7,
                    fontweight="bold",
                    color=PALETTE["navy"],
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.94},
                )

        x_lo, x_hi = ax2.get_xlim()
        ax2.set_xlim(x_lo, x_hi + 0.08 * (x_hi - x_lo))
        ax2.axhline(0.0, color=PALETTE["emerald"], linestyle="--", linewidth=1.4)
        ax2.set_xlabel(f"Holdout Maker Turnover ($ Millions, L={int(sb2['pareto_latency_ms'])}ms)")
        ax2.set_ylabel("Net 1s Realized Spread w/ -0.2 bps Rebate (bps)")
        ax2.set_title(f"B. {b2_sym} Realized Spread vs Turnover Pareto Frontier (27 Configs)")
        ax2.legend(loc="lower right", fontsize=8.0)

        fig.suptitle(
            f"Study B2: Event-Driven Alpha, Queue-Preserving Hysteresis & Passive MM Pareto Frontier\n{date_subtitle}",
            fontsize=12,
            fontweight="bold",
        )
        p5 = figures_dir / "mm_latency_pareto.png"
        fig.savefig(p5)
        plt.close(fig)
        generated.append(p5.name)

    # -------------------------------------------------------------------------
    # Figure 6 (NEW): Study D — Real Multi-Level L2 Order-Book Study (C++17)
    # -------------------------------------------------------------------------
    sd = summary.get("study_d_real_l2")
    if isinstance(sd, Mapping) and sd.get("by_symbol"):
        l2_syms = list(sd["by_symbol"].keys())
        l2_horizons = [int(h) for h in sd["horizons_ms"]]
        tel = sd["pooled_summary"]["telemetry"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), constrained_layout=True)
        hx = np.arange(len(l2_horizons))
        h_labels = [_fmt_horizon_label(h) for h in l2_horizons]

        band_specs = [
            ("BTCUSDT", "L1+L2..L5", "BTC +L2..L5", "#93C5FD"),
            ("BTCUSDT", "L1+L2..L10", "BTC +L2..L10 (Full)", PALETTE["navy"]),
            ("ETHUSDT", "L1+L2..L5", "ETH +L2..L5", "#5EEAD4"),
            ("ETHUSDT", "L1+L2..L10", "ETH +L2..L10 (Full)", PALETTE["teal"]),
        ]
        present_specs = [sp for sp in band_specs if sp[0] in sd["by_symbol"]]
        bw = 0.18
        max_lift = 10.0
        min_lift = 0.0
        for s_idx, (sym, bname, lbl, col) in enumerate(present_specs):
            rows = [
                r
                for r in sd["by_symbol"][sym]["horizon_results"]
                if r["model_name"] == "ridge" and r["band_name"] == bname
            ]
            by_h = {int(r["horizon_ms"]): r for r in rows}
            ys = [float(by_h[h]["delta_r2_vs_l1_bps"]) if h in by_h else 0.0 for h in l2_horizons]
            ts = [float(by_h[h]["hac_t_stat"]) if h in by_h else 0.0 for h in l2_horizons]
            max_lift = max(max_lift, max(ys))
            min_lift = min(min_lift, min(ys))
            offs = (s_idx - 0.5 * (len(present_specs) - 1)) * bw
            ax1.bar(hx + offs, ys, width=bw * 0.90, color=col, label=lbl, edgecolor="white")
            if bname == "L1+L2..L10":
                for i, (yv, tv) in enumerate(zip(ys, ts, strict=True)):
                    ax1.text(
                        hx[i] + offs,
                        yv + max(1.2, max_lift * 0.03),
                        f"t={tv:+.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.6,
                        fontweight="bold",
                        color=col,
                    )

        ax1.axhline(0.0, color="#334155", linewidth=0.9)
        ax1.set_xticks(hx)
        ax1.set_xticklabels(h_labels)
        ax1.set_ylim(min(min_lift - 4.0, -5.0), max_lift * 1.28)
        ax1.set_xlabel(f"Forecast Horizon (Execution Latency = {int(sd['latency_ms'])}ms)")
        ax1.set_ylabel(r"Incremental OOS $\Delta R^2$ vs L1-Only (bps of variance)")
        ax1.set_title("A. Multi-Level L2 Depth-Band Lift Over L1 Baseline (Ridge)")
        ax1.legend(loc="upper right", fontsize=8.0, ncol=2)

        # Panel B: Top standardized feature weights at H=1000ms + C++17 Telemetry Summary Box
        ref_sym = l2_syms[0]
        coef_ref = sd["by_symbol"][ref_sym].get("feature_coefficients_1000ms", {})
        all_feats = sorted(coef_ref.keys(), key=lambda f: max(abs(float(sd["by_symbol"][s]["feature_coefficients_1000ms"].get(f, 0.0))) for s in l2_syms), reverse=True)[:8]
        all_feats = list(reversed(all_feats))
        feat_y = np.arange(len(all_feats), dtype=np.float64)
        fh = 0.36
        l2_sym_colors = {"BTCUSDT": PALETTE["navy"], "ETHUSDT": PALETTE["teal"]}
        for s_idx, sym in enumerate(l2_syms[:2]):
            cdict = sd["by_symbol"][sym].get("feature_coefficients_1000ms", {})
            vals = [float(cdict.get(f, 0.0)) for f in all_feats]
            shift = (-0.5 if s_idx == 0 else 0.5) * fh if len(l2_syms) >= 2 else 0.0
            ax2.barh(feat_y + shift, vals, height=fh * 0.90, color=l2_sym_colors.get(sym, PALETTE["indigo"]), label=sym, edgecolor="white")
        ax2.axvline(0.0, color="#334155", linewidth=0.9)
        ax2.set_yticks(feat_y)
        ax2.set_yticklabels(all_feats, fontsize=8.6)
        ax2.set_xlabel("Standardized Ridge Coefficient (bps per 1σ, H=1s)")
        ax2.set_title("B. Dominant L1 & Multi-Level L2 Predictors (H=1s)")
        ax2.legend(loc="lower right", fontsize=8.4)

        tel_text = (
            f"C++17 Real L2 Replay ({sd['source_id'].upper()} 500-lvl)\n"
            f"Events: {int(tel['total_atomic_events']):,d} ({int(tel['total_level_updates'])/1e6:.1f}M lvl upd)\n"
            f"Speed: {float(tel['cpp_levels_per_sec'])/1e6:.2f}M lvl/s ({float(tel['mean_cpp_vs_python_speedup']):.1f}x vs Py)\n"
            f"Parity: 0 diff | Seq gaps: {int(tel['sequence_gaps'])} | Crossed: {int(tel['crossed_book_detections'])}"
        )
        ax2.text(
            0.98,
            0.22,
            tel_text,
            transform=ax2.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.8,
            family="monospace",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.95},
        )

        l2_dates_str = f"{sd['session_dates'][0]} -> {sd['session_dates'][-1]}"
        fig.suptitle(
            f"Study D: Real 500-Level Exchange L2 Order-Book Study via C++17 Engine\n"
            f"{sd['source_id'].upper()} Linear Perpetuals ({', '.join(l2_syms)}) | Purged Cross-Day OOS ({l2_dates_str}, 60s Purge + 60s Embargo)",
            fontsize=12,
            fontweight="bold",
        )
        p6 = figures_dir / "real_l2_multilevel_ofi.png"
        fig.savefig(p6)
        plt.close(fig)
        generated.append(p6.name)

    # -------------------------------------------------------------------------
    # Figure 7 (NEW): Multi-Regime Comparison & Online RLS vs Daily Batch Ridge
    # -------------------------------------------------------------------------
    mr = summary.get("multi_regime")
    if isinstance(mr, Mapping) and mr.get("regimes"):
        reg_map = mr["regimes"]
        reg_ids = list(reg_map.keys())
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), constrained_layout=True)

        # Panel A: Calm vs Volatile 1s OOS R^2 (%) & Realized Volatility contrast across assets
        rx = np.arange(len(symbols))
        rw = 0.34 if len(reg_ids) >= 2 else 0.48
        reg_colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["amber"]]
        max_r2_pct = 1.0
        for r_idx, rid in enumerate(reg_ids[:2]):
            rc = reg_map[rid]
            r_label = rc["label"]
            sa_r = rc.get("study_a") or summary["study_a_horizon_taker"]
            p_lat_r = int(sa_r["primary_latency_ms"])
            r2_vals = []
            rv_vals = []
            for sym in symbols:
                rows = sa_r["symbols"][sym]["decay_surface_holdout"]
                pt_1s = next((pt for pt in rows if int(pt["latency_ms"]) == p_lat_r and int(pt["horizon_ms"]) == 1000), rows[0])
                r2_vals.append(100.0 * float(pt_1s["oos_r2"]))
                rv_vals.append(float(rc["regime_stats"]["by_symbol"][sym]["mean_daily_1m_rv_pct"]))
            max_r2_pct = max(max_r2_pct, max(r2_vals))
            shift = (r_idx - 0.5) * rw if len(reg_ids) >= 2 else 0.0
            bars_r = ax1.bar(rx + shift, r2_vals, width=rw * 0.90, color=reg_colors[r_idx], label=r_label, edgecolor="white")
            for bi, (bar_obj, rv_v) in enumerate(zip(bars_r, rv_vals, strict=True)):
                ax1.text(
                    bar_obj.get_x() + bar_obj.get_width() / 2.0,
                    bar_obj.get_height() + max(0.15, max_r2_pct * 0.025),
                    f"{r2_vals[bi]:.2f}%\n(RV {rv_v:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color=reg_colors[r_idx],
                )

        ax1.set_xticks(rx)
        ax1.set_xticklabels(symbols)
        ax1.set_ylim(0.0, max_r2_pct * 1.32)
        ax1.set_ylabel("Untouched Holdout 1s OOS $R^2$ (%, L=25ms)")
        ax1.set_title("A. Multi-Regime Predictability & Daily 1m Realized Volatility")
        ax1.legend(loc="upper right", fontsize=8.3)

        # Panel B: Strictly Causal Online RLS vs Daily Batch Ridge across Half-Lives (3-Asset Mean ΔMSE %)
        first_rls = reg_map[reg_ids[0]].get("online_rls") or summary["study_a_online_rls"]
        hls = [float(h) for h in first_rls["half_lives_sec"]]
        hx_rls = np.arange(len(hls))
        hl_labels = [_fmt_hl_label(h) for h in hls]
        markers_r = ["o", "s", "^"]
        all_dmse: list[float] = []
        for r_idx, rid in enumerate(reg_ids[:2]):
            rc = reg_map[rid]
            rls_block = rc.get("online_rls") or summary["study_a_online_rls"]
            mean_dmse: list[float] = []
            mean_t: list[float] = []
            for hl in hls:
                d_list: list[float] = []
                t_list: list[float] = []
                for sym in symbols:
                    if sym not in rls_block["symbols"]:
                        continue
                    ho_rls_list = rls_block["symbols"][sym]["holdout"]["online_rls"]
                    match = next((m for m in ho_rls_list if m.get("half_life_seconds") is not None and abs(float(m["half_life_seconds"]) - hl) < 1e-6), None)
                    if match is not None:
                        d_list.append(float(match["mse_improvement_pct"]))
                        if match.get("mse_improvement_hac"):
                            t_list.append(float(match["mse_improvement_hac"]["t_stat"]))
                mean_dmse.append(float(np.mean(d_list)) if d_list else 0.0)
                mean_t.append(float(np.mean(t_list)) if t_list else 0.0)
            all_dmse.extend(mean_dmse)
            col = reg_colors[r_idx]
            ax2.plot(
                hx_rls,
                mean_dmse,
                marker=markers_r[r_idx],
                linewidth=2.3,
                markersize=6.5,
                color=col,
                label=rc["label"],
            )
            for i, (dv, tv) in enumerate(zip(mean_dmse, mean_t, strict=True)):
                dy = 12 if r_idx == 0 else -28
                ax2.annotate(
                    f"{dv:+.2f}%\n(t={tv:+.1f})",
                    xy=(hx_rls[i], dv),
                    xytext=(0, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color=col,
                )

        ax2.axhline(0.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.3, label="Daily Batch Ridge Baseline (0.0%)")
        ax2.set_xticks(hx_rls)
        ax2.set_xticklabels(hl_labels)
        if all_dmse:
            lo_y = min(min(all_dmse) - 0.28, -0.28)
            hi_y = max(max(all_dmse) + 0.26, 0.28)
            ax2.set_ylim(lo_y, hi_y)
        ax2.set_xlabel("Online RLS Exponential Forgetting Half-Life")
        ax2.set_ylabel("Holdout OOS MSE Improvement vs Daily Batch Ridge (%)")
        ax2.set_title("B. Strictly Causal Delayed-Release Online RLS vs Batch Ridge")
        ax2.legend(loc="lower right", fontsize=8.0)

        reg_sub = " vs ".join(
            f"{reg_map[rid]['label'].split(' (')[0]} ({reg_map[rid]['dev_dates'][0]}..{reg_map[rid]['holdout_dates'][-1]})"
            for rid in reg_ids[:2]
        )
        fig.suptitle(
            f"Multi-Regime Robustness & Causal Online RLS Adaptation (20 Full 24h UTC Days)\n{reg_sub}",
            fontsize=11.8,
            fontweight="bold",
        )
        p7 = figures_dir / "multi_regime_rls.png"
        fig.savefig(p7)
        plt.close(fig)
        generated.append(p7.name)

    # -------------------------------------------------------------------------
    # Figure 8 (NEW): Study E — Multi-Asset Beta-Neutral Portfolio MM & Hedging
    # -------------------------------------------------------------------------
    se = summary.get("study_e_portfolio_mm")
    if isinstance(se, Mapping) and se.get("modes") and se.get("plot_series"):
        modes_dict = se["modes"]
        ps = se["plot_series"]
        cfg_e = se["config"]
        betas = se["causal_betas"]["betas"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), constrained_layout=True)
        mode_styles = {
            "isolated_mm": ("Isolated MM (Per-Asset)", PALETTE["crimson"], "-", 1.7),
            "portfolio_beta_skew_mm": ("Portfolio Beta-Skew MM", PALETTE["amber"], "-", 2.0),
            "portfolio_btc_hedge_mm": ("Portfolio BTC-Hedged MM", PALETTE["teal"], "-", 2.1),
        }

        for mkey, (lbl, col, ls, lw) in mode_styles.items():
            if mkey not in ps:
                continue
            hrs = ps[mkey]["elapsed_hours"]
            delta_series_k = [v / 1e3 for v in ps[mkey]["net_beta_delta_usd"]]
            dd_series_k = [-v / 1e3 for v in ps[mkey]["drawdown_usd"]]
            ax1.plot(hrs, delta_series_k, label=lbl, color=col, linestyle=ls, linewidth=lw, alpha=0.92)
            ax2.plot(hrs, dd_series_k, label=lbl, color=col, linestyle=ls, linewidth=lw, alpha=0.92)

        trig_k = float(cfg_e["hedge_trigger_usd"]) / 1e3
        ax1.axhline(trig_k, color=PALETTE["navy"], linestyle="--", linewidth=1.2, alpha=0.75, label=f"BTC Hedge Band (±${trig_k:.0f}k)")
        ax1.axhline(-trig_k, color=PALETTE["navy"], linestyle="--", linewidth=1.2, alpha=0.75, label="_nolegend_")
        ax1.axhline(0.0, color="#64748B", linewidth=0.8, alpha=0.6)
        y1_lo, y1_hi = ax1.get_ylim()
        ax1.set_ylim(y1_lo, y1_hi + 0.22 * (y1_hi - y1_lo))
        ax1.set_xlabel("Untouched Holdout Elapsed Time (Hours)")
        ax1.set_ylabel("Portfolio Net BTC-Equivalent Beta Delta ($k)")
        beta_str = ", ".join(f"β_{s[:3]}={float(b):.2f}" for s, b in sorted(betas.items()))
        ax1.set_title(f"A. Live Net Beta Delta (30m Grid; {beta_str})")
        ax1.legend(loc="upper right", fontsize=8.0, ncol=2)

        ax2.axhline(0.0, color="#64748B", linewidth=0.8, alpha=0.6)
        ax2.set_xlabel("Untouched Holdout Elapsed Time (Hours)")
        ax2.set_ylabel("Portfolio Equity Drawdown from Peak ($k)")
        ax2.set_title("B. Portfolio Drawdown & Hedge Cost vs Variance Reduction")
        ax2.legend(loc="lower left", fontsize=8.2)

        # Clean summary metrics inset in Panel B (exact tick-level peaks)
        lines = ["Mode     | Peak Δ  | MaxDD   | HrVarRed | HedgeCost"]
        for mkey, short_name in [
            ("isolated_mm", "Isolated"),
            ("portfolio_beta_skew_mm", "BetaSkew"),
            ("portfolio_btc_hedge_mm", "BTCHedge"),
        ]:
            if mkey not in modes_dict:
                continue
            md = modes_dict[mkey]
            pk_k = float(md["peak_abs_net_beta_delta_usd"]) / 1e3
            dd_k = float(md["portfolio_max_drawdown_usd"]) / 1e3
            vr = md.get("pnl_variance_reduction_pct")
            vr_s = f"{float(vr):+7.1f}%" if vr is not None and mkey != "isolated_mm" else "    base"
            hc_k = float(md["total_hedge_cost_usd"]) / 1e3
            lines.append(f"{short_name:<8} | ${pk_k:5.1f}k | ${dd_k:5.1f}k | {vr_s:>8} |  ${hc_k:5.2f}k")
        ax2.text(
            0.98,
            0.97,
            "\n".join(lines),
            transform=ax2.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            family="monospace",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.95},
        )

        ho_dates_e = se["holdout_dates"]
        fig.suptitle(
            f"Study E: Synchronized Multi-Asset Beta-Neutral Portfolio MM & BTC-Perp Hedging\n"
            f"BTCUSDT + ETHUSDT + SOLUSDT | L={int(cfg_e['order_latency_ms'])}ms, Hedge Fee={float(cfg_e['hedge_taker_fee_bps']):.1f} bps | "
            f"Untouched Holdout: {ho_dates_e[0]}..{ho_dates_e[-1]}",
            fontsize=11.8,
            fontweight="bold",
        )
        p8 = figures_dir / "portfolio_mm_hedging.png"
        fig.savefig(p8)
        plt.close(fig)
        generated.append(p8.name)

    # -------------------------------------------------------------------------
    # Figure 9: Study F — Two-Horizon Dislocation Alpha, Hybrid FIFO Unwind & MM Profitability Boundary
    # -------------------------------------------------------------------------
    sf = summary.get("study_f_dislocation_alpha")
    qr_front = (summary.get("study_b2_mm_frontier") or {}).get("queue_rebate_frontier")
    if isinstance(sf, Mapping) and sf.get("pooled_holdout"):
        pooled_f = sf["pooled_holdout"]
        bh_p = (sf.get("bh_fdr_pooled") or {}).get("cells", {})
        taker_fees_f = [float(f) for f in sf.get("taker_fee_tiers_bps", [0.5, 1.0, 1.7, 2.0])]

        has_qr = isinstance(qr_front, Mapping) and bool(qr_front.get("regimes"))
        n_cols = 3 if has_qr else 2
        fig, axes = plt.subplots(1, n_cols, figsize=(17.2 if has_qr else 13.2, 5.5), constrained_layout=True)
        ax1, ax2 = axes[0], axes[1]

        x_idx = np.arange(len(taker_fees_f))
        series_defs = [
            ("hysteresis_taker", 0.0, "Hysteresis 60s Pure Taker (2c)", PALETTE["amber"], "s", "--"),
            ("timed_taker", 0.0, "+1s Timing Gate Pure Taker (2c)", PALETTE["indigo"], "o", "-"),
            ("timed_hybrid", 0.0, "+FIFO Passive Unwind (0.0bp maker)", PALETTE["teal"], "D", "-"),
            ("timed_hybrid", -0.2, "+FIFO Passive Unwind (-0.2bp rebate)", PALETTE["navy"], "^", "-"),
        ]
        all_y_a: list[float] = [0.0]
        for m_key, mk_f, lbl, col, mk, ls in series_defs:
            m_map = pooled_f.get(m_key, {})
            ys_f: list[float] = []
            rej_list: list[bool] = []
            valid_line = True
            for tf in taker_fees_f:
                fkey = f"taker_{tf:.1f}_maker_{mk_f:+.1f}"
                if fkey not in m_map:
                    valid_line = False
                    break
                ys_f.append(float(m_map[fkey]["portfolio_net_bps"]))
                rej_list.append(bool(bh_p.get(f"pooled:{m_key}:{fkey}", {}).get("rejected", False)))
            if not valid_line:
                continue
            all_y_a.extend(ys_f)
            ax1.plot(x_idx, ys_f, marker=mk, linestyle=ls, linewidth=2.2, markersize=6.5, color=col, label=lbl)
            for xi, yv, rej in zip(x_idx, ys_f, rej_list, strict=True):
                if rej and yv > 0.0:
                    ax1.scatter([xi], [yv], s=115, facecolors="none", edgecolors=col, linewidths=1.5, zorder=5)

        ax1.axhline(0.0, color=PALETTE["crimson"], linestyle=":", linewidth=1.4, label="Breakeven (0 bps; Study A 5s = 0/48)")
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels([f"{tf:.1f} bp" for tf in taker_fees_f])
        y_lo_a, y_hi_a = min(all_y_a), max(all_y_a)
        pad_a = max(15.0, 0.18 * (y_hi_a - y_lo_a))
        ax1.set_ylim(y_lo_a - pad_a, y_hi_a + pad_a * 1.45)
        ax1.set_xlabel("One-Way Taker Fee Tier (bps)")
        ax1.set_ylabel("Pooled 6-Day Holdout Net Return (bps)")
        ax1.set_title("A. Monotonic Ablation (Rings = BH-FDR Pass)", fontsize=10.5)
        ax1.legend(loc="upper right", fontsize=7.6)

        eq_curves = [
            ("hysteresis_taker", 1.0, 0.0, "Hysteresis Taker (1.0bp)", PALETTE["amber"], "--"),
            ("timed_taker", 1.0, 0.0, "+1s Timed Taker (1.0bp)", PALETTE["indigo"], "-."),
            ("timed_hybrid", 1.0, 0.0, "Timed Hybrid (1.0bp / 0.0bp)", PALETTE["teal"], "-"),
            ("timed_hybrid", 2.0, 0.0, "Timed Hybrid (2.0bp / 0.0bp)", PALETTE["navy"], "-"),
        ]
        calm_reg = (sf.get("regimes") or {}).get("calm_2023q3", {})  # The pooled hours run in calendar order.
        calm_h_count = 0
        if calm_reg:
            ch_sample = (calm_reg.get("holdout_modes") or {}).get("timed_hybrid", {}).get("taker_1.0_maker_+0.0", {})
            calm_h_count = len(ch_sample.get("hourly_pnl_bps", []))
        for m_key, tf, mk_f, lbl, col, ls in eq_curves:
            fkey = f"taker_{tf:.1f}_maker_{mk_f:+.1f}"
            cell = pooled_f.get(m_key, {}).get(fkey)
            if not cell or not cell.get("hourly_pnl_bps"):
                continue
            hr_vals = np.asarray(cell["hourly_pnl_bps"], dtype=np.float64)
            cum = np.cumsum(hr_vals)
            hrs = np.arange(1, len(cum) + 1)
            t_val = float(cell["hourly_hac"]["t_stat"])
            ax2.plot(hrs, cum, linestyle=ls, linewidth=2.0, color=col, label=f"{lbl} ({cum[-1]:+.0f}bp, t={t_val:+.2f})")

        if 0 < calm_h_count < 200:
            ax2.axvline(calm_h_count, color="#64748B", linestyle=":", linewidth=1.2)
            ax2.text(
                calm_h_count + 2.0,
                0.08,
                "Calm → Volatile\nHoldout",
                transform=ax2.get_xaxis_transform(),
                va="bottom",
                fontsize=7.8,
                color="#475569",
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.9},
            )
        ax2.axhline(0.0, color="#64748B", linewidth=0.9, alpha=0.7)
        ax2.set_xlabel("Untouched Holdout Elapsed Hours (6 Full 24h UTC Days)")
        ax2.set_ylabel("Cumulative Equal-Weight Portfolio Return (bps)")
        ax2.set_title("B. Untouched Holdout Equity (L=25ms)", fontsize=10.5)
        ax2.legend(loc="upper left", fontsize=7.6)

        if has_qr:
            assert isinstance(qr_front, Mapping)
            ax3 = axes[2]
            qr_regs = qr_front["regimes"]
            pick_reg = "calm_2023q3" if "calm_2023q3" in qr_regs else next(iter(qr_regs.keys()))
            pick_sym = "BTCUSDT" if "BTCUSDT" in qr_regs[pick_reg]["symbols"] else next(iter(qr_regs[pick_reg]["symbols"].keys()))
            sym_fr = qr_regs[pick_reg]["symbols"][pick_sym]
            q_scales_f = [float(q) for q in qr_front["queue_scales"]]
            m_fees_f = [float(f) for f in qr_front["maker_fee_tiers_bps"]]
            mat = np.zeros((len(q_scales_f), len(m_fees_f)), dtype=np.float64)
            be_list: list[float] = []
            for ri, pt in enumerate(sym_fr["points"]):
                be_list.append(float(pt["breakeven_maker_fee_bps"]))
                for ci, mf in enumerate(m_fees_f):
                    mat[ri, ci] = float(pt["net_pnl_bps_by_fee"][rebate_fee_key(mf)])
            vmax = max(0.35, float(np.max(np.abs(mat))))
            im = ax3.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
            ax3.set_xticks(np.arange(len(m_fees_f)))
            ax3.set_xticklabels([rebate_fee_key(f) for f in m_fees_f], fontsize=8.0)
            ax3.set_yticks(np.arange(len(q_scales_f)))
            ax3.set_yticklabels([f"q={q:.2f}\n(BE {be:+.2f})" for q, be in zip(q_scales_f, be_list, strict=True)], fontsize=7.8)
            for ri in range(len(q_scales_f)):
                for ci in range(len(m_fees_f)):
                    val = mat[ri, ci]
                    txt_col = "#0F172A" if abs(val) < 0.65 * vmax else "white"
                    ax3.text(ci, ri, f"{val:+.2f}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=txt_col)
            cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
            cbar.set_label("Net PnL (bps / turnover)", fontsize=8.0)
            ax3.set_xlabel("Maker Fee / Rebate Tier (bps)")
            reg_short = qr_regs[pick_reg]["label"].split(" (")[0].replace(" Range-Bound Regime", "")
            ax3.set_title(f"C. Passive MM Breakeven ({pick_sym}, {reg_short})", fontsize=10.5)

        fig.suptitle(
            "Study F: Two-Horizon Dislocation Alpha on 6 Holdout Days (Not Replicated on 292 Other Days) & MM Queue Boundary\n"
            "Dev-Calibrated Thresholds | Exact L=25ms Raw Ticks | Untouched Holdout Across Volatile (Mar 2024) + Calm (Aug 2023)",
            fontsize=11.4,
            fontweight="bold",
        )
        p9 = figures_dir / "dislocation_alpha_hybrid.png"
        fig.savefig(p9)
        plt.close(fig)
        generated.append(p9.name)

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
    workers: int = 1,
) -> dict[str, Any]:
    """Execute the full reproducible Phase-2 microstructure study from a YAML config file."""
    t_start = time.perf_counter()
    raw_config = config_path.read_bytes()
    config_sha256 = hashlib.sha256(raw_config).hexdigest()
    cfg: dict[str, Any] = yaml.safe_load(raw_config)
    root = base_dir.resolve() if base_dir is not None else REPO_ROOT

    raw_root = _resolve_path(cfg["paths"]["raw_data_dir"], root)
    processed_root = _resolve_path(cfg["paths"]["processed_data_dir"], root)
    default_summary, default_figures, holdout_manifest_path = _study_outputs(cfg, root, fast)
    summary_path = output_summary or default_summary
    figs_path = figures_dir or default_figures

    mode = "fast" if fast else "full"
    regimes = _extract_regimes(cfg, mode)
    primary_regime_id = "volatile_2024q1" if "volatile_2024q1" in regimes else next(iter(regimes.keys()))
    primary_dev = regimes[primary_regime_id]["dev_dates"]
    primary_holdout = regimes[primary_regime_id]["holdout_dates"]

    all_dates_union: list[str] = []
    for rinfo in regimes.values():
        all_dates_union.extend(rinfo["dev_dates"])
        all_dates_union.extend(rinfo["holdout_dates"])
    all_dates_union = sorted(set(all_dates_union))

    # 1. Verify / download raw archives & record SHA-256 manifest across all regimes.
    provenance = ensure_archives(cfg, dates=all_dates_union, raw_root=raw_root, skip_download=skip_download)

    holdout_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_payload = {
        "study_name": cfg["study_name"],
        "mode": mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_regime": primary_regime_id,
        "dev_dates": primary_dev,
        "holdout_dates": primary_holdout,
        "regimes": {
            rid: {"label": rinfo["label"], "dev_dates": rinfo["dev_dates"], "holdout_dates": rinfo["holdout_dates"]}
            for rid, rinfo in regimes.items()
        },
        "config_sha256": config_sha256,
        "input_manifest_sha256": provenance["manifest_sha256"],
        "archive_count": provenance["file_count"],
        "total_bytes": provenance["total_bytes"],
    }
    holdout_manifest_path.write_text(json.dumps(holdout_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 2. Build / load daily causal feature & target caches across all regimes.
    raw_stats_all = build_or_load_daily_caches(
        cfg,
        dates=all_dates_union,
        raw_root=raw_root,
        processed_root=processed_root,
        recompute=recompute_features,
        archive_sha256={item["key"]: item["sha256"] for item in provenance["files"]},
    )

    symbols = list(cfg["universe"]["symbols"])
    multi_regime_out: dict[str, Any] = {}
    primary_study_a: dict[str, Any] = {}
    primary_study_a_rls: dict[str, Any] = {}
    primary_study_b: dict[str, Any] = {}
    primary_study_c: dict[str, Any] = {}

    for reg_id, rinfo in regimes.items():
        r_dev = rinfo["dev_dates"]
        r_ho = rinfo["holdout_dates"]
        r_all = r_dev + r_ho
        is_primary = reg_id == primary_regime_id

        reg_stats = _compute_regime_stats(processed_root, symbols, r_all)
        st_a = run_study_a(cfg, processed_root=processed_root, dev_dates=r_dev, holdout_dates=r_ho, regime_tag=reg_id)
        st_rls = run_study_a_online_rls(
            cfg, processed_root=processed_root, dev_dates=r_dev, holdout_dates=r_ho, regime_tag=reg_id
        )
        st_b = run_study_b(
            cfg,
            raw_root=raw_root,
            processed_root=processed_root,
            dev_dates=r_dev,
            holdout_dates=r_ho,
            include_dev_wf=is_primary,
            include_stress_latencies=is_primary,
            regime_tag=reg_id,
        )
        st_c = run_study_c(cfg, processed_root=processed_root, dev_dates=r_dev, holdout_dates=r_ho, regime_tag=reg_id)

        if is_primary:
            primary_study_a = st_a
            primary_study_a_rls = st_rls
            primary_study_b = st_b
            primary_study_c = st_c
            multi_regime_out[reg_id] = {
                "label": rinfo["label"],
                "rationale": rinfo["rationale"],
                "dev_dates": r_dev,
                "holdout_dates": r_ho,
                "regime_stats": reg_stats,
                "study_ref": "top_level",
            }
        else:
            multi_regime_out[reg_id] = {
                "label": rinfo["label"],
                "rationale": rinfo["rationale"],
                "dev_dates": r_dev,
                "holdout_dates": r_ho,
                "regime_stats": reg_stats,
                "study_a": st_a,
                "online_rls": st_rls,
                "study_b": st_b,
                "study_c": st_c,
            }

    # 3. Study B2: Event-driven alpha, queue-preserving hysteresis, latency frontier & Pareto sweep.
    study_b2 = run_study_b2_mm_frontier(
        cfg,
        raw_root=raw_root,
        processed_root=processed_root,
        dev_dates=primary_dev,
        holdout_dates=primary_holdout,
        workers=workers,
    )
    qr_frontier = run_queue_rebate_frontier(cfg, raw_root=raw_root, regimes=regimes, workers=workers)
    if study_b2 is not None and qr_frontier is not None:
        study_b2["queue_rebate_frontier"] = qr_frontier

    # 4. Study D: Real multi-level exchange L2 study wired through C++17 engine.
    study_d = run_study_d_real_l2(
        cfg,
        root=root,
        raw_root=raw_root,
        skip_download=skip_download,
        recompute=recompute_features,
        fast=fast,
    )

    # 5. Study E: Multi-asset beta-neutral portfolio MM & BTC hedging (primary + optional calm holdout).
    study_e = run_study_e_portfolio_mm(
        cfg,
        raw_root=raw_root,
        processed_root=processed_root,
        dev_dates=primary_dev,
        holdout_dates=primary_holdout,
        study_b_result=primary_study_b,
        workers=workers,
        regime_tag=primary_regime_id,
    )
    if study_e is not None and "calm_2023q3" in regimes:
        calm_info = regimes["calm_2023q3"]
        study_e_calm = run_study_e_portfolio_mm(
            cfg,
            raw_root=raw_root,
            processed_root=processed_root,
            dev_dates=calm_info["dev_dates"],
            holdout_dates=calm_info["holdout_dates"],
            study_b_result=multi_regime_out["calm_2023q3"]["study_b"],
            workers=workers,
            regime_tag="calm_2023q3",
        )
        if study_e_calm is not None:
            multi_regime_out["calm_2023q3"]["study_e_portfolio_mm"] = study_e_calm

    # 5b. Study F: Two-Horizon Dislocation Alpha & Hybrid Taker-Entry / FIFO Passive-Unwind.
    study_f = run_study_f_dislocation_alpha(
        cfg,
        raw_root=raw_root,
        processed_root=processed_root,
        regimes=regimes,
    )

    # 6. C++17 L2 Engine Benchmark.
    cpp_cfg = cfg["cpp_benchmark"]
    cpp_bench = benchmark_l2_replay(
        num_events=int(cpp_cfg["n_events"]),
        depth=20,
        ofi_levels=5,
        seed=int(cpp_cfg["seed"]),
        inject_faults=True,
        include_depth_scaling=include_depth_scaling,
    ).to_dict()

    compact_checksums = {item["key"]: item["sha256"] for item in provenance["files"]}
    total_dev_days = sum(len(r["dev_dates"]) for r in regimes.values())
    total_ho_days = sum(len(r["holdout_dates"]) for r in regimes.values())

    summary: dict[str, Any] = _sanitize_json(
        {
            "metadata": {
                "study_name": cfg["study_name"],
                "mode": mode,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "symbols": symbols,
                "primary_regime": primary_regime_id,
                "dev_dates": primary_dev,
                "holdout_dates": primary_holdout,
                "total_days": len(all_dates_union),
                "total_dev_days": total_dev_days,
                "total_holdout_days": total_ho_days,
                "regime_ids": list(regimes.keys()),
                "date_rationale": regimes[primary_regime_id]["rationale"],
                "decision_grid_ms": int(cfg["sampling"]["decision_grid_ms"]),
                "elapsed_seconds": round(time.perf_counter() - t_start, 2),
                "archive_count": provenance["file_count"],
                "total_archive_bytes": provenance["total_bytes"],
                "config_sha256": config_sha256,
                "input_manifest_sha256": provenance["manifest_sha256"],
                "checksums_verified": provenance["checksums_verified"],
                "raw_volume_by_symbol": raw_stats_all,
            },
            "study_a_horizon_taker": primary_study_a,
            "study_a_online_rls": primary_study_a_rls,
            "study_b_market_making": primary_study_b,
            "study_b2_mm_frontier": study_b2,
            "study_c_cross_asset": primary_study_c,
            "study_d_real_l2": study_d,
            "study_e_portfolio_mm": study_e,
            "study_f_dislocation_alpha": study_f,
            "multi_regime": {
                "primary_regime": primary_regime_id,
                "regimes": multi_regime_out,
            },
            "cpp_benchmark": cpp_bench,
            "input_archive_sha256": compact_checksums,
        }
    )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    figures = generate_all_figures(summary, figs_path)
    summary["metadata"]["figures"] = figures
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[done] Study summary written to {summary_path} ({summary_path.stat().st_size / 1024:.1f} KB); figures={figures}",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the reproducible real-market microstructure study.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Study YAML config path.")
    parser.add_argument("--fast", action="store_true", help="Run bounded fast reproduction subset inside dev windows.")
    parser.add_argument("--skip-download", action="store_true", help="Fail if any archive is missing from local cache.")
    parser.add_argument("--recompute-features", action="store_true", help="Ignore cached feature/target parquets.")
    parser.add_argument("--figures-only", action="store_true", help="Regenerate figures from existing summary JSON.")
    parser.add_argument(
        "--update-study-f",
        action="store_true",
        help="Run Study F & passive MM queue-rebate frontier, merge into existing summary JSON, and regenerate figures.",
    )
    parser.add_argument("--workers", type=int, default=3, help="Parallel worker processes for heavy holdout day sweeps.")
    parser.add_argument("--output-summary", type=Path, default=None, help="Override summary JSON destination.")
    parser.add_argument("--figures-dir", type=Path, default=None, help="Override figures output directory.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.figures_only or args.update_study_f:
        raw_config = args.config.read_bytes()
        cfg = yaml.safe_load(raw_config)
        default_summary, default_figures, _ = _study_outputs(cfg, REPO_ROOT, args.fast)
        summary_path = args.output_summary or default_summary
        figs_path = args.figures_dir or default_figures
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        mode = "fast" if args.fast else "full"
        if args.figures_only:
            if summary["metadata"]["mode"] != mode:
                raise ValueError("Study mode differs from the saved summary")
            figs = generate_all_figures(summary, figs_path)
            print(f"[figures-only] Regenerated {figs} in {figs_path}")
            return 0

        regimes = _extract_regimes(cfg, mode)
        _check_refresh(summary, mode, regimes, hashlib.sha256(raw_config).hexdigest())
        raw_root = _resolve_path(cfg["paths"]["raw_data_dir"], REPO_ROOT)
        processed_root = _resolve_path(cfg["paths"]["processed_data_dir"], REPO_ROOT)
        qr_frontier = run_queue_rebate_frontier(cfg, raw_root=raw_root, regimes=regimes, workers=max(1, int(args.workers)))
        if qr_frontier is not None and isinstance(summary.get("study_b2_mm_frontier"), dict):
            summary["study_b2_mm_frontier"]["queue_rebate_frontier"] = _sanitize_json(qr_frontier)
        study_f = run_study_f_dislocation_alpha(
            cfg,
            raw_root=raw_root,
            processed_root=processed_root,
            regimes=regimes,
        )
        summary["study_f_dislocation_alpha"] = _sanitize_json(study_f)
        summary["metadata"]["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        figs = generate_all_figures(summary, figs_path)
        summary["metadata"]["figures"] = figs
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[update-study-f] Updated {summary_path} ({summary_path.stat().st_size / 1024:.1f} KB); figures={figs}")
        return 0

    run_study_from_config(
        args.config,
        fast=args.fast,
        skip_download=args.skip_download,
        recompute_features=args.recompute_features,
        output_summary=args.output_summary,
        figures_dir=args.figures_dir,
        workers=max(1, int(args.workers)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
