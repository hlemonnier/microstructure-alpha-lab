"""Command-line interface for Microstructure Alpha Lab."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import polars as pl

from lob_forge.binance_vision import archive_key, download_archive, iter_dates, sha256_file
from lob_forge.cpp_book import CppOrderBook, benchmark_l2_replay
from lob_forge.data_pipeline import (
    BASE_FEATURE_COLS,
    OFI_NORM_MODES,
    OfiNormMode,
    add_cross_asset_features,
    attach_target,
    build_microstructure_features,
    compute_forward_target,
    read_agg_trades,
    read_book_ticker,
)
from lob_forge.data_sources import NormalizedL2Row, normalize_l2_row
from lob_forge.l2_replay import (
    DEFAULT_OFI_LEVELS,
    DEFAULT_PRICE_SCALE,
    DEFAULT_SIZE_SCALE,
    L2ErrorCode,
    L2EventType,
    L2Side,
    iter_l2_events,
)
from lob_forge.market_maker import (
    AlphaSignalStream,
    MarketMakerConfig,
    RawTickStream,
    compare_mm_strategies,
    prepare_tick_stream,
)
from lob_forge.models import (
    AlphaBackend,
    PurgedWalkForwardCV,
    analyze_horizon_latency_decay,
    decay_results_to_dataframe,
    run_purged_taker_walk_forward,
)


def _parse_int_list(raw: str) -> list[int]:
    values = [int(token.strip()) for token in raw.split(",") if token.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list of integers")
    return values


def _parse_float_list(raw: str) -> list[float]:
    values = [float(token.strip()) for token in raw.split(",") if token.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list of floats")
    return values


def _parse_str_list(raw: str) -> list[str]:
    values = [token.strip() for token in raw.split(",") if token.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list of strings")
    return values


def _read_table(path: Path) -> pl.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path)


def _write_table(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.write_parquet(path)
    else:
        df.write_csv(path)


def _write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _select_feature_cols(df: pl.DataFrame) -> list[str]:
    base = [col for col in BASE_FEATURE_COLS if col in df.columns]
    extra = [
        col
        for col in df.columns
        if col.startswith(("spot_", "btc_", "eth_", "sol_")) and col not in base
    ]
    cols = base + extra
    if not cols:
        raise ValueError("Input feature table contains no recognized microstructure feature columns")
    return cols


def _cmd_fetch(args: argparse.Namespace) -> int:
    end_date = args.end_date or args.start_date
    dates = list(iter_dates(args.start_date, end_date))
    records: list[dict[str, Any]] = []
    for day in dates:
        key = archive_key(
            market=args.market,
            frequency="daily",
            dataset=args.dataset,
            symbol=args.symbol,
            date_value=day,
        )
        dest = download_archive(
            market=args.market,
            frequency="daily",
            dataset=args.dataset,
            symbol=args.symbol,
            date_value=day,
            root=args.root,
            overwrite=args.overwrite,
            verify_checksum=not args.no_verify_checksum,
        )
        records.append(
            {
                "date": day,
                "key": key,
                "path": str(dest),
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }
        )
    payload = {
        "market": args.market,
        "dataset": args.dataset,
        "symbol": args.symbol.upper(),
        "files_downloaded": len(records),
        "total_bytes": sum(item["bytes"] for item in records),
        "files": records,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Fetched {len(records)} {args.market}/{args.dataset} archive(s) for {args.symbol.upper()} "
            f"({payload['total_bytes'] / 1e6:.2f} MB)"
        )
    return 0


def _cmd_build_features(args: argparse.Namespace) -> int:
    quotes = read_book_ticker(args.quotes)
    trades = read_agg_trades(args.trades) if args.trades is not None else None
    ofi_norm = cast(OfiNormMode, args.ofi_norm)
    df = build_microstructure_features(
        quotes,
        trades,
        grid_ms=args.grid_ms,
        max_quote_age_ms=args.max_quote_age_ms,
        ofi_normalization=ofi_norm,
    )
    if args.spot_trades is not None or args.peer_quotes is not None:
        spot_trades = read_agg_trades(args.spot_trades) if args.spot_trades is not None else None
        peer_quotes = read_book_ticker(args.peer_quotes) if args.peer_quotes is not None else None
        peer_trades = read_agg_trades(args.peer_trades) if args.peer_trades is not None else None
        df = add_cross_asset_features(
            df,
            spot_trades=spot_trades,
            peer_quotes=peer_quotes,
            peer_trades=peer_trades,
            peer_prefix=args.peer_prefix,
            delay_ms=args.delay_ms,
            max_quote_age_ms=args.max_quote_age_ms,
        )
    if args.source_date is not None:
        df = df.with_columns(pl.lit(args.source_date).alias("source_date"))
    if args.horizon_ms is not None:
        d_ts = np.asarray(df["decision_time_ms"].to_numpy(), dtype=np.int64)
        target = compute_forward_target(
            d_ts,
            quotes,
            latency_ms=args.latency_ms,
            horizon_ms=args.horizon_ms,
            min_tick=args.min_tick,
            compute_labels=True,
        )
        df = attach_target(df, target)

    _write_table(df, args.output)
    payload = {
        "rows": df.height,
        "columns": len(df.columns),
        "stale_rows": int(df["is_stale"].sum()) if "is_stale" in df.columns else 0,
        "output": str(args.output),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Built {payload['rows']:,d} feature rows x {payload['columns']} columns "
            f"(stale={payload['stale_rows']:,d}) -> {args.output}"
        )
    return 0


def _cmd_horizon_decay(args: argparse.Namespace) -> int:
    features_df = _read_table(args.features)
    quotes = read_book_ticker(args.quotes)
    feature_cols = _select_feature_cols(features_df)
    points = analyze_horizon_latency_decay(
        features_df,
        quotes,
        feature_cols,
        horizons_ms=args.horizons_ms,
        latencies_ms=args.latencies_ms,
        train_frac=args.train_frac,
        ridge_alpha=args.ridge_alpha,
        embargo_ms=args.embargo_ms,
        min_tick=args.min_tick,
        compute_decomposition=not args.no_decomposition,
    )
    records = [asdict(pt) for pt in points]
    if args.output is not None:
        if args.output.suffix.lower() == ".json":
            _write_json(records, args.output)
        else:
            _write_table(decay_results_to_dataframe(points), args.output)

    if args.json:
        print(json.dumps(records, indent=2, sort_keys=True))
    else:
        print(f"{'L(ms)':>6} {'H(ms)':>7} {'R2':>9} {'Spearman':>9} {'DecSpd(bps)':>12} {'TakerGr(bps)':>13}")
        for pt in points:
            print(
                f"{pt.latency_ms:6d} {pt.horizon_ms:7d} {pt.oos_r2:9.5f} "
                f"{pt.spearman_ic:9.4f} {pt.decile_spread_bps:12.4f} {pt.decile_taker_gross_bps:13.4f}"
            )
    return 0


def _cmd_backtest_taker(args: argparse.Namespace) -> int:
    df = _read_table(args.features)
    if "is_stale" in df.columns:
        df = df.filter(~pl.col("is_stale"))
    if "source_date" not in df.columns:
        df = df.with_columns(
            pl.from_epoch(pl.col("decision_time_ms"), time_unit="ms").dt.strftime("%Y-%m-%d").alias("source_date")
        )
    feature_cols = _select_feature_cols(df)
    splitter = PurgedWalkForwardCV(purge_ms=args.purge_ms, embargo_ms=args.embargo_ms)
    date_list = [str(v) for v in df["source_date"].to_list()]
    unique_dates = sorted(set(date_list))
    ts_arr = np.asarray(df["decision_time_ms"].to_numpy(), dtype=np.int64)
    end_arr = np.asarray(df["exit_ts_ms"].to_numpy(), dtype=np.int64)
    if len(unique_dates) >= 3:
        folds = splitter.split_by_dates(
            date_list,
            timestamps_ms=ts_arr,
            label_end_ms=end_arr,
            min_train_days=max(1, len(unique_dates) - 2),
            val_days=1,
            test_days=1,
        )
    else:
        n_rows = df.height
        train_sz = max(20, int(n_rows * 0.5))
        val_sz = max(10, int(n_rows * 0.2))
        test_sz = max(10, n_rows - train_sz - val_sz)
        folds = splitter.split_by_rows(
            n_rows,
            train_size=train_sz,
            validation_size=val_sz,
            test_size=test_sz,
            prediction_horizon_rows=5,
            embargo_rows=2,
        )

    summaries = run_purged_taker_walk_forward(
        df,
        feature_cols,
        folds,
        model_type=cast(AlphaBackend, args.model),
        taker_fee_bps_grid=args.fee_grid,
        edge_thresholds_bps=args.thresholds,
        ridge_alpha=args.ridge_alpha,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    records = [asdict(item) for item in summaries]
    if args.output is not None:
        _write_json(records, args.output)
    if args.json:
        print(json.dumps(records, indent=2, sort_keys=True))
    else:
        print(f"{'Fee(bps)':>9} {'Trades':>8} {'Win%':>7} {'Net(bps)':>10} {'Mean/Trd':>10} {'HAC_t':>8} {'DSR':>7}")
        for item in summaries:
            print(
                f"{item.taker_fee_bps:9.2f} {item.n_trades:8d} {100.0 * item.win_rate:6.2f}% "
                f"{item.total_net_bps:10.2f} {item.mean_net_bps_per_trade:10.4f} "
                f"{item.hac.t_stat:8.2f} {item.dsr.dsr:7.3f}"
            )
    return 0


def _cmd_backtest_mm(args: argparse.Namespace) -> int:
    quotes = read_book_ticker(args.quotes)
    trades = read_agg_trades(args.trades)
    raw_stream = RawTickStream.from_streams(quotes, trades)

    signals: AlphaSignalStream | None = None
    if args.signals is not None:
        sig_df = _read_table(args.signals)
        ts_col = "signal_ts_ms" if "signal_ts_ms" in sig_df.columns else "decision_time_ms"
        vol = (
            np.asarray(sig_df["vol_bps"].cast(pl.Float64).to_numpy(), dtype=np.float64)
            if "vol_bps" in sig_df.columns
            else None
        )
        signals = AlphaSignalStream(
            signal_ts_ms=np.asarray(sig_df[ts_col].cast(pl.Int64).to_numpy(), dtype=np.int64),
            alpha_bps=np.asarray(sig_df["alpha_bps"].cast(pl.Float64).to_numpy(), dtype=np.float64),
            vol_bps=vol,
        )

    prepared = prepare_tick_stream(raw_stream, signals)
    base_cfg = MarketMakerConfig(
        quote_notional=args.quote_notional,
        max_inventory_notional=args.max_inventory_notional,
        tick_size=args.tick_size,
        lot_size=args.lot_size,
        maker_fee_bps=args.maker_fee_bps,
        order_latency_ms=args.order_latency_ms,
        cancel_latency_ms=args.cancel_latency_ms,
        queue_position_scale=args.queue_position_scale,
        cancel_ahead_fraction=args.cancel_ahead_fraction,
        alpha_skew_weight=args.alpha_skew_weight,
        alpha_cancel_threshold_bps=args.alpha_cancel_threshold_bps,
    )
    results = compare_mm_strategies(
        prepared,
        signals,
        base_config=base_cfg,
        strategies=tuple(args.strategies),
    )
    payload = {name: res.to_dict() for name, res in results.items()}
    if args.output is not None:
        _write_json(payload, args.output)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"{'Strategy':<15} {'Fills':>7} {'Turnover($)':>13} {'AS_1s(bps)':>11} "
            f"{'RS_1s(bps)':>11} {'NetPnL($)':>11} {'Net(bps)':>9}"
        )
        for name, res in results.items():
            as_1s = res.adverse_selection_bps.get(1000, float("nan"))
            rs_1s = res.realized_spread_bps.get(1000, float("nan"))
            print(
                f"{name:<15} {res.fills_total:7d} {res.turnover_notional:13.2f} "
                f"{as_1s:11.4f} {rs_1s:11.4f} {res.net_flattened_pnl_usd:11.2f} {res.net_pnl_bps_on_turnover:9.4f}"
            )
    return 0


def _load_normalized_l2_csv(path: Path) -> list[NormalizedL2Row]:
    rows: list[NormalizedL2Row] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            rows.append(normalize_l2_row(raw))
    return rows


def _cmd_replay_l2(args: argparse.Namespace) -> int:
    rows = _load_normalized_l2_csv(args.input)
    events = list(iter_l2_events(rows))
    backend_pref: Literal["auto", "cpp", "python"] = args.backend
    allow_fallback = backend_pref != "cpp"
    library_path: Path | None = None if backend_pref != "python" else Path("/nonexistent_force_python_fallback")

    events_applied = 0
    events_rejected = 0
    error_counts: dict[str, int] = {}
    last_metrics: dict[str, Any] | None = None

    with CppOrderBook(
        price_scale=args.price_scale,
        size_scale=args.size_scale,
        max_sequence_step=args.max_sequence_step,
        ofi_levels=args.ofi_levels,
        library_path=library_path,
        allow_fallback=allow_fallback,
    ) as book:
        backend_used = book.backend
        for event in events:
            head = event[0]
            ev_type = int(L2EventType.SNAPSHOT) if head.event_type == "snapshot" else int(L2EventType.DELTA)
            levels = [
                (int(L2Side.BID) if row.side == "bid" else int(L2Side.ASK), float(row.price), float(row.size))
                for row in event
            ]
            metrics = book.apply_event_doubles(
                event_type=ev_type,
                exchange_timestamp=int(head.exchange_timestamp),
                local_timestamp=-1 if head.local_timestamp is None else int(head.local_timestamp),
                sequence=-1 if head.sequence is None else int(head.sequence),
                update_id=-1 if head.update_id is None else int(head.update_id),
                levels=levels,
            )
            if metrics.error_code == int(L2ErrorCode.OK):
                events_applied += 1
            else:
                events_rejected += 1
                key = str(L2ErrorCode(metrics.error_code).name)
                error_counts[key] = error_counts.get(key, 0) + 1
            last_metrics = asdict(metrics)
        snap = book.snapshot(depth=args.depth)

    payload = {
        "input": str(args.input),
        "backend": backend_used,
        "rows_read": len(rows),
        "events_total": len(events),
        "events_applied": events_applied,
        "events_rejected": events_rejected,
        "error_counts": error_counts,
        "final_best_bid": snap.best_bid.price if snap.best_bid else None,
        "final_best_ask": snap.best_ask.price if snap.best_ask else None,
        "final_metrics": last_metrics,
    }
    if args.output is not None:
        _write_json(payload, args.output)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Replayed {len(events)} L2 events ({len(rows)} rows) via {backend_used}: "
            f"applied={events_applied}, rejected={events_rejected}, "
            f"best_bid={payload['final_best_bid']}, best_ask={payload['final_best_ask']}"
        )
    return 0


def _cmd_benchmark_cpp(args: argparse.Namespace) -> int:
    result = benchmark_l2_replay(
        num_events=args.events,
        depth=args.depth,
        ofi_levels=args.ofi_levels,
        seed=args.seed,
        inject_faults=not args.no_faults,
        include_depth_scaling=args.depth_scaling,
    )
    payload = result.to_dict()
    if args.output is not None:
        _write_json(payload, args.output)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"L2 Replay Benchmark ({result.num_events:,d} events, depth={result.depth}, "
            f"parity={result.parity_verified}, mismatches={result.mismatches}):"
        )
        print(f"  Python AtomicOrderBookReplayer : {result.python_events_per_sec:,.0f} ev/s ({result.python_ns_per_event:.1f} ns/ev)")
        if result.cpp_available and result.cpp_batch_events_per_sec is not None and result.cpp_batch_ns_per_event is not None:
            print(
                f"  C++17 Batch Stream (zero-copy) : {result.cpp_batch_events_per_sec:,.0f} ev/s "
                f"({result.cpp_batch_ns_per_event:.1f} ns/ev, {result.speedup_batch_vs_python:.1f}x)"
            )
            if result.cpp_per_event_events_per_sec is not None and result.cpp_per_event_ns_per_event is not None:
                print(
                    f"  C++17 Per-Event FFI            : {result.cpp_per_event_events_per_sec:,.0f} ev/s "
                    f"({result.cpp_per_event_ns_per_event:.1f} ns/ev, {result.speedup_per_event_vs_python:.2f}x)"
                )
        else:
            print("  C++17 shared library not built; run `make build-cpp` to benchmark native speed.")
    return 0


def _cmd_run_study(args: argparse.Namespace) -> int:
    script = args.script
    if script is None:
        repo_root = Path(__file__).resolve().parents[2]
        candidate = repo_root / "scripts" / "run_market_study.py"
        if candidate.is_file():
            script = candidate
        else:
            local_candidate = Path.cwd() / "scripts" / "run_market_study.py"
            if local_candidate.is_file():
                script = local_candidate
            else:
                raise FileNotFoundError(
                    "Could not locate scripts/run_market_study.py; pass --script explicitly."
                )
    cmd = [sys.executable, str(script), "--config", str(args.config)]
    if args.fast:
        cmd.append("--fast")
    if args.skip_download:
        cmd.append("--skip-download")
    if args.output_summary is not None:
        cmd.extend(["--output-summary", str(args.output_summary)])
    if args.figures_dir is not None:
        cmd.extend(["--figures-dir", str(args.figures_dir)])
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lob-forge",
        description="Microstructure Alpha Lab: causal crypto microstructure research, execution simulation, and C++17 L2 replay.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Download and SHA-256-verify Binance Vision daily archives.")
    p_fetch.add_argument("--market", default="futures/um", help="Binance Vision market prefix (default: futures/um).")
    p_fetch.add_argument("--dataset", default="bookTicker", help="Dataset name (bookTicker, aggTrades, trades).")
    p_fetch.add_argument("--symbol", required=True, help="Trading pair symbol (e.g., BTCUSDT).")
    p_fetch.add_argument("--start-date", required=True, help="Start UTC date (YYYY-MM-DD).")
    p_fetch.add_argument("--end-date", default=None, help="Inclusive end UTC date (default: start-date).")
    p_fetch.add_argument("--root", type=Path, default=Path("data/raw"), help="Local cache root directory.")
    p_fetch.add_argument("--no-verify-checksum", action="store_true", help="Skip official SHA-256 checksum check.")
    p_fetch.add_argument("--overwrite", action="store_true", help="Redownload existing archives.")
    p_fetch.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_feat = sub.add_parser("build-features", help="Build strictly causal microstructure features from raw ticks.")
    p_feat.add_argument("--quotes", type=Path, required=True, help="Path to bookTicker ZIP/CSV/Parquet.")
    p_feat.add_argument("--trades", type=Path, default=None, help="Optional path to aggTrades ZIP/CSV/Parquet.")
    p_feat.add_argument("--spot-trades", type=Path, default=None, help="Optional Spot aggTrades for Spot-Perp features.")
    p_feat.add_argument("--peer-quotes", type=Path, default=None, help="Optional peer quotes (e.g., BTCUSDT).")
    p_feat.add_argument("--peer-trades", type=Path, default=None, help="Optional peer trades (e.g., BTCUSDT).")
    p_feat.add_argument("--peer-prefix", default="btc", help="Column prefix for peer features (default: btc).")
    p_feat.add_argument("--delay-ms", type=int, default=25, help="Causal cross-feed delay in ms (default: 25).")
    p_feat.add_argument("--grid-ms", type=int, default=1000, help="Decision grid interval in ms (default: 1000).")
    p_feat.add_argument("--max-quote-age-ms", type=int, default=5000, help="Stale quote cutoff in ms (default: 5000).")
    p_feat.add_argument("--ofi-norm", choices=sorted(OFI_NORM_MODES), default="rolling_mean_depth")
    p_feat.add_argument("--horizon-ms", type=int, default=None, help="Optional forward target horizon in ms.")
    p_feat.add_argument("--latency-ms", type=int, default=25, help="Execution latency in ms for target (default: 25).")
    p_feat.add_argument("--min-tick", type=float, default=0.1, help="Instrument minimum tick size.")
    p_feat.add_argument("--source-date", default=None, help="Optional UTC calendar date label (YYYY-MM-DD).")
    p_feat.add_argument("--output", type=Path, required=True, help="Output feature path (.parquet or .csv).")
    p_feat.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_feat.set_defaults(func=_cmd_build_features)

    p_decay = sub.add_parser("horizon-decay", help="Measure OOS signal predictability across horizons and latencies.")
    p_decay.add_argument("--features", type=Path, required=True, help="Feature table (.parquet or .csv).")
    p_decay.add_argument("--quotes", type=Path, required=True, help="Raw bookTicker quotes matching the feature grid.")
    p_decay.add_argument(
        "--horizons-ms",
        type=_parse_int_list,
        default=[100, 250, 500, 1000, 2000, 5000, 15000, 60000],
        help="Comma-separated horizons in ms.",
    )
    p_decay.add_argument(
        "--latencies-ms",
        type=_parse_int_list,
        default=[0, 5, 25, 100, 250],
        help="Comma-separated latencies in ms.",
    )
    p_decay.add_argument("--train-frac", type=float, default=0.6, help="Chronological training fraction.")
    p_decay.add_argument("--ridge-alpha", type=float, default=100.0, help="Ridge L2 regularization.")
    p_decay.add_argument("--embargo-ms", type=int, default=60000, help="Purge/embargo buffer in ms.")
    p_decay.add_argument("--min-tick", type=float, default=0.1, help="Instrument tick size for exact decimal labels.")
    p_decay.add_argument("--no-decomposition", action="store_true", help="Skip 3-class movement/direction decomposition.")
    p_decay.add_argument("--output", type=Path, default=None, help="Optional output path (.json, .parquet, .csv).")
    p_decay.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_decay.set_defaults(func=_cmd_horizon_decay)

    p_taker = sub.add_parser("backtest-taker", help="Run purged walk-forward expected-edge taker backtest.")
    p_taker.add_argument("--features", type=Path, required=True, help="Feature table with forward taker targets.")
    p_taker.add_argument("--model", choices=["ridge", "hgb"], default="ridge", help="Expected-edge model family.")
    p_taker.add_argument("--fee-grid", type=_parse_float_list, default=[0.0, 0.5, 1.0, 2.0, 4.0])
    p_taker.add_argument("--thresholds", type=_parse_float_list, default=[0.0, 0.25, 0.5, 1.0, 2.0])
    p_taker.add_argument("--purge-ms", type=int, default=60000, help="Purge gap in ms.")
    p_taker.add_argument("--embargo-ms", type=int, default=60000, help="Embargo buffer in ms.")
    p_taker.add_argument("--ridge-alpha", type=float, default=100.0, help="Ridge L2 penalty.")
    p_taker.add_argument("--bootstrap-samples", type=int, default=500, help="Stationary bootstrap resamples.")
    p_taker.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_taker.add_argument("--output", type=Path, default=None, help="Optional JSON summary path.")
    p_taker.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_taker.set_defaults(func=_cmd_backtest_taker)

    p_mm = sub.add_parser("backtest-mm", help="Run FIFO passive market-making and adverse-selection backtest.")
    p_mm.add_argument("--quotes", type=Path, required=True, help="Raw bookTicker quotes path.")
    p_mm.add_argument("--trades", type=Path, required=True, help="Raw aggTrades path.")
    p_mm.add_argument("--signals", type=Path, default=None, help="Optional causal alpha signal table (.parquet/.csv).")
    p_mm.add_argument("--strategies", type=_parse_str_list, default=["naive_mm", "inventory_mm", "alpha_skew_mm"])
    p_mm.add_argument("--order-latency-ms", type=int, default=25)
    p_mm.add_argument("--cancel-latency-ms", type=int, default=25)
    p_mm.add_argument("--maker-fee-bps", type=float, default=0.0)
    p_mm.add_argument("--tick-size", type=float, default=0.1)
    p_mm.add_argument("--lot-size", type=float, default=0.001)
    p_mm.add_argument("--quote-notional", type=float, default=10000.0)
    p_mm.add_argument("--max-inventory-notional", type=float, default=50000.0)
    p_mm.add_argument("--queue-position-scale", type=float, default=1.0)
    p_mm.add_argument("--cancel-ahead-fraction", type=float, default=0.5)
    p_mm.add_argument("--alpha-skew-weight", type=float, default=1.0)
    p_mm.add_argument("--alpha-cancel-threshold-bps", type=float, default=0.5)
    p_mm.add_argument("--output", type=Path, default=None, help="Optional JSON summary path.")
    p_mm.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_mm.set_defaults(func=_cmd_backtest_mm)

    p_l2 = sub.add_parser("replay-l2", help="Replay a normalized L2 snapshot/delta CSV via the atomic book engine.")
    p_l2.add_argument("--input", type=Path, required=True, help="Path to normalized L2 CSV.")
    p_l2.add_argument("--backend", choices=["auto", "cpp", "python"], default="auto")
    p_l2.add_argument("--depth", type=int, default=20)
    p_l2.add_argument("--ofi-levels", type=int, default=DEFAULT_OFI_LEVELS)
    p_l2.add_argument("--max-sequence-step", type=int, default=1)
    p_l2.add_argument("--price-scale", type=int, default=DEFAULT_PRICE_SCALE)
    p_l2.add_argument("--size-scale", type=int, default=DEFAULT_SIZE_SCALE)
    p_l2.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    p_l2.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_l2.set_defaults(func=_cmd_replay_l2)

    p_bench = sub.add_parser("benchmark-cpp", help="Benchmark C++17 integer-tick L2 engine vs pure Python.")
    p_bench.add_argument("--events", type=int, default=100_000, help="Number of synthetic L2 events (default: 100000).")
    p_bench.add_argument("--depth", type=int, default=20, help="Book depth per side (default: 20).")
    p_bench.add_argument("--ofi-levels", type=int, default=DEFAULT_OFI_LEVELS, help="Top-K levels for multi-level OFI.")
    p_bench.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_bench.add_argument("--depth-scaling", action="store_true", help="Include 4-point depth scaling sweep.")
    p_bench.add_argument("--no-faults", action="store_true", help="Disable injected protocol fault events.")
    p_bench.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_bench.set_defaults(func=_cmd_benchmark_cpp)

    p_study = sub.add_parser("run-study", help="Run the full reproducible real-market microstructure study.")
    p_study.add_argument("--config", type=Path, default=Path("configs/study.yaml"), help="Path to study YAML config.")
    p_study.add_argument("--fast", action="store_true", help="Run bounded 3-day laptop reproduction subset.")
    p_study.add_argument("--skip-download", action="store_true", help="Require archives to exist in local cache.")
    p_study.add_argument("--output-summary", type=Path, default=None, help="Override summary JSON destination.")
    p_study.add_argument("--figures-dir", type=Path, default=None, help="Override figures output directory.")
    p_study.add_argument("--script", type=Path, default=None, help="Optional explicit path to run_market_study.py.")
    p_study.set_defaults(func=_cmd_run_study)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = args.func
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
