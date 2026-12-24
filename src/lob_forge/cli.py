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
from lob_forge.dislocation_strategy import (
    DislocationConfig,
    ExecutionMode,
    build_dislocation_feature_matrices,
    extract_executable_quotes_at_latency,
    fit_dual_horizon_model,
    simulate_dislocation_strategy,
)
from lob_forge.l2_replay import (
    DEFAULT_OFI_LEVELS,
    DEFAULT_PRICE_SCALE,
    DEFAULT_SIZE_SCALE,
    L2ErrorCode,
    L2EventType,
    L2Side,
    iter_l2_events,
)
from lob_forge.l2_study import L2StudyConfig, _sanitize_json, run_real_l2_study
from lob_forge.market_maker import (
    AlphaSignalStream,
    EventDrivenAlphaWeights,
    MarketMakerConfig,
    RawTickStream,
    build_event_driven_alpha_stream,
    compare_mm_strategies,
    fit_event_driven_alpha_weights,
    predict_event_driven_alpha,
    prepare_tick_stream,
    run_mm_latency_pareto_sweep,
)
from lob_forge.models import (
    AlphaBackend,
    PurgedWalkForwardCV,
    analyze_horizon_latency_decay,
    decay_results_to_dataframe,
    run_purged_taker_walk_forward,
)
from lob_forge.portfolio_mm import (
    PortfolioMMConfig,
    compare_portfolio_mm_modes,
    estimate_causal_betas,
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


def _parse_symbol_path_map(entries: Sequence[str], *, flag: str) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for raw in entries:
        if "=" not in raw:
            raise ValueError(f"{flag} entries must use SYMBOL=PATH format, got: {raw!r}")
        sym_raw, path_raw = raw.split("=", maxsplit=1)
        sym = sym_raw.strip().upper()
        path_str = path_raw.strip()
        if not sym or not path_str:
            raise ValueError(f"{flag} entries must have non-empty SYMBOL and PATH, got: {raw!r}")
        mapping[sym] = Path(path_str)
    if not mapping:
        raise ValueError(f"{flag} requires at least one SYMBOL=PATH entry")
    return mapping


def _parse_symbol_float_map(raw: str | None) -> dict[str, float]:
    if raw is None or not raw.strip():
        return {}
    mapping: dict[str, float] = {}
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Expected SYMBOL=VALUE pairs, got: {tok!r}")
        sym_raw, val_raw = tok.split("=", maxsplit=1)
        mapping[sym_raw.strip().upper()] = float(val_raw.strip())
    return mapping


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


def _dump_json(payload: Any) -> str:
    """Serialize as standard JSON, with undefined metrics as null rather than NaN or Infinity."""
    return json.dumps(_sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False)


def _write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump_json(payload) + "\n", encoding="utf-8")


def _load_alpha_signals(path: Path) -> AlphaSignalStream:
    sig_df = _read_table(path)
    ts_col = "signal_ts_ms" if "signal_ts_ms" in sig_df.columns else "decision_time_ms"
    vol = (
        np.asarray(sig_df["vol_bps"].cast(pl.Float64).to_numpy(), dtype=np.float64)
        if "vol_bps" in sig_df.columns
        else None
    )
    return AlphaSignalStream(
        signal_ts_ms=np.asarray(sig_df[ts_col].cast(pl.Int64).to_numpy(), dtype=np.int64),
        alpha_bps=np.asarray(sig_df["alpha_bps"].cast(pl.Float64).to_numpy(), dtype=np.float64),
        vol_bps=vol,
    )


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
        print(_dump_json(payload))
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
        print(_dump_json(payload))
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
        print(_dump_json(records))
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
            timestamps_ms=ts_arr,
            label_end_ms=end_arr,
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
        print(_dump_json(records))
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

    signals_1hz: AlphaSignalStream | None = _load_alpha_signals(args.signals) if args.signals is not None else None
    event_weights: EventDrivenAlphaWeights | None = None
    signals_event: AlphaSignalStream | None = None
    if args.event_driven or args.pareto:
        if args.train_quotes is not None and args.train_trades is not None:
            tr_q = read_book_ticker(args.train_quotes)
            tr_t = read_agg_trades(args.train_trades)
            tr_stream = RawTickStream.from_streams(tr_q, tr_t)
            event_weights = fit_event_driven_alpha_weights(
                tr_stream,
                horizon_ms=1000,
                latency_ms=args.order_latency_ms,
                min_interval_ms=args.event_min_interval_ms,
            )
            signals_event = predict_event_driven_alpha(raw_stream, event_weights)
        else:
            signals_event = build_event_driven_alpha_stream(
                raw_stream,
                min_interval_ms=args.event_min_interval_ms,
            )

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
        queue_preserve_fraction=args.queue_preserve_fraction,
        hysteresis_override_bps=args.hysteresis_override_bps,
        passive_offset_ticks=args.passive_offset_ticks,
        vol_spread_mult=args.vol_spread_mult,
        min_spread_bps=args.min_spread_bps,
    )

    if args.pareto:
        sweep = run_mm_latency_pareto_sweep(
            raw_stream,
            base_config=base_cfg,
            signals_1hz=signals_1hz,
            signals_event=signals_event,
            event_weights=event_weights,
            latencies_ms=args.latencies_ms,
            passive_offset_grid=args.passive_offsets,
            vol_spread_grid=args.vol_spread_mults,
            queue_preserve_grid=args.queue_preserve_fractions,
            maker_fee_tiers_bps=args.maker_fee_grid,
            pareto_latency_ms=args.pareto_latency_ms,
        )
        payload: dict[str, Any] = sweep.to_dict()
        if event_weights is not None:
            payload["event_alpha_weights"] = event_weights.to_dict()
        if args.output is not None:
            _write_json(payload, args.output)
        if args.json:
            print(_dump_json(payload))
        else:
            print(
                f"MM Latency & Pareto Sweep: {len(sweep.latency_curve)} latency points, "
                f"{len(sweep.pareto_grid)} Pareto grid points ({len(sweep.pareto_frontier)} frontier)"
            )
            for pt in sweep.latency_curve:
                if pt.strategy_label in {"alpha_skew_mm_event", "queue_preserve_mm"}:
                    print(
                        f"  {pt.strategy_label:<20} L={pt.latency_ms:3d}ms fills={pt.fills_total:6d} "
                        f"RS={pt.realized_spread_bps:+.4f}bps AS={pt.adverse_selection_bps:+.4f}bps "
                        f"flight={pt.cancel_flight_fill_pct:5.1f}%"
                    )
        return 0

    active_signals = signals_event if args.event_driven else signals_1hz
    prepared = prepare_tick_stream(raw_stream, active_signals)
    results = compare_mm_strategies(
        prepared,
        active_signals,
        base_config=base_cfg,
        strategies=tuple(args.strategies),
    )
    payload = {name: res.to_dict() for name, res in results.items()}
    if args.output is not None:
        _write_json(payload, args.output)
    if args.json:
        print(_dump_json(payload))
    else:
        print(
            f"{'Strategy':<18} {'Fills':>7} {'Turnover($)':>13} {'AS_1s(bps)':>11} "
            f"{'RS_1s(bps)':>11} {'NetPnL($)':>11} {'Net(bps)':>9}"
        )
        for name, res in results.items():
            as_1s = res.adverse_selection_bps.get(1000, float("nan"))
            rs_1s = res.realized_spread_bps.get(1000, float("nan"))
            print(
                f"{name:<18} {res.fills_total:7d} {res.turnover_notional:13.2f} "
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
    if len({(row.venue, row.symbol) for row in rows}) > 1:
        raise ValueError("mixed venue/symbol in one replay stream; split the input by instrument")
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
        print(_dump_json(payload))
    else:
        print(
            f"Replayed {len(events)} L2 events ({len(rows)} rows) via {backend_used}: "
            f"applied={events_applied}, rejected={events_rejected}, "
            f"best_bid={payload['final_best_bid']}, best_ask={payload['final_best_ask']}"
        )
    return 0


def _cmd_l2_study(args: argparse.Namespace) -> int:
    cfg = L2StudyConfig(
        source_id=args.source,
        symbols=tuple(sym.upper() for sym in args.symbols),
        session_dates=tuple(args.dates),
        horizons_ms=tuple(args.horizons_ms),
        latency_ms=args.latency_ms,
        grid_ms=args.grid_ms,
        price_scale=args.price_scale,
        size_scale=args.size_scale,
        include_hgb=not args.no_hgb,
        max_events_per_archive=args.max_events,
    )
    result = run_real_l2_study(
        cfg,
        raw_root=args.raw_root,
        processed_root=args.processed_root,
        download_missing=not args.no_download,
        recompute=args.recompute,
        require_cpp=not args.allow_python_fallback,
    )
    payload = result.to_dict()
    if args.output is not None:
        _write_json(payload, args.output)
    if args.json:
        print(_dump_json(payload))
    else:
        tel = result.pooled_summary["telemetry"]
        print(
            f"Real L2 Multi-Level Study ({result.source_id}, symbols={','.join(result.symbols)}, "
            f"dates={','.join(result.session_dates)}):"
        )
        print(
            f"  C++17 Replay: {tel['total_atomic_events']:,d} events, "
            f"{tel['total_level_updates']:,d} level updates, "
            f"{tel['cpp_levels_per_sec'] / 1e6:.2f}M lvl/s, "
            f"all_parity_passed={tel['all_parity_passed']} ({tel['days_replayed']} archives)"
        )
        for sym, sym_res in result.by_symbol.items():
            for row in sym_res.horizon_results:
                if row.model_name == "ridge" and row.band_name == "L1+L2..L10":
                    print(
                        f"  {sym:<8} H={row.horizon_ms:4d}ms Ridge L1+L2..L10: "
                        f"R2={row.oos_r2_bps:7.2f}bps (dR2={row.delta_r2_vs_l1_bps:+6.2f}bps, "
                        f"HAC t={row.hac_t_stat:+5.2f}, IC={row.oos_spearman_ic:.4f})"
                    )
    return 0


def _cmd_backtest_portfolio_mm(args: argparse.Namespace) -> int:
    quote_paths = _parse_symbol_path_map(args.quotes, flag="--quotes")
    trade_paths = _parse_symbol_path_map(args.trades, flag="--trades")
    symbols = sorted(quote_paths.keys())
    if set(trade_paths.keys()) != set(symbols):
        raise ValueError(
            f"--quotes symbols {symbols} must match --trades symbols {sorted(trade_paths.keys())}"
        )
    hedge_symbol = args.hedge_symbol.upper()
    if hedge_symbol not in quote_paths:
        raise ValueError(f"--hedge-symbol '{hedge_symbol}' must appear in --quotes")

    streams: dict[str, RawTickStream] = {}
    for sym in symbols:
        q = read_book_ticker(quote_paths[sym])
        t = read_agg_trades(trade_paths[sym])
        streams[sym] = RawTickStream.from_streams(q, t)

    signals_map: dict[str, AlphaSignalStream | None] | None = None
    if args.signals is not None:
        sig_paths = _parse_symbol_path_map(args.signals, flag="--signals")
        signals_map = {sym: _load_alpha_signals(sig_paths[sym]) if sym in sig_paths else None for sym in symbols}

    beta_est_dict: dict[str, Any] | None = None
    betas: dict[str, float] = {hedge_symbol: 1.0}
    if args.beta_train_quotes is not None:
        tr_q_paths = _parse_symbol_path_map(args.beta_train_quotes, flag="--beta-train-quotes")
        tr_streams: dict[str, RawTickStream] = {}
        for sym, path in tr_q_paths.items():
            q = read_book_ticker(path)
            tr_streams[sym] = RawTickStream(
                quote_ts_ms=np.asarray(q.ts_ms, dtype=np.int64),
                bid=np.asarray(q.bid, dtype=np.float64),
                bid_qty=np.asarray(q.bid_qty, dtype=np.float64),
                ask=np.asarray(q.ask, dtype=np.float64),
                ask_qty=np.asarray(q.ask_qty, dtype=np.float64),
                trade_ts_ms=np.empty(0, dtype=np.int64),
                trade_price=np.empty(0, dtype=np.float64),
                trade_qty=np.empty(0, dtype=np.float64),
                trade_is_sell=np.empty(0, dtype=np.bool_),
            )
        beta_est = estimate_causal_betas(
            tr_streams,
            hedge_symbol=hedge_symbol,
            return_interval_ms=args.beta_return_interval_ms,
        )
        betas.update(beta_est.betas)
        beta_est_dict = beta_est.to_dict()
    if args.betas is not None:
        betas.update(_parse_symbol_float_map(args.betas))
    for sym in symbols:
        betas.setdefault(sym, 1.0)

    tick_map = _parse_symbol_float_map(args.tick_sizes)
    lot_map = _parse_symbol_float_map(args.lot_sizes)

    base_mm = MarketMakerConfig(
        strategy=args.strategy,
        quote_notional=args.quote_notional,
        max_inventory_notional=args.max_inventory_notional,
        maker_fee_bps=args.maker_fee_bps,
        order_latency_ms=args.order_latency_ms,
        cancel_latency_ms=args.cancel_latency_ms,
    )
    port_cfg = PortfolioMMConfig(
        hedge_symbol=hedge_symbol,
        base_config=base_mm,
        asset_tick_sizes=tick_map,
        asset_lot_sizes=lot_map,
        betas=betas,
        local_inv_weight=args.local_inv_weight,
        portfolio_delta_weight=args.portfolio_delta_weight,
        max_portfolio_beta_delta_usd=args.max_portfolio_beta_delta_usd,
        hedge_trigger_usd=args.hedge_trigger_usd,
        hedge_target_usd=args.hedge_target_usd,
        hedge_cooldown_ms=args.hedge_cooldown_ms,
        hedge_taker_fee_bps=args.hedge_taker_fee_bps,
        initial_capital=args.initial_capital,
    )
    results = compare_portfolio_mm_modes(
        streams,
        signals_map,
        base_config=port_cfg,
        modes=tuple(args.modes),
    )
    payload: dict[str, Any] = {
        "betas": betas,
        "beta_estimate": beta_est_dict,
        "modes": {mode: res.to_dict(include_series=False) for mode, res in results.items()},
    }
    if args.output is not None:
        _write_json(payload, args.output)
    if args.json:
        print(_dump_json(payload))
    else:
        print(
            f"{'Mode':<24} {'NetPnL($)':>11} {'MaxDD($)':>10} {'PeakDelta($)':>13} "
            f"{'Hedges':>7} {'HedgeCost($)':>13} {'DD_Red%':>8}"
        )
        for mode, res in results.items():
            dd_red = res.drawdown_reduction_pct if res.drawdown_reduction_pct is not None else 0.0
            print(
                f"{mode:<24} {res.total_net_pnl_usd:11.2f} {res.portfolio_max_drawdown_usd:10.2f} "
                f"{res.peak_abs_net_beta_delta_usd:13.2f} {res.hedge_trade_count:7d} "
                f"{res.total_hedge_cost_usd:13.2f} {dd_red:+7.1f}%"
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
        print(_dump_json(payload))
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


def _cmd_backtest_dislocation(args: argparse.Namespace) -> int:
    train_df = _read_table(args.train_features).sort("decision_time_ms")
    eval_df = _read_table(args.eval_features).sort("decision_time_ms")
    if train_df.height == 0 or eval_df.height == 0:
        raise ValueError("training and evaluation features must both contain rows")
    train_ts = train_df["decision_time_ms"].to_numpy().astype(np.int64)
    eval_start_ts = int(eval_df["decision_time_ms"][0])
    if int(train_ts[-1]) >= eval_start_ts:
        raise ValueError("training features must end before evaluation features begin")
    # Drop training rows whose forward label (entry latency + horizon) reaches the evaluation window.
    fit_rows = train_ts + int(args.latency_ms) + int(args.purge_ms) < eval_start_ts

    if "source_date" not in train_df.columns:
        train_df = train_df.with_columns(pl.lit("train").alias("source_date"))
    if "source_date" not in eval_df.columns:
        eval_df = eval_df.with_columns(pl.lit("eval").alias("source_date"))

    btc_combined: pl.DataFrame | None = None
    if args.btc_train_features is not None and args.btc_eval_features is not None:
        btc_tr = _read_table(args.btc_train_features).sort("decision_time_ms")
        btc_ev = _read_table(args.btc_eval_features).sort("decision_time_ms")
        btc_combined = pl.concat([btc_tr, btc_ev], how="diagonal_relaxed").sort("decision_time_ms")

    combined = pl.concat([train_df, eval_df], how="diagonal_relaxed").sort("decision_time_ms")
    n_train = train_df.height
    x_fast_all, x_slow_all = build_dislocation_feature_matrices(
        combined,
        btc_reference_df=btc_combined,
        basis_fast_halflife_s=float(args.basis_fast_halflife_s),
        basis_slow_halflife_s=float(args.basis_slow_halflife_s),
        cross_asset_delay_ms=int(args.cross_asset_delay_ms),
    )

    y_fast_col = str(args.fast_target_col)
    y_slow_col = str(args.slow_target_col)
    if y_fast_col not in train_df.columns or y_slow_col not in train_df.columns:
        raise ValueError(f"Training features must include {y_fast_col!r} and {y_slow_col!r}")

    y_fast_tr = train_df[y_fast_col].to_numpy().astype(np.float64)
    y_slow_tr = train_df[y_slow_col].to_numpy().astype(np.float64)
    model = fit_dual_horizon_model(
        x_fast_all[:n_train][fit_rows],
        y_fast_tr[fit_rows],
        x_slow_all[:n_train][fit_rows],
        y_slow_tr[fit_rows],
        fast_ridge_alpha=float(args.fast_ridge_alpha),
        slow_ridge_alpha=float(args.slow_ridge_alpha),
    )
    p1_eval, p60_eval = model.predict(x_fast_all[n_train:], x_slow_all[n_train:])

    quotes = read_book_ticker(args.eval_quotes)
    trades = read_agg_trades(args.eval_trades) if args.eval_trades is not None else None
    eval_ts = eval_df["decision_time_ms"].to_numpy().astype(np.int64)
    eval_dates = [str(d) for d in eval_df["source_date"].to_list()]
    exec_quotes = extract_executable_quotes_at_latency(eval_ts, quotes, latency_ms=int(args.latency_ms))

    raw_by_day = (
        {d: (quotes, trades) for d in sorted(set(eval_dates))}
        if trades is not None
        else None
    )

    results_by_mode: dict[str, dict[str, object]] = {}
    for raw_mode in args.modes:
        if raw_mode not in ("hysteresis_taker", "timed_taker", "timed_hybrid"):
            raise ValueError(f"Unsupported mode: {raw_mode!r}")
        mode_typed = cast(ExecutionMode, raw_mode)
        if mode_typed == "timed_hybrid" and raw_by_day is None:
            raise ValueError("--eval-trades is required when mode includes 'timed_hybrid'")
        cfg = DislocationConfig(
            mode=mode_typed,
            enter_threshold_bps=float(args.enter_threshold_bps),
            exit_threshold_bps=float(args.exit_threshold_bps),
            taker_fee_bps=float(args.taker_fee_bps),
            maker_fee_bps=float(args.maker_fee_bps),
            latency_ms=int(args.latency_ms),
            cancel_latency_ms=int(args.cancel_latency_ms),
            max_hold_s=int(args.max_hold_s),
            max_passive_wait_ms=int(args.max_passive_wait_ms),
            order_notional=float(args.order_notional),
            tick_size=float(args.tick_size),
            lot_size=float(args.lot_size),
            queue_position_scale=float(args.queue_position_scale),
        )
        res = simulate_dislocation_strategy(
            symbol=str(args.symbol),
            session_dates=eval_dates,
            decision_time_ms=eval_ts,
            p1_bps=p1_eval,
            p60_bps=p60_eval,
            exec_quotes=exec_quotes,
            config=cfg,
            raw_ticks_by_day=raw_by_day,
            bootstrap_n_boot=int(args.bootstrap_samples),
            bootstrap_seed=int(args.seed),
        )
        results_by_mode[raw_mode] = res.to_dict()

    payload = {
        "symbol": str(args.symbol),
        "n_train": int(np.sum(fit_rows)),
        "n_eval": int(eval_df.height),
        "modes": results_by_mode,
    }
    if args.output is not None:
        _write_json(payload, args.output)
    if args.json:
        print(_dump_json(payload))
    else:
        for mode_name, mdata in results_by_mode.items():
            hac = cast(dict[str, float], mdata["hourly_hac"])
            print(
                f"{args.symbol} {mode_name:16s} | trades={mdata['n_trades']} "
                f"net={float(cast(float, mdata['total_net_bps'])):+.2f}bp "
                f"passive_exit={float(cast(float, mdata['passive_exit_fraction'])) * 100:.1f}% "
                f"HAC_t={hac['t_stat']:+.2f}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lob-forge",
        description="Microstructure Alpha Lab: causal crypto microstructure research, passive/portfolio MM, and C++17 L2 replay.",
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

    p_mm = sub.add_parser("backtest-mm", help="Run FIFO passive MM, event-driven alpha, and latency/Pareto sweep.")
    p_mm.add_argument("--quotes", type=Path, required=True, help="Raw bookTicker quotes path.")
    p_mm.add_argument("--trades", type=Path, required=True, help="Raw aggTrades path.")
    p_mm.add_argument("--signals", type=Path, default=None, help="Optional causal 1Hz alpha signal table (.parquet/.csv).")
    p_mm.add_argument("--event-driven", action="store_true", help="Use strictly causal sub-second event-driven alpha stream.")
    p_mm.add_argument("--train-quotes", type=Path, default=None, help="Optional dev-day quotes for OOS event-alpha fitting.")
    p_mm.add_argument("--train-trades", type=Path, default=None, help="Optional dev-day trades for OOS event-alpha fitting.")
    p_mm.add_argument("--event-min-interval-ms", type=int, default=50, help="Minimum event-alpha trigger interval in ms.")
    p_mm.add_argument("--pareto", action="store_true", help="Run latency breakeven + Realized Spread vs Fill Rate Pareto sweep.")
    p_mm.add_argument("--latencies-ms", type=_parse_int_list, default=[0, 1, 2, 5, 10, 25, 100])
    p_mm.add_argument("--passive-offsets", type=_parse_int_list, default=[0, 1, 2])
    p_mm.add_argument("--vol-spread-mults", type=_parse_float_list, default=[0.0, 0.25, 0.5])
    p_mm.add_argument("--queue-preserve-fractions", type=_parse_float_list, default=[0.0, 0.35, 0.7])
    p_mm.add_argument("--maker-fee-grid", type=_parse_float_list, default=[-0.2, 0.0])
    p_mm.add_argument("--pareto-latency-ms", type=int, default=None)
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
    p_mm.add_argument("--queue-preserve-fraction", type=float, default=0.35)
    p_mm.add_argument("--hysteresis-override-bps", type=float, default=0.75)
    p_mm.add_argument("--passive-offset-ticks", type=int, default=0)
    p_mm.add_argument("--vol-spread-mult", type=float, default=0.0)
    p_mm.add_argument("--min-spread-bps", type=float, default=0.0)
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

    p_l2_study = sub.add_parser(
        "l2-study",
        help="Run the real multi-level L2 C++17 replay and depth-band OOS predictability study.",
    )
    p_l2_study.add_argument("--source", choices=["bybit", "tardis"], default="bybit")
    p_l2_study.add_argument("--symbols", type=_parse_str_list, default=["BTCUSDT", "ETHUSDT"])
    p_l2_study.add_argument("--dates", type=_parse_str_list, default=["2024-03-25", "2024-03-26"])
    p_l2_study.add_argument("--horizons-ms", type=_parse_int_list, default=[100, 500, 1000, 5000])
    p_l2_study.add_argument("--latency-ms", type=int, default=25)
    p_l2_study.add_argument("--grid-ms", type=int, default=1000)
    p_l2_study.add_argument("--price-scale", type=int, default=10_000, help="Integer ticks per unit of price.")
    p_l2_study.add_argument("--size-scale", type=int, default=10_000, help="Integer ticks per unit of size.")
    p_l2_study.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    p_l2_study.add_argument("--processed-root", type=Path, default=Path("data/processed/l2"))
    p_l2_study.add_argument("--max-events", type=int, default=None, help="Optional event cap per archive.")
    p_l2_study.add_argument("--no-hgb", action="store_true", help="Skip HGB robustness check.")
    p_l2_study.add_argument("--no-download", action="store_true", help="Require L2 archives to exist locally.")
    p_l2_study.add_argument("--recompute", action="store_true", help="Ignore cached L2 feature parquets.")
    p_l2_study.add_argument("--allow-python-fallback", action="store_true", help="Allow Python L2 fallback if C++ unavailable.")
    p_l2_study.add_argument("--output", type=Path, default=None, help="Optional JSON summary path.")
    p_l2_study.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_l2_study.set_defaults(func=_cmd_l2_study)

    p_pmm = sub.add_parser(
        "backtest-portfolio-mm",
        help="Run synchronized multi-asset beta-neutral portfolio MM and BTC hedging comparison.",
    )
    p_pmm.add_argument("--quotes", nargs="+", required=True, help="Per-symbol quotes as SYMBOL=PATH pairs.")
    p_pmm.add_argument("--trades", nargs="+", required=True, help="Per-symbol trades as SYMBOL=PATH pairs.")
    p_pmm.add_argument("--signals", nargs="+", default=None, help="Optional per-symbol alpha tables as SYMBOL=PATH.")
    p_pmm.add_argument(
        "--beta-train-quotes",
        nargs="+",
        default=None,
        help="Optional prior/dev-day quotes as SYMBOL=PATH for causal OLS beta estimation.",
    )
    p_pmm.add_argument("--beta-return-interval-ms", type=int, default=60000)
    p_pmm.add_argument("--betas", default=None, help="Optional explicit betas (e.g., ETHUSDT=0.95,SOLUSDT=1.09).")
    p_pmm.add_argument("--tick-sizes", default=None, help="Optional per-symbol ticks (e.g., BTCUSDT=0.1,ETHUSDT=0.01).")
    p_pmm.add_argument("--lot-sizes", default=None, help="Optional per-symbol lots (e.g., BTCUSDT=0.001,SOLUSDT=1.0).")
    p_pmm.add_argument("--hedge-symbol", default="BTCUSDT", help="Anchor hedge symbol (default: BTCUSDT).")
    p_pmm.add_argument(
        "--modes",
        type=_parse_str_list,
        default=["isolated_mm", "portfolio_beta_skew_mm", "portfolio_btc_hedge_mm"],
    )
    p_pmm.add_argument("--strategy", choices=["naive_mm", "inventory_mm", "alpha_skew_mm"], default="alpha_skew_mm")
    p_pmm.add_argument("--order-latency-ms", type=int, default=25)
    p_pmm.add_argument("--cancel-latency-ms", type=int, default=25)
    p_pmm.add_argument("--maker-fee-bps", type=float, default=0.0)
    p_pmm.add_argument("--hedge-taker-fee-bps", type=float, default=2.0)
    p_pmm.add_argument("--quote-notional", type=float, default=10000.0)
    p_pmm.add_argument("--max-inventory-notional", type=float, default=50000.0)
    p_pmm.add_argument("--local-inv-weight", type=float, default=0.5)
    p_pmm.add_argument("--portfolio-delta-weight", type=float, default=0.5)
    p_pmm.add_argument("--max-portfolio-beta-delta-usd", type=float, default=35000.0)
    p_pmm.add_argument("--hedge-trigger-usd", type=float, default=35000.0)
    p_pmm.add_argument("--hedge-target-usd", type=float, default=15000.0)
    p_pmm.add_argument("--hedge-cooldown-ms", type=int, default=15000)
    p_pmm.add_argument("--initial-capital", type=float, default=150000.0)
    p_pmm.add_argument("--output", type=Path, default=None, help="Optional JSON summary path.")
    p_pmm.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_pmm.set_defaults(func=_cmd_backtest_portfolio_mm)

    p_disloc = sub.add_parser(
        "backtest-dislocation",
        help="Run two-horizon dislocation alpha with stateful hysteresis & FIFO passive-unwind execution.",
    )
    p_disloc.add_argument("--symbol", default="BTCUSDT", help="Instrument symbol label.")
    p_disloc.add_argument("--train-features", type=Path, required=True, help="Training features+targets table.")
    p_disloc.add_argument("--eval-features", type=Path, required=True, help="Evaluation features table.")
    p_disloc.add_argument("--eval-quotes", type=Path, required=True, help="Raw evaluation bookTicker quotes.")
    p_disloc.add_argument("--eval-trades", type=Path, default=None, help="Raw evaluation aggTrades (for timed_hybrid).")
    p_disloc.add_argument("--btc-train-features", type=Path, default=None, help="Optional BTC train features for rel_btc.")
    p_disloc.add_argument("--btc-eval-features", type=Path, default=None, help="Optional BTC eval features for rel_btc.")
    p_disloc.add_argument("--fast-target-col", default="mid_ret_L25_H1000")
    p_disloc.add_argument("--slow-target-col", default="mid_ret_L25_H60000")
    p_disloc.add_argument(
        "--modes",
        type=_parse_str_list,
        default=["hysteresis_taker", "timed_taker", "timed_hybrid"],
    )
    p_disloc.add_argument("--enter-threshold-bps", type=float, default=3.5)
    p_disloc.add_argument("--exit-threshold-bps", type=float, default=0.0)
    p_disloc.add_argument("--taker-fee-bps", type=float, default=1.0)
    p_disloc.add_argument("--maker-fee-bps", type=float, default=0.0)
    p_disloc.add_argument("--latency-ms", type=int, default=25)
    p_disloc.add_argument("--cancel-latency-ms", type=int, default=25)
    p_disloc.add_argument(
        "--purge-ms", type=int, default=60000, help="Drop training rows whose label horizon reaches evaluation."
    )
    p_disloc.add_argument("--max-hold-s", type=int, default=300)
    p_disloc.add_argument("--max-passive-wait-ms", type=int, default=30000)
    p_disloc.add_argument("--order-notional", type=float, default=10000.0)
    p_disloc.add_argument("--tick-size", type=float, default=0.1)
    p_disloc.add_argument("--lot-size", type=float, default=0.001)
    p_disloc.add_argument("--queue-position-scale", type=float, default=1.0)
    p_disloc.add_argument("--fast-ridge-alpha", type=float, default=500.0)
    p_disloc.add_argument("--slow-ridge-alpha", type=float, default=10000.0)
    p_disloc.add_argument("--basis-fast-halflife-s", type=float, default=300.0)
    p_disloc.add_argument("--basis-slow-halflife-s", type=float, default=1800.0)
    p_disloc.add_argument("--cross-asset-delay-ms", type=int, default=1000)
    p_disloc.add_argument("--bootstrap-samples", type=int, default=500)
    p_disloc.add_argument("--seed", type=int, default=42)
    p_disloc.add_argument("--output", type=Path, default=None, help="Optional JSON summary path.")
    p_disloc.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_disloc.set_defaults(func=_cmd_backtest_dislocation)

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
    p_study.add_argument("--fast", action="store_true", help="Run bounded fast reproduction subset.")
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
