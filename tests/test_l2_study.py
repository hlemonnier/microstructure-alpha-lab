from __future__ import annotations

import csv
import gzip
import inspect
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from lob_forge import l2_study
from lob_forge.cpp_book import EVENT_HEADER_DTYPE, LEVEL_TICKS_DTYPE, find_library_path
from lob_forge.l2_replay import L2EventType, L2Side
from lob_forge.l2_study import (
    ALL_L2_FEATURE_COLS,
    L2StudyConfig,
    _select_ridge_alpha_purged,
    evaluate_l2_feature_panel,
    iter_bybit_csr_chunks,
    iter_tardis_csr_chunks,
    replay_l2_archive,
    replay_l2_chunks_to_features,
    run_real_l2_study,
    verify_real_l2_cpp_python_parity,
)


def _make_csr_stream(
    events: list[tuple[int, int, int, int, list[tuple[int, int, int]]]],
) -> tuple[NDArray[Any], NDArray[np.uintp], NDArray[Any]]:
    """Convert `(event_type, ts_ms, seq, uid, [(side, px_ticks, sz_ticks)])` to CSR arrays."""
    m = len(events)
    headers = np.zeros(m, dtype=EVENT_HEADER_DTYPE)
    offs = [0]
    flat_levels: list[tuple[int, int, int]] = []
    for i, (ev_type, ts_ms, seq, uid, lvls) in enumerate(events):
        headers[i]["event_type"] = ev_type
        headers[i]["exchange_timestamp"] = ts_ms
        headers[i]["local_timestamp"] = -1
        headers[i]["sequence"] = seq
        headers[i]["update_id"] = uid
        flat_levels.extend(lvls)
        offs.append(len(flat_levels))

    offsets = np.asarray(offs, dtype=np.uintp)
    levels = np.zeros(len(flat_levels), dtype=LEVEL_TICKS_DTYPE)
    for j, (side, px, sz) in enumerate(flat_levels):
        levels[j]["side"] = side
        levels[j]["price_ticks"] = px
        levels[j]["size_ticks"] = sz
    return headers, offsets, levels


def _generate_synthetic_multilevel_stream(
    *,
    duration_sec: int = 180,
    events_per_sec: int = 5,
    levels_per_side: int = 12,
    start_ts_ms: int = 1_711_324_800_000,
    seed: int = 7,
    inject_faults: bool = False,
) -> tuple[NDArray[Any], NDArray[np.uintp], NDArray[Any]]:
    """Build a realistic multi-level L2 stream with L1+L2..L5 alpha signal embedded in mid drift."""
    rng = np.random.default_rng(seed)
    step_ms = 1000 // events_per_sec
    n_events = duration_sec * events_per_sec

    mid_ticks = 600_000_000  # 60,000.00 at price_scale=10_000
    tick_step = 1_000  # $0.10 per tick at price_scale=10_000
    bids: dict[int, int] = {}
    asks: dict[int, int] = {}

    def _init_ladder(center: int) -> list[tuple[int, int, int]]:
        bids.clear()
        asks.clear()
        lvls: list[tuple[int, int, int]] = []
        for k in range(levels_per_side):
            b_px = center - (k + 1) * tick_step
            a_px = center + (k + 1) * tick_step
            b_sz = int(rng.integers(5_000, 30_000))
            a_sz = int(rng.integers(5_000, 30_000))
            bids[b_px] = b_sz
            asks[a_px] = a_sz
            lvls.append((int(L2Side.BID), b_px, b_sz))
            lvls.append((int(L2Side.ASK), a_px, a_sz))
        return lvls

    events: list[tuple[int, int, int, int, list[tuple[int, int, int]]]] = []
    uid = 100
    seq = 1000
    ts = start_ts_ms
    events.append((int(L2EventType.SNAPSHOT), ts, seq, uid, _init_ladder(mid_ticks)))

    l2_pressure = 0.0
    for e in range(1, n_events):
        ts += step_ms
        seq += 10
        uid += 1

        if inject_faults and e == 25:
            # Sequence gap -> fail-closed rejection, followed by resnapshot at e == 26.
            events.append(
                (
                    int(L2EventType.DELTA),
                    ts,
                    seq,
                    uid + 5,
                    [(int(L2Side.BID), max(bids), 12_000)],
                )
            )
            uid += 5
            continue

        if inject_faults and e == 26:
            events.append((int(L2EventType.SNAPSHOT), ts, seq, uid, _init_ladder(mid_ticks)))
            continue

        if inject_faults and e == 50:
            # Crossed book delta -> atomic rollback + fail-closed, resnapshot at e == 51.
            best_ask = min(asks)
            events.append(
                (
                    int(L2EventType.DELTA),
                    ts,
                    seq,
                    uid,
                    [(int(L2Side.BID), best_ask + tick_step, 10_000)],
                )
            )
            continue

        if inject_faults and e == 51:
            events.append((int(L2EventType.SNAPSHOT), ts, seq, uid, _init_ladder(mid_ticks)))
            continue

        # Persistent latent order-flow pressure that moves L2..L5 sizes first, then shifts mid.
        l2_pressure = 0.85 * l2_pressure + float(rng.normal(0.0, 0.5))
        move_prob = 1.0 / (1.0 + math.exp(-1.2 * l2_pressure))
        shift = 0
        u_draw = float(rng.random())
        if u_draw < 0.25:
            shift = tick_step if float(rng.random()) < move_prob else -tick_step

        if shift != 0:
            mid_ticks += shift
            events.append((int(L2EventType.SNAPSHOT), ts, seq, uid, _init_ladder(mid_ticks)))
            continue

        # Multi-level delta across L1..L10 where bid/ask L2..L5 depth tilts with l2_pressure.
        sorted_bids = sorted(bids.keys(), reverse=True)
        sorted_asks = sorted(asks.keys())
        delta_map: dict[tuple[int, int], int] = {}
        for k in range(min(10, len(sorted_bids), len(sorted_asks))):
            if k == 0 or (1 <= k <= 4) or float(rng.random()) < 0.5:
                tilt = math.exp(0.35 * l2_pressure) if 1 <= k <= 4 else math.exp(0.15 * l2_pressure)
                new_b = max(1_000, int(rng.integers(5_000, 20_000) * tilt))
                new_a = max(1_000, int(rng.integers(5_000, 20_000) / tilt))
                b_px = sorted_bids[k]
                a_px = sorted_asks[k]
                bids[b_px] = new_b
                asks[a_px] = new_a
                delta_map[(int(L2Side.BID), b_px)] = new_b
                delta_map[(int(L2Side.ASK), a_px)] = new_a

        delta_lvls = [(side, px, sz) for (side, px), sz in delta_map.items()]
        events.append((int(L2EventType.DELTA), ts, seq, uid, delta_lvls))

    return _make_csr_stream(events)


def test_cpp_vs_python_parity_on_synthetic_multilevel_stream() -> None:
    assert find_library_path() is not None, "Compiled C++17 libl2_replay shared library is required"
    headers, offsets, levels = _generate_synthetic_multilevel_stream(
        duration_sec=40,
        events_per_sec=5,
        seed=11,
        inject_faults=True,
    )

    parity = verify_real_l2_cpp_python_parity(
        headers,
        offsets,
        levels,
        price_scale=10_000,
        size_scale=10_000,
        max_sequence_step=1,
        ofi_levels=10,
    )

    assert parity.passed, parity.first_mismatch
    assert parity.mismatch_count == 0
    assert parity.max_abs_diff < 1e-12
    assert parity.sample_events == len(headers)
    assert parity.speedup_vs_python > 0.0


def test_strict_prefix_causality_under_future_mutation() -> None:
    start_ts = 1_711_324_800_000
    headers, offsets, levels = _generate_synthetic_multilevel_stream(
        duration_sec=120,
        events_per_sec=5,
        seed=19,
    )

    base = replay_l2_chunks_to_features(
        [(headers, offsets, levels)],
        source_id="bybit",
        symbol="BTCUSDT",
        session_date="2024-03-25",
        horizons_ms=(100, 500, 1000),
        latency_ms=25,
        grid_ms=1000,
        parity_sample_events=100,
    )

    # Pick a cutoff decision time that coincides with an exact event timestamp (`t == d_cut`).
    d_cut = start_ts + 60_000
    ts_arr = headers["exchange_timestamp"]
    assert bool(np.any(ts_arr == d_cut)), "Stream should have an event at the exact cutoff boundary"

    mut_levels = levels.copy()
    for i in range(len(headers)):
        if int(ts_arr[i]) >= d_cut:
            lo = int(offsets[i])
            hi = int(offsets[i + 1])
            mut_levels["price_ticks"][lo:hi] += 50_000
            mut_levels["size_ticks"][lo:hi] = mut_levels["size_ticks"][lo:hi] * 7 + 123_456

    mutated = replay_l2_chunks_to_features(
        [(headers, offsets, mut_levels)],
        source_id="bybit",
        symbol="BTCUSDT",
        session_date="2024-03-25",
        horizons_ms=(100, 500, 1000),
        latency_ms=25,
        grid_ms=1000,
        parity_sample_events=100,
    )

    base_before = base.features_df.filter(pl.col("ts_ms") <= d_cut)
    mut_before = mutated.features_df.filter(pl.col("ts_ms") <= d_cut)
    assert base_before.height == mut_before.height and base_before.height >= 50

    for col in ALL_L2_FEATURE_COLS:
        a = base_before[col].to_numpy().astype(np.float64)
        b = mut_before[col].to_numpy().astype(np.float64)
        np.testing.assert_array_equal(a, b, err_msg=f"Causality violation in feature {col!r} at ts <= d_cut")

    # Confirm the future mutation genuinely changed post-cutoff features.
    base_after = base.features_df.filter(pl.col("ts_ms") > d_cut)
    mut_after = mutated.features_df.filter(pl.col("ts_ms") > d_cut)
    assert not np.allclose(
        base_after["ofi_l2_l5_1s"].to_numpy(),
        mut_after["ofi_l2_l5_1s"].to_numpy(),
        equal_nan=True,
    )


def test_depth_band_ofi_decomposition_and_book_slope_math() -> None:
    """Verify L1, L2..L5, L6..L10 OFI bands, depth depletion, and book slope against exact hand math."""
    p_scale = 100
    s_scale = 100
    base_ts = 1_700_000_000_000

    # Initial 10-level symmetric book: mid = 100.00.
    # Bids: 99.90, 99.80, ..., 99.00 (size=10.0 each)
    # Asks: 100.10, 100.20, ..., 101.00 (size=10.0 each)
    snap_lvls: list[tuple[int, int, int]] = []
    for k in range(10):
        snap_lvls.append((int(L2Side.BID), (9990 - k * 10), 1000))
        snap_lvls.append((int(L2Side.ASK), (10010 + k * 10), 1000))

    events: list[tuple[int, int, int, int, list[tuple[int, int, int]]]] = [
        # t = +100ms (before grid d0 = +1000ms): symmetric snapshot
        (int(L2EventType.SNAPSHOT), base_ts + 100, 1, 1, snap_lvls),
        # t = +1200ms (in [d0, d1), d1 = +2000ms): L1 bid increases by +5.0 -> ofi_l1 = +5.0, deeper = 0.0
        (int(L2EventType.DELTA), base_ts + 1200, 2, 2, [(int(L2Side.BID), 9990, 1500)]),
        # t = +2200ms (in [d1, d2), d2 = +3000ms): L3 bid (99.70) increases by +8.0 -> ofi_l2_l5 = +8.0, others = 0
        (int(L2EventType.DELTA), base_ts + 2200, 3, 3, [(int(L2Side.BID), 9970, 1800)]),
        # t = +3200ms (in [d2, d3), d3 = +4000ms): L8 ask (100.80) decreases by -6.0 -> ofi_l6_l10 = +6.0, others = 0
        (int(L2EventType.DELTA), base_ts + 3200, 4, 4, [(int(L2Side.ASK), 10080, 400)]),
        # t = +5500ms: terminal event so d3 = +4000ms has valid forward targets
        (int(L2EventType.DELTA), base_ts + 5500, 5, 5, [(int(L2Side.ASK), 10080, 400)]),
    ]
    headers, offsets, levels = _make_csr_stream(events)

    out = replay_l2_chunks_to_features(
        [(headers, offsets, levels)],
        source_id="bybit",
        symbol="TESTUSDT",
        session_date="2024-03-25",
        horizons_ms=(100, 500),
        latency_ms=25,
        grid_ms=1000,
        max_quote_age_ms=5000,
        price_scale=p_scale,
        size_scale=s_scale,
        parity_sample_events=len(events),
    )

    df = out.features_df
    assert out.telemetry.parity_passed
    assert df.height >= 4

    # Grid row 0 (d = base_ts + 1000): symmetric book -> zero imbalance, zero OFI, symmetric slope.
    r0 = df.row(0, named=True)
    assert math.isclose(r0["top_imbalance"], 0.0, abs_tol=1e-12)
    assert math.isclose(r0["depth_imbalance_l5"], 0.0, abs_tol=1e-12)
    assert math.isclose(r0["depth_imbalance_l10"], 0.0, abs_tol=1e-12)
    assert math.isclose(r0["book_slope_imbalance"], 0.0, abs_tol=1e-12)
    # cum_bid_10 = 100, dist = 100 bps (100.00 - 99.00 = 1.00 = 100 bps), roll_depth_10 = 100 => slope = (100/100)/100 = 0.01
    assert math.isclose(r0["book_slope_bid"], 0.01, rel_tol=1e-9)
    assert math.isclose(r0["book_slope_ask"], 0.01, rel_tol=1e-9)

    # Grid row 1 (d = base_ts + 2000): ONLY L1 changed (+5.0 bid).
    r1 = df.row(1, named=True)
    assert r1["ofi_l1_1s"] > 0.0
    assert math.isclose(r1["ofi_l2_l5_1s"], 0.0, abs_tol=1e-12)
    assert math.isclose(r1["ofi_l6_l10_1s"], 0.0, abs_tol=1e-12)
    assert math.isclose(r1["depth_depletion_l5_1s"], 0.0, abs_tol=1e-12)

    # Grid row 2 (d = base_ts + 3000): ONLY L3 (inside L2..L5) changed (+8.0 bid).
    r2 = df.row(2, named=True)
    assert math.isclose(r2["ofi_l1_1s"], 0.0, abs_tol=1e-12)
    assert r2["ofi_l2_l5_1s"] > 0.0
    assert math.isclose(r2["ofi_l6_l10_1s"], 0.0, abs_tol=1e-12)
    assert r2["depth_depletion_l5_1s"] > 0.0
    # L5 bids = 15 + 10 + 18 + 10 + 10 = 63, L5 asks = 50 -> imb = 13 / 113
    assert math.isclose(r2["depth_imbalance_l5"], 13.0 / 113.0, rel_tol=1e-10)

    # Grid row 3 (d = base_ts + 4000): ONLY L8 (inside L6..L10) changed (-6.0 ask -> +6.0 OFI).
    r3 = df.row(3, named=True)
    assert math.isclose(r3["ofi_l1_1s"], 0.0, abs_tol=1e-12)
    assert math.isclose(r3["ofi_l2_l5_1s"], 0.0, abs_tol=1e-12)
    assert r3["ofi_l6_l10_1s"] > 0.0
    assert r3["book_slope_imbalance"] > 0.0


def test_chunked_streaming_matches_single_batch_bit_for_bit() -> None:
    headers, offsets, levels = _generate_synthetic_multilevel_stream(
        duration_sec=60,
        events_per_sec=5,
        seed=23,
    )

    single = replay_l2_chunks_to_features(
        [(headers, offsets, levels)],
        source_id="bybit",
        symbol="BTCUSDT",
        session_date="2024-03-25",
        horizons_ms=(100, 1000),
        parity_sample_events=50,
    )

    # Split into arbitrary tiny chunks (size 17) crossing grid boundaries.
    chunks = []
    n = len(headers)
    step = 17
    for start in range(0, n, step):
        end = min(n, start + step)
        lvl_s = int(offsets[start])
        lvl_e = int(offsets[end])
        sub_offs = offsets[start : end + 1] - lvl_s
        chunks.append((headers[start:end], sub_offs, levels[lvl_s:lvl_e]))

    chunked = replay_l2_chunks_to_features(
        chunks,
        source_id="bybit",
        symbol="BTCUSDT",
        session_date="2024-03-25",
        horizons_ms=(100, 1000),
        parity_sample_events=50,
    )

    assert single.features_df.height == chunked.features_df.height
    assert single.telemetry.total_atomic_events == chunked.telemetry.total_atomic_events
    assert single.telemetry.total_level_updates == chunked.telemetry.total_level_updates
    for col in ALL_L2_FEATURE_COLS:
        np.testing.assert_array_equal(
            single.features_df[col].to_numpy(),
            chunked.features_df[col].to_numpy(),
        )


def test_purged_oos_evaluation_zero_test_leakage_and_hac_stats() -> None:
    headers, offsets, levels = _generate_synthetic_multilevel_stream(
        duration_sec=240,
        events_per_sec=5,
        seed=31,
    )
    out = replay_l2_chunks_to_features(
        [(headers, offsets, levels)],
        source_id="bybit",
        symbol="BTCUSDT",
        session_date="2024-03-25",
        horizons_ms=(100, 500, 1000, 5000),
        latency_ms=25,
        grid_ms=1000,
        parity_sample_events=100,
    )

    eval_base, coefs_base, split_desc = evaluate_l2_feature_panel(
        out.features_df,
        horizons_ms=(100, 500, 1000, 5000),
        latency_ms=25,
        grid_ms=1000,
        ridge_alphas=(1.0, 10.0, 100.0),
        include_hgb=True,
        train_fraction=0.6,
        purge_ms=10_000,
        embargo_ms=5_000,
    )

    assert "purged" in split_desc
    assert len(eval_base) == 4 * (3 + 2)  # 4 horizons x (3 Ridge bands + 2 HGB bands)
    assert set(coefs_base.keys()) == set(ALL_L2_FEATURE_COLS)
    for res in eval_base:
        assert res.n_purged > 0
        assert res.n_train >= 10
        assert res.n_test >= 10
        assert math.isfinite(res.oos_r2)
        assert math.isfinite(res.oos_spearman_ic)
        assert math.isfinite(res.hac_t_stat)

    # Zero-leakage check: corrupt the test portion (last 35% of rows) and verify train-derived
    # selected_alpha and 1000ms fitted Ridge coefficients remain bit-for-bit identical!
    n_rows = out.features_df.height
    corrupt_start = int(n_rows * 0.65)
    mut_df = out.features_df.with_columns(
        [
            pl.when(pl.int_range(0, n_rows) >= corrupt_start)
            .then(pl.col(col) * -50.0 + 999.0)
            .otherwise(pl.col(col))
            .alias(col)
            for col in ALL_L2_FEATURE_COLS
        ]
        + [
            pl.when(pl.int_range(0, n_rows) >= corrupt_start)
            .then(pl.col("target_mid_ret_bps_1000") + 500.0)
            .otherwise(pl.col("target_mid_ret_bps_1000"))
            .alias("target_mid_ret_bps_1000")
        ]
    )

    eval_mut, coefs_mut, _ = evaluate_l2_feature_panel(
        mut_df,
        horizons_ms=(100, 500, 1000, 5000),
        latency_ms=25,
        grid_ms=1000,
        ridge_alphas=(1.0, 10.0, 100.0),
        include_hgb=False,
        train_fraction=0.6,
        purge_ms=10_000,
        embargo_ms=5_000,
    )

    for col in ALL_L2_FEATURE_COLS:
        assert coefs_base[col] == coefs_mut[col], f"Test-set leakage detected in Ridge coef {col!r}"
    base_alphas = {(r.horizon_ms, r.band_name): r.selected_alpha for r in eval_base if r.model_name == "ridge"}
    mut_alphas = {(r.horizon_ms, r.band_name): r.selected_alpha for r in eval_mut if r.model_name == "ridge"}
    assert base_alphas == mut_alphas

    # Verify sentinel exit_ts_ms == -1 rows are safely excluded even if target_valid is forced True.
    sentinel_df = out.features_df.with_columns(
        pl.when(pl.int_range(0, n_rows) == n_rows - 1)
        .then(pl.lit(-1, dtype=pl.Int64))
        .otherwise(pl.col("target_exit_ts_ms_1000"))
        .alias("target_exit_ts_ms_1000"),
        pl.when(pl.int_range(0, n_rows) == n_rows - 1)
        .then(pl.lit(True))
        .otherwise(pl.col("target_valid_1000"))
        .alias("target_valid_1000"),
    )
    eval_sentinel, _, _ = evaluate_l2_feature_panel(
        sentinel_df,
        horizons_ms=(1000,),
        latency_ms=25,
        grid_ms=1000,
        ridge_alphas=(10.0,),
        include_hgb=False,
        train_fraction=0.6,
        purge_ms=10_000,
        embargo_ms=5_000,
    )
    assert len(eval_sentinel) == 3
    assert all(math.isfinite(r.oos_r2) for r in eval_sentinel)

    # Verify HGB enforces early_stopping=False (never performs shuffled internal split on n_train > 10k).
    hgb_src = inspect.getsource(evaluate_l2_feature_panel)
    assert "early_stopping=False" in hgb_src


def test_end_to_end_bybit_zip_and_tardis_gz_replay_and_clean_json(tmp_path: Path) -> None:
    """Verify full Bybit ZIP and Tardis GZ archive replay, caching, and host-path-free JSON output."""
    raw_root = tmp_path / "raw"
    proc_root = tmp_path / "processed" / "l2"

    # Write two synthetic Bybit ob500 archives for cross-day purged evaluation.
    for day_idx, session_date in enumerate(("2024-03-25", "2024-03-26")):
        base_ts = 1_711_324_800_000 + day_idx * 86_400_000
        headers, offsets, levels = _generate_synthetic_multilevel_stream(
            duration_sec=90,
            events_per_sec=2,
            start_ts_ms=base_ts,
            seed=40 + day_idx,
        )
        zip_path = raw_root / "l2" / "bybit" / "BTCUSDT" / f"{session_date}_BTCUSDT_ob500.data.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for i in range(len(headers)):
            lo = int(offsets[i])
            hi = int(offsets[i + 1])
            bids_json: list[list[str]] = []
            asks_json: list[list[str]] = []
            for j in range(lo, hi):
                px_str = f"{levels[j]['price_ticks'] / 10_000.0:.2f}"
                sz_str = f"{levels[j]['size_ticks'] / 10_000.0:.4f}"
                if int(levels[j]["side"]) == int(L2Side.BID):
                    bids_json.append([px_str, sz_str])
                else:
                    asks_json.append([px_str, sz_str])
            payload = {
                "topic": "orderbook.500.BTCUSDT",
                "type": "snapshot" if int(headers[i]["event_type"]) == int(L2EventType.SNAPSHOT) else "delta",
                "ts": int(headers[i]["exchange_timestamp"]) + 2,
                "cts": int(headers[i]["exchange_timestamp"]),
                "data": {
                    "s": "BTCUSDT",
                    "b": bids_json,
                    "a": asks_json,
                    "seq": int(headers[i]["sequence"]),
                    "u": int(headers[i]["update_id"]),
                },
            }
            lines.append(json.dumps(payload))
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{session_date}_BTCUSDT_ob500.data", "\n".join(lines) + "\n")

    cfg = L2StudyConfig(
        source_id="bybit",
        symbols=("BTCUSDT",),
        session_dates=("2024-03-25", "2024-03-26"),
        horizons_ms=(100, 1000),
        latency_ms=25,
        grid_ms=1000,
        purge_ms=5_000,
        embargo_ms=5_000,
        parity_sample_events=50,
        include_hgb=False,
    )
    study = run_real_l2_study(
        cfg,
        raw_root=raw_root,
        processed_root=proc_root,
        download_missing=False,
        recompute=True,
        require_cpp=True,
    )

    sym_res = study.by_symbol["BTCUSDT"]
    assert sym_res.aggregate_telemetry["backend"] == "cpp"
    assert sym_res.aggregate_telemetry["all_parity_passed"] is True
    assert "cross_day_purged" in sym_res.split_description
    assert (proc_root / "l2_study_summary.json").is_file()

    # Second run loads cleanly from SHA-256-verified Parquet cache.
    study_cached = run_real_l2_study(
        cfg,
        raw_root=raw_root,
        processed_root=proc_root,
        download_missing=False,
        recompute=False,
        require_cpp=True,
    )
    assert study_cached.to_dict()["by_symbol"]["BTCUSDT"]["horizon_results"] == study.to_dict()["by_symbol"]["BTCUSDT"]["horizon_results"]

    # Strict JSON serialization + zero workstation path check.
    serialized = json.dumps(study.to_dict(), allow_nan=False, sort_keys=True)
    assert str(tmp_path) not in serialized
    assert "/" + "Users" + "/" not in serialized
    assert "/" + "home" + "/" not in serialized

    # Verify Tardis incremental_book_L2 .csv.gz parser & C++17 replay path too.
    tardis_path = tmp_path / "2024-03-01_BTCUSDT.csv.gz"
    base_us = 1_709_251_200_100_000
    with gzip.open(tardis_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["exchange", "symbol", "timestamp", "local_timestamp", "is_snapshot", "side", "price", "amount"],
        )
        writer.writeheader()
        for k in range(10):
            writer.writerow(
                {
                    "exchange": "binance-futures",
                    "symbol": "BTCUSDT",
                    "timestamp": base_us,
                    "local_timestamp": base_us + 500,
                    "is_snapshot": "true",
                    "side": "bid",
                    "price": f"{61200.0 - k * 0.1:.1f}",
                    "amount": f"{1.0 + 0.1 * k:.3f}",
                }
            )
            writer.writerow(
                {
                    "exchange": "binance-futures",
                    "symbol": "BTCUSDT",
                    "timestamp": base_us,
                    "local_timestamp": base_us + 500,
                    "is_snapshot": "true",
                    "side": "ask",
                    "price": f"{61200.1 + k * 0.1:.1f}",
                    "amount": f"{1.0 + 0.1 * k:.3f}",
                }
            )
        for step in range(1, 25):
            ts_u = base_us + step * 500_000
            writer.writerow(
                {
                    "exchange": "binance-futures",
                    "symbol": "BTCUSDT",
                    "timestamp": ts_u,
                    "local_timestamp": ts_u + 400,
                    "is_snapshot": "false",
                    "side": "bid",
                    "price": "61200.0",
                    "amount": f"{1.2 + 0.05 * (step % 4):.3f}",
                }
            )

    tardis_out = replay_l2_archive(
        tardis_path,
        source_id="tardis",
        symbol="BTCUSDT",
        session_date="2024-03-01",
        horizons_ms=(100, 1000),
        parity_sample_events=25,
    )
    assert tardis_out.telemetry.backend == "cpp"
    assert tardis_out.telemetry.parity_passed is True
    assert tardis_out.telemetry.total_atomic_events == 25
    assert tardis_out.features_df.height >= 10


def test_tardis_reconnect_snapshot_opens_a_new_segment(tmp_path: Path) -> None:
    """Tardis has no update IDs, so a mid-file snapshot is the only sign of a feed reconnect."""
    from lob_forge.l2_study import iter_tardis_csr_chunks

    base_us = 1_704_067_200_000_000
    rows = ["exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount"]

    def _event(ms: int, snapshot: bool, levels: list[tuple[str, float, float]]) -> None:
        ts = base_us + ms * 1_000
        rows.extend(f"binance-futures,BTCUSDT,{ts},{ts},{str(snapshot).lower()},{s},{p},{q}" for s, p, q in levels)

    for start_ms, bid in ((0, 100.0), (3_500, 200.0)):
        _event(start_ms, True, [("bid", bid, 1.0), ("ask", bid + 1.0, 1.0)])
        for step in range(1, 31):
            _event(start_ms + step * 100, False, [("bid", bid, 1.0 + step % 3)])
    path = tmp_path / "book.csv"
    path.write_text("\n".join(rows) + "\n")

    out = replay_l2_chunks_to_features(
        iter_tardis_csr_chunks(path),
        source_id="tardis",
        symbol="BTCUSDT",
        session_date="2024-01-01",
        horizons_ms=(1_000,),
        parity_sample_events=0,
    )
    assert out.telemetry.events_rejected == 0
    assert out.telemetry.snapshot_count == out.telemetry.snapshot_resets == 2
    # Nothing traded: a return or target other than zero can only come from bridging the outage.
    assert out.features_df["ret_1s_bps"].drop_nans().abs().max() == 0.0
    assert out.features_df["target_mid_ret_bps_1000"].drop_nans().abs().max() == 0.0


def _bybit_snapshot_zip(path: Path, bids: list[list[str]], asks: list[list[str]]) -> Path:
    message = {"type": "snapshot", "ts": 1, "cts": 1, "data": {"s": "X", "b": bids, "a": asks, "u": 1, "seq": 1}}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("x.data", json.dumps(message))
    return path


def test_bybit_parser_refuses_to_round_ticks(tmp_path: Path) -> None:
    # At 10,000 ticks per unit a resting 0.00003 would round to zero, which deletes the level.
    path = _bybit_snapshot_zip(tmp_path / "x.data.zip", [["65000.1", "0.00003"], ["65000.0", "1.5"]], [["65000.2", "0"]])
    with pytest.raises(ValueError, match="size 3e-05 is not a whole number of ticks at size_scale=10000"):
        list(iter_bybit_csr_chunks(path))

    ((_, offsets, levels),) = iter_bybit_csr_chunks(path, size_scale=100_000)
    assert offsets.tolist() == [0, 3]
    assert levels["side"].tolist() == [int(L2Side.BID), int(L2Side.BID), int(L2Side.ASK)]
    assert levels["price_ticks"].tolist() == [650_001_000, 650_000_000, 650_002_000]
    assert levels["size_ticks"].tolist() == [3, 150_000, 0]


@pytest.mark.parametrize("pair", [["1.0"], ["1.0", "2", "3"], ["1.0", "nan"], ["1e30", "1"]])
def test_bybit_parser_rejects_malformed_levels(tmp_path: Path, pair: list[str]) -> None:
    path = _bybit_snapshot_zip(tmp_path / "x.data.zip", [["0.5", "1"], pair], [["2.0", "1"]])
    with pytest.raises(ValueError, match="Bybit order-book level|not a whole number of ticks"):
        list(iter_bybit_csr_chunks(path))


def test_tardis_parser_refuses_to_merge_neighbouring_prices(tmp_path: Path) -> None:
    path = tmp_path / "doge.csv"
    rows = [("bid", "0.17342", "10"), ("bid", "0.17341", "20"), ("bid", "0.17341", "30"), ("ask", "0.17351", "5")]
    path.write_text(
        "timestamp,local_timestamp,is_snapshot,side,price,amount\n"
        + "".join(f"1711324800000000,1711324800000100,true,{side},{px},{sz}\n" for side, px, sz in rows)
    )
    with pytest.raises(ValueError, match="price 0.17342 is not a whole number of ticks at price_scale=10000"):
        list(iter_tardis_csr_chunks(path))

    ((_, offsets, levels),) = iter_tardis_csr_chunks(path, price_scale=100_000)
    assert offsets.tolist() == [0, 3]
    assert levels["price_ticks"].tolist() == [17_342, 17_341, 17_351]
    assert levels["size_ticks"].tolist() == [100_000, 300_000, 50_000]  # The repeated price keeps its last size.


def test_inner_ridge_validation_purges_overlapping_labels_on_short_series(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 60
    rng = np.random.default_rng(5)
    x = rng.normal(size=(n, 2))
    y = rng.normal(size=n)
    ts = np.arange(n, dtype=np.int64) * 1_000
    exits = ts + 5_025
    fitted: list[int] = []

    class RecordingRidge(l2_study.Ridge):  # type: ignore[misc]
        def fit(self, x_fit: NDArray[np.float64], y_fit: NDArray[np.float64]) -> Any:
            fitted.append(len(y_fit))
            return super().fit(x_fit, y_fit)

    monkeypatch.setattr(l2_study, "Ridge", RecordingRidge)
    _, n_val = _select_ridge_alpha_purged(
        x, y, ts, exits, ridge_alphas=(1.0, 10.0), purge_ms=60_000, embargo_ms=60_000
    )
    val_start = n - n_val
    assert n_val == 15
    assert fitted == [40, 40]
    assert exits[fitted[0] - 1] < ts[val_start] <= exits[fitted[0]]

    # When every label reaches into validation there is nothing to select on.
    assert _select_ridge_alpha_purged(
        x, y, ts, ts + 60_000, ridge_alphas=(1.0, 10.0), purge_ms=60_000, embargo_ms=60_000
    ) == (1.0, 0)
