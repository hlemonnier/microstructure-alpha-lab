import numpy as np
import polars as pl
import pytest

from lob_forge.data_pipeline import (
    BASE_FEATURE_COLS,
    QuoteTickStream,
    TradeTickStream,
    attach_target,
    build_microstructure_features,
    compute_forward_target,
)
from lob_forge.models import (
    AlphaSignalModel,
    FoldStandardizer,
    HGBExpectedEdge,
    PurgedWalkForwardCV,
    RidgeExpectedEdge,
    analyze_horizon_latency_decay,
    decay_results_to_dataframe,
    generate_oos_walk_forward_alpha,
    long_net_edge_bps,
    run_purged_taker_walk_forward,
    short_net_edge_bps,
    simulate_non_overlapping_taker,
    split_development_and_holdout,
)


def _synthetic_market(n_seconds: int = 300, seed: int = 11) -> tuple[QuoteTickStream, TradeTickStream]:
    """Generate a synthetic tick stream where short-horizon OFI predicts future mid return."""
    rng = np.random.default_rng(seed)
    base_ts = 1_711_000_000_000  # 2024-03-21 UTC
    step_ms = 200
    n_ticks = n_seconds * (1_000 // step_ms)
    ts = base_ts + np.arange(n_ticks, dtype=np.int64) * step_ms

    # Latent order-flow pressure that persists for ~400-800ms and drives price.
    pressure = np.zeros(n_ticks)
    for k in range(1, n_ticks):
        pressure[k] = 0.65 * pressure[k - 1] + rng.normal(0.0, 1.0)

    mid = np.empty(n_ticks)
    mid[0] = 50_000.0
    for k in range(1, n_ticks):
        # Lagged pressure drives next tick return (causal!).
        ret_bps = 0.45 * pressure[k - 1] + rng.normal(0.0, 0.35)
        mid[k] = mid[k - 1] * (1.0 + ret_bps * 1e-4)

    spread = 1.0
    bid = np.round(mid - spread / 2.0, 2)
    ask = np.round(mid + spread / 2.0, 2)
    # Imbalance reflects current pressure.
    bqty = np.clip(10.0 + 4.0 * pressure + rng.normal(0.0, 0.5, size=n_ticks), 0.5, 50.0)
    aqty = np.clip(10.0 - 4.0 * pressure + rng.normal(0.0, 0.5, size=n_ticks), 0.5, 50.0)

    quotes = QuoteTickStream(ts, bid, ask, bqty, aqty)
    is_sell = pressure < 0.0
    t_qty = np.clip(np.abs(pressure) * 0.5 + 0.1, 0.05, 10.0)
    trades = TradeTickStream(ts, mid.copy(), t_qty, is_sell)
    return quotes, trades


def test_exact_multiplicative_net_edge_algebra() -> None:
    entry_bid = np.array([100.0, 200.0])
    entry_ask = np.array([100.1, 200.2])
    exit_bid = np.array([101.0, 199.5])
    exit_ask = np.array([101.1, 199.7])

    long_gross = 10_000.0 * (exit_bid - entry_ask) / entry_ask
    short_gross = 10_000.0 * (entry_bid - exit_ask) / entry_bid

    for fee_bps in (0.0, 1.5, 5.0, 10.0):
        c = fee_bps * 1e-4
        exact_long_net = 10_000.0 * (exit_bid * (1.0 - c) - entry_ask * (1.0 + c)) / entry_ask
        exact_short_net = 10_000.0 * (entry_bid * (1.0 - c) - exit_ask * (1.0 + c)) / entry_bid
        np.testing.assert_allclose(long_net_edge_bps(long_gross, fee_bps), exact_long_net, atol=1e-10)
        np.testing.assert_allclose(short_net_edge_bps(short_gross, fee_bps), exact_short_net, atol=1e-10)


def test_fold_standardizer_fits_strictly_on_train_and_handles_nans() -> None:
    x_train = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, np.nan], [4.0, 30.0]])
    x_test = np.array([[1e9, np.nan], [-1e9, 20.0]])
    scaler = FoldStandardizer.fit(x_train, clip_z=5.0)
    z_test = scaler.transform(x_test)
    assert np.all(np.isfinite(z_test))
    assert float(np.max(np.abs(z_test))) <= 5.0
    assert scaler.means[1] == pytest.approx(20.0)


def test_purged_walk_forward_cv_enforces_disjoint_purged_embargoed_folds() -> None:
    # 5 days, 10 bars/day, 1000ms apart, each label spans 3000ms.
    dates: list[str] = []
    ts_list: list[int] = []
    end_list: list[int] = []
    t = 0
    for day in range(1, 6):
        for _ in range(10):
            dates.append(f"2024-03-2{day}")
            ts_list.append(t)
            end_list.append(t + 3_000)
            t += 1_000
    ts_arr = np.array(ts_list, dtype=np.int64)
    end_arr = np.array(end_list, dtype=np.int64)

    cv = PurgedWalkForwardCV(purge_ms=1_000, embargo_ms=2_000)
    folds = cv.split_by_dates(dates, timestamps_ms=ts_arr, label_end_ms=end_arr, min_train_days=2, val_days=1, test_days=1)
    assert len(folds) == 2

    all_test: list[int] = []
    for fold in folds:
        val_start = int(ts_arr[fold.val_idx].min())
        test_start = int(ts_arr[fold.test_idx].min())
        # Every train row label must finish strictly before val_start - embargo_ms.
        assert bool(np.all(end_arr[fold.train_idx] < val_start - 2_000))
        assert bool(np.all(end_arr[fold.val_idx] < test_start - 2_000))
        assert fold.train_purged >= 5
        assert fold.val_purged >= 5
        assert set(fold.train_idx).isdisjoint(fold.val_idx)
        assert set(fold.train_idx).isdisjoint(fold.test_idx)
        assert set(fold.val_idx).isdisjoint(fold.test_idx)
        all_test.extend(fold.test_idx.tolist())
    # OOS test windows are strictly disjoint across folds.
    assert len(all_test) == len(set(all_test))

    row_folds = cv.split_by_rows(100, train_size=40, validation_size=20, test_size=20, prediction_horizon_rows=3, embargo_rows=2)
    assert len(row_folds) == 2


def test_expected_edge_models_and_hgb_disables_early_stopping() -> None:
    rng = np.random.default_rng(19)
    n = 400
    x = rng.normal(0.0, 1.0, size=(n, 4))
    y_long = 2.5 * x[:, 0] - 0.5 + rng.normal(0.0, 0.2, size=n)
    y_short = -2.5 * x[:, 0] - 0.5 + rng.normal(0.0, 0.2, size=n)

    ridge = RidgeExpectedEdge(alpha=1.0).fit(x[:300], y_long[:300], y_short[:300])
    hgb = HGBExpectedEdge(max_iter=40, min_samples_leaf=10, random_state=42).fit(x[:300], y_long[:300], y_short[:300])

    # Confirm HGB does NOT use shuffled internal early_stopping split.
    assert hgb._long_model is not None and hgb._long_model.early_stopping is False
    assert hgb._short_model is not None and hgb._short_model.early_stopping is False

    for model in (ridge, hgb):
        act_zero_fee = model.predict_action(x[300:], one_way_cost_bps=0.0, edge_threshold_bps=0.0)
        act_high_fee = model.predict_action(x[300:], one_way_cost_bps=50.0, edge_threshold_bps=0.0)
        assert int(np.sum(act_zero_fee != 0)) > 20
        assert int(np.sum(act_high_fee != 0)) == 0  # High fees shut down unprofitable trades!

    for backend in ("ridge", "hgb"):
        alpha_model = AlphaSignalModel(backend=backend, alpha=1.0, max_iter=30, min_samples_leaf=10)
        alpha_model.fit(x[:300], y_long[:300])
        preds = alpha_model.predict_alpha_bps(x[300:])
        corr = float(np.corrcoef(preds, y_long[300:])[0, 1])
        assert corr > 0.85


def test_analyze_horizon_latency_decay_measures_signal_and_decomposition() -> None:
    quotes, trades = _synthetic_market(n_seconds=240, seed=21)
    df = build_microstructure_features(quotes, trades, grid_ms=1_000)
    feat_cols = [c for c in BASE_FEATURE_COLS if c in ("top_imbalance", "microprice_dev_bps", "ofi_200ms", "ofi_1s", "tfi_1s", "ret_1s_bps")]

    points = analyze_horizon_latency_decay(
        df,
        quotes,
        feat_cols,
        horizons_ms=[200, 1_000, 5_000],
        latencies_ms=[0, 200],
        train_frac=0.6,
        min_tick=0.01,
        compute_decomposition=True,
    )
    assert len(points) == 6
    out_df = decay_results_to_dataframe(points)
    assert out_df.height == 6

    # Short-horizon zero-latency IC must be strongly positive on our causal pressure market.
    p_fast = next(p for p in points if p.horizon_ms == 200 and p.latency_ms == 0)
    p_slow = next(p for p in points if p.horizon_ms == 5_000 and p.latency_ms == 200)
    assert p_fast.pearson_ic > 0.3
    assert p_fast.decile_spread_bps > 0.0
    assert p_fast.pearson_ic > p_slow.pearson_ic
    assert np.isfinite(p_fast.total_log_loss)
    assert np.isfinite(p_fast.movement_binary_log_loss)


def test_non_overlapping_taker_walk_forward_and_holdout_split() -> None:
    # Verify non-overlapping holding lock blocks trades before exit_ts_ms.
    actions = np.array([1, 1, 1, -1], dtype=np.int8)
    d_ts = np.array([0, 1000, 2000, 5000], dtype=np.int64)
    x_ts = np.array([3000, 4000, 5000, 8000], dtype=np.int64)
    lg = np.array([2.0, 2.0, 2.0, 2.0])
    sg = np.array([-2.0, -2.0, -2.0, 3.0])
    _, net, side = simulate_non_overlapping_taker(actions, d_ts, x_ts, lg, sg, one_way_cost_bps=0.0)
    np.testing.assert_array_equal(side, [1, 0, 0, -1])
    np.testing.assert_allclose(net, [2.0, 0.0, 0.0, 3.0])

    # Multi-day walk-forward taker + OOS alpha generation + terminal holdout enforcement.
    quotes, trades = _synthetic_market(n_seconds=200, seed=33)
    df = build_microstructure_features(quotes, trades, grid_ms=1_000)
    target = compute_forward_target(df["decision_time_ms"].to_numpy(), quotes, latency_ms=0, horizon_ms=1_000)
    df = attach_target(df, target).filter(pl.col("target_valid") & ~pl.col("is_stale"))

    # Assign 5 artificial chronological calendar dates (4 dev + 1 holdout).
    n = df.height
    day_idx = np.minimum((np.arange(n) * 5) // n, 4)
    day_labels = [f"2024-03-2{d + 1}" for d in day_idx]
    df = df.with_columns(pl.Series("source_date", day_labels))

    dev_df, hold_df = split_development_and_holdout(
        df,
        development_dates=["2024-03-21", "2024-03-22", "2024-03-23", "2024-03-24"],
        holdout_dates=["2024-03-25"],
        purge_ms=1_000,
    )
    assert hold_df.height > 0
    assert int(dev_df["exit_ts_ms"].max()) < int(hold_df["decision_time_ms"].min())  # type: ignore[arg-type]

    cv = PurgedWalkForwardCV(purge_ms=1_000, embargo_ms=1_000)
    folds = cv.split_by_dates(
        dev_df["source_date"].to_list(),
        timestamps_ms=dev_df["decision_time_ms"].to_numpy(),
        label_end_ms=dev_df["exit_ts_ms"].to_numpy(),
        min_train_days=2,
        val_days=1,
        test_days=1,
    )
    assert len(folds) == 1

    feat_cols = ["top_imbalance", "ofi_1s", "tfi_1s", "spread_bps"]
    summaries = run_purged_taker_walk_forward(
        dev_df,
        feat_cols,
        folds,
        model_type="ridge",
        taker_fee_bps_grid=(0.0, 5.0),
        edge_thresholds_bps=(0.0, 0.5),
        bootstrap_block_size=5.0,
        bootstrap_samples=200,
    )
    assert len(summaries) == 2
    assert summaries[0].n_oos_bars > 0
    assert 0.0 <= summaries[0].dsr.dsr <= 1.0

    sig_ts, sig_alpha, sig_vol = generate_oos_walk_forward_alpha(dev_df, feat_cols, folds, backend="ridge")
    assert sig_ts.shape == sig_alpha.shape == sig_vol.shape
    assert sig_ts.size == folds[0].test_idx.size

    with pytest.raises(ValueError, match="training/validation only"):
        run_purged_taker_walk_forward(
            dev_df,
            feat_cols,
            folds,
            selection_metric="test_net_pnl",
        )
