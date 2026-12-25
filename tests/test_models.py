import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import Ridge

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
    OnlineRLSAlpha,
    PurgedWalkForwardCV,
    RidgeExpectedEdge,
    _predict_3class_probs,
    analyze_horizon_latency_decay,
    compare_batch_vs_online_rls,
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


@pytest.mark.filterwarnings("error")
def test_direction_probabilities_keep_inverse_regularization() -> None:
    train = np.arange(-3, 4, dtype=np.float64)[:, None]
    labels = np.array([-1, -1, 0, 0, 0, 1, 1], dtype=np.int8)
    test = np.array([[-2.0], [0.0], [2.0]])
    probs = _predict_3class_probs(train, labels, test, c_reg=0.25)

    # Reference probabilities from the original C=0.25 fit, columns ordered -1, 0, +1.
    np.testing.assert_allclose(probs[0], [0.513347, 0.418642, 0.068011], atol=2e-4)
    np.testing.assert_allclose(probs[2], probs[0, ::-1], atol=1e-8)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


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


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("alpha", [0.5, 10.0, 250.0])
def test_online_rls_matches_closed_form_ridge_when_lambda_is_one(
    fit_intercept: bool,
    alpha: float,
) -> None:
    rng = np.random.default_rng(101)
    n_train, n_test, d = 250, 80, 6
    # Deliberately include non-zero means, correlations, and scales > 10.
    x_tr = rng.normal(loc=4.0, scale=8.0, size=(n_train, d))
    x_tr[:, 1] = 0.85 * x_tr[:, 0] + rng.normal(0.0, 2.0, size=n_train)
    true_w = np.array([1.2, -0.7, 0.4, 0.0, -1.5, 0.9])
    y_tr = 3.25 + x_tr @ true_w + rng.normal(0.0, 1.5, size=n_train)
    x_te = rng.normal(loc=4.0, scale=8.0, size=(n_test, d))

    ridge = Ridge(alpha=alpha, fit_intercept=fit_intercept)
    ridge.fit(x_tr, y_tr)
    ridge_preds = ridge.predict(x_te)

    # 1) Pure sequential Sherman-Morrison updates from cold start.
    rls_seq = OnlineRLSAlpha(
        forgetting_factor=1.0,
        init_ridge_alpha=alpha,
        fit_intercept=fit_intercept,
        standardize="none",
    )
    for i in range(n_train):
        rls_seq.update(x_tr[i], float(y_tr[i]))

    np.testing.assert_allclose(rls_seq.coef_, ridge.coef_, atol=1e-9, rtol=1e-9)
    assert rls_seq.intercept_ == pytest.approx(float(ridge.intercept_), abs=1e-9)
    np.testing.assert_allclose(rls_seq.predict(x_te), ridge_preds, atol=1e-8, rtol=1e-8)

    # 2) Half warm-start + half streaming delayed-label release -> exact full Ridge!
    split = n_train // 2
    rls_hybrid = OnlineRLSAlpha(
        forgetting_factor=1.0,
        init_ridge_alpha=alpha,
        fit_intercept=fit_intercept,
        standardize="none",
    ).warm_start(x_tr[:split], y_tr[:split])
    rem = n_train - split
    d_ts = np.arange(rem + 1, dtype=np.int64) * 1_000
    ex_ts = d_ts + 1_000
    # Append one dummy probe row at the end so all `rem` labels release before final state.
    x_stream = np.vstack([x_tr[split:], np.zeros((1, d))])
    y_stream = np.concatenate([y_tr[split:], [np.nan]])
    rls_hybrid.predict_and_update_stream(x_stream, y_stream, d_ts, ex_ts)

    np.testing.assert_allclose(rls_hybrid.coef_, ridge.coef_, atol=1e-9, rtol=1e-9)
    assert rls_hybrid.intercept_ == pytest.approx(float(ridge.intercept_), abs=1e-9)
    np.testing.assert_allclose(rls_hybrid.predict(x_te), ridge_preds, atol=1e-8, rtol=1e-8)

    # 3) Warm-start with FoldStandardizer matches AlphaSignalModel(backend="ridge").
    if fit_intercept:
        alpha_model = AlphaSignalModel(backend="ridge", alpha=alpha).fit(x_tr, y_tr)
        rls_std = OnlineRLSAlpha(
            forgetting_factor=1.0,
            init_ridge_alpha=alpha,
            fit_intercept=True,
            standardize="warm_start",
        ).warm_start(x_tr, y_tr)
        np.testing.assert_allclose(rls_std.predict(x_te), alpha_model.predict_alpha_bps(x_te), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("standardize", ["online", "warm_start", "none"])
def test_online_rls_strict_delayed_label_causality(
    standardize: str,
) -> None:
    rng = np.random.default_rng(77)
    n, d = 160, 5
    x_warm = rng.normal(size=(40, d))
    y_warm = x_warm[:, 0] * 1.5 + rng.normal(0.0, 0.2, size=40)

    x_stream = rng.normal(size=(n, d))
    y_stream = x_stream[:, 0] * 1.5 - x_stream[:, 1] * 0.8 + rng.normal(0.0, 0.3, size=n)
    d_ts = np.arange(n, dtype=np.int64) * 1_000
    # Mix 5s and variable overlapping horizons so exit_ts_ms is non-monotonic and spans future bars.
    horizons = np.where((np.arange(n) % 4) == 0, 7_000, 5_000).astype(np.int64)
    ex_ts = d_ts + horizons

    def _run(x_in: np.ndarray, y_in: np.ndarray, ex_in: np.ndarray) -> np.ndarray:
        rls = OnlineRLSAlpha(
            half_life_seconds=30.0,
            init_ridge_alpha=5.0,
            standardize=standardize,  # type: ignore[arg-type]
        )
        if standardize == "warm_start":
            rls.warm_start(x_warm, y_warm, timestamps_ms=np.arange(-40, 0, dtype=np.int64) * 1_000)
        return rls.predict_and_update_stream(x_in, y_in, d_ts, ex_in)

    base_preds = _run(x_stream, y_stream, ex_ts)

    t_cut = 85
    d_cut = int(d_ts[t_cut])

    # 1) Mutate ALL labels whose exit_ts_ms > d_cut (including overlapping bars BEFORE t_cut!).
    y_poison_labels = y_stream.copy()
    unreleased_mask = ex_ts > d_cut
    assert bool(np.any(unreleased_mask & (np.arange(n) < t_cut)))
    y_poison_labels[unreleased_mask] += 1e6
    preds_label_mut = _run(x_stream, y_poison_labels, ex_ts)
    assert np.array_equal(preds_label_mut[: t_cut + 1], base_preds[: t_cut + 1])

    # 2) Mutate BOTH features AND labels for all bars strictly after t_cut (all have exit_ts_ms > d_cut).
    x_poison_future = x_stream.copy()
    y_poison_future = y_stream.copy()
    x_poison_future[t_cut + 1 :] += 1e4
    y_poison_future[t_cut + 1 :] -= 1e6
    preds_future_mut = _run(x_poison_future, y_poison_future, ex_ts)
    assert np.array_equal(preds_future_mut[: t_cut + 1], base_preds[: t_cut + 1])

    # 3) Exact boundary test: bar with exit_ts_ms == d_cut IS released at t_cut,
    #    while bar with exit_ts_ms == d_cut + 1 is NOT released at t_cut!
    ex_boundary = d_ts + 5_000
    base_b = _run(x_stream, y_stream, ex_boundary)
    # Bar k = t_cut - 5 has exit_ts_ms == d_cut -> mutating y[k] MUST affect pred[t_cut]!
    y_boundary_hit = y_stream.copy()
    y_boundary_hit[t_cut - 5] += 500.0
    preds_hit = _run(x_stream, y_boundary_hit, ex_boundary)
    assert np.array_equal(preds_hit[:t_cut], base_b[:t_cut])
    assert preds_hit[t_cut] != base_b[t_cut]

    # Push exit_ts_ms[t_cut - 5] to d_cut + 1 -> mutating y[t_cut - 5] MUST have 0.0 effect at <= t_cut!
    ex_plus1 = ex_boundary.copy()
    ex_plus1[t_cut - 5] = d_cut + 1
    base_plus1 = _run(x_stream, y_stream, ex_plus1)
    preds_plus1 = _run(x_stream, y_boundary_hit, ex_plus1)
    assert np.array_equal(preds_plus1[: t_cut + 1], base_plus1[: t_cut + 1])

    # 4) Zero-horizon guard: even if exit_ts_ms[t_cut] == d_cut, y[t_cut] MUST NOT leak into pred[t_cut].
    ex_zero = d_ts.copy()
    base_zero = _run(x_stream, y_stream, ex_zero)
    y_self_mut = y_stream.copy()
    y_self_mut[t_cut] += 1e6
    preds_self_mut = _run(x_stream, y_self_mut, ex_zero)
    assert np.array_equal(preds_self_mut[: t_cut + 1], base_zero[: t_cut + 1])


def test_online_rls_adapts_faster_than_static_ridge_under_regime_flip_and_comparison() -> None:
    rng = np.random.default_rng(2025)
    n_train = 600
    n_test = 1_200
    d = 4
    w_regime1 = np.array([2.5, -1.5, 0.8, 0.0])
    w_regime2 = -w_regime1  # Exact sign flip!

    x_tr = rng.normal(size=(n_train, d))
    y_tr = x_tr @ w_regime1 + rng.normal(0.0, 0.4, size=n_train)
    ts_tr = np.arange(n_train, dtype=np.int64) * 1_000

    # Test period starts in Regime 1 for 200s, then flips abruptly to Regime 2 for 1,000s.
    x_te = rng.normal(size=(n_test, d))
    y_te = np.empty(n_test, dtype=np.float64)
    y_te[:200] = x_te[:200] @ w_regime1 + rng.normal(0.0, 0.4, size=200)
    y_te[200:] = x_te[200:] @ w_regime2 + rng.normal(0.0, 0.4, size=n_test - 200)
    d_ts_te = (n_train + np.arange(n_test, dtype=np.int64)) * 1_000
    ex_ts_te = d_ts_te + 5_000  # 5s delayed label release

    static_ridge = AlphaSignalModel(backend="ridge", alpha=10.0).fit(x_tr, y_tr)
    static_preds = static_ridge.predict_alpha_bps(x_te)

    rls = OnlineRLSAlpha(
        half_life_seconds=45.0,
        init_ridge_alpha=10.0,
        standardize="warm_start",
    ).warm_start(x_tr, y_tr, timestamps_ms=ts_tr)
    rls_preds = rls.predict_and_update_stream(x_te, y_te, d_ts_te, ex_ts_te)

    post_flip = slice(350, n_test)
    mse_static = float(np.mean((y_te[post_flip] - static_preds[post_flip]) ** 2))
    mse_rls = float(np.mean((y_te[post_flip] - rls_preds[post_flip]) ** 2))
    corr_static = float(np.corrcoef(static_preds[post_flip], y_te[post_flip])[0, 1])
    corr_rls = float(np.corrcoef(rls_preds[post_flip], y_te[post_flip])[0, 1])

    assert mse_rls < 0.15 * mse_static
    assert corr_static < -0.5
    assert corr_rls > 0.85
    assert float(rls.coef_[0]) < -1.0  # Weight flipped sign to track Regime 2!

    # End-to-end compare_batch_vs_online_rls on a 3-day synthetic DataFrame with intraday flip.
    day_ms = 86_400_000
    n_per_day = 480  # 1 bar per 3 minutes across 24h
    step_ms = day_ms // n_per_day
    rows_x: list[np.ndarray] = []
    rows_y: list[np.ndarray] = []
    rows_d: list[np.ndarray] = []
    rows_ex: list[np.ndarray] = []
    rows_date: list[str] = []
    rows_hr: list[np.ndarray] = []

    base_epoch = 1_711_000_000_000 - (1_711_000_000_000 % day_ms)
    for day_idx, day_str in enumerate(["2024-03-21", "2024-03-22", "2024-03-23"]):
        xd = rng.normal(size=(n_per_day, d))
        dts = base_epoch + day_idx * day_ms + np.arange(n_per_day, dtype=np.int64) * step_ms
        hrs = ((dts % day_ms) // 3_600_000).astype(np.int8)
        # Day 0: Regime 1; Day 1 & Day 2: Regime 1 in first 6h, Regime 2 in remaining 18h!
        if day_idx == 0:
            yd = xd @ w_regime1 + rng.normal(0.0, 0.5, size=n_per_day)
        else:
            w_t = np.where((hrs < 6)[:, None], w_regime1[None, :], w_regime2[None, :])
            yd = np.sum(xd * w_t, axis=1) + rng.normal(0.0, 0.5, size=n_per_day)
        rows_x.append(xd)
        rows_y.append(yd)
        rows_d.append(dts)
        rows_ex.append(dts + step_ms)
        rows_date.extend([day_str] * n_per_day)
        rows_hr.append(hrs)

    x_full = np.vstack(rows_x)
    df = pl.DataFrame(
        {
            "decision_time_ms": np.concatenate(rows_d),
            "exit_ts_ms": np.concatenate(rows_ex),
            "source_date": rows_date,
            "utc_hour": np.concatenate(rows_hr),
            "mid_ret_bps": np.concatenate(rows_y),
            "f0": x_full[:, 0],
            "f1": x_full[:, 1],
            "f2": x_full[:, 2],
            "f3": x_full[:, 3],
        }
    )
    cv = PurgedWalkForwardCV(purge_ms=step_ms, embargo_ms=step_ms)
    folds = cv.split_by_dates(
        df["source_date"].to_list(),
        timestamps_ms=df["decision_time_ms"].to_numpy(),
        label_end_ms=df["exit_ts_ms"].to_numpy(),
        min_train_days=1,
        val_days=0,
        test_days=1,
    )
    comp = compare_batch_vs_online_rls(
        df,
        ["f0", "f1", "f2", "f3"],
        folds,
        target_col="mid_ret_bps",
        half_lives_sec=(3_600.0, 14_400.0),
        ridge_alpha=10.0,
    )
    assert comp.n_folds == 2
    assert comp.oos_dates == ("2024-03-22", "2024-03-23")
    assert comp.best_online_rls.oos_mse < comp.batch_ridge.oos_mse
    assert comp.best_online_rls.spearman_ic > comp.batch_ridge.spearman_ic
    assert comp.best_online_rls.mse_improvement_hac is not None
    assert comp.best_online_rls.mse_improvement_hac.t_stat > 5.0
    assert comp.best_online_rls.mean_weight_l2_drift > 0.0
    assert comp.batch_ridge.mean_weight_l2_drift == 0.0
    assert comp.best_online_rls.intraday_mse_improvement_gain > 0.0
    assert len(comp.intraday_hourly_mse_diff[comp.best_online_rls.model_name]) == 24


def test_online_rls_covariance_stability_in_flat_regime() -> None:
    for maintain_prior in (True, False):
        rls = OnlineRLSAlpha(
            forgetting_factor=0.95,
            init_ridge_alpha=10.0,
            standardize="none",
            min_p_diag=1e-8,
            max_p_diag=2.0,
            maintain_ridge_prior=maintain_prior,
        )
        # Feed 400 constant/zero rows (extreme flat regime where naive RLS covariance blows up).
        x_flat = np.zeros(4, dtype=np.float64)
        for _ in range(400):
            rls.update(x_flat, 0.0)
        p = rls._p
        assert bool(np.isfinite(p).all())
        assert bool(np.isfinite(rls.coef_).all())
        np.testing.assert_allclose(p, p.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(p)
        assert float(np.min(eigvals)) >= -1e-12
        diag = np.diag(p)
        assert float(np.min(diag)) >= 1e-8 - 1e-12
        assert float(np.max(diag)) <= 2.0 + 1e-12


@pytest.mark.parametrize("standardize", ["online", "warm_start", "none"])
def test_online_rls_handles_nan_target_sentinel_exit_timestamps(standardize: str) -> None:
    """Invalid end-of-day rows from compute_forward_target have y=NaN and exit_ts_ms=-1."""
    rng = np.random.default_rng(303)
    n_valid, n_tail, d = 60, 5, 4
    n_total = n_valid + n_tail
    x_warm = rng.normal(size=(30, d))
    y_warm = x_warm[:, 0] * 1.2 + rng.normal(0.0, 0.2, size=30)

    x_stream = rng.normal(size=(n_total, d))
    y_stream = np.empty(n_total, dtype=np.float64)
    y_stream[:n_valid] = x_stream[:n_valid, 0] * 1.2 + rng.normal(0.0, 0.2, size=n_valid)
    y_stream[n_valid:] = np.nan

    d_ts = np.arange(n_total, dtype=np.int64) * 1_000
    ex_ts = d_ts + 5_000
    ex_ts[n_valid:] = -1  # Real data_pipeline sentinel for invalid end-of-day tail rows.

    rls = OnlineRLSAlpha(
        half_life_seconds=60.0,
        init_ridge_alpha=5.0,
        standardize=standardize,  # type: ignore[arg-type]
    )
    if standardize == "warm_start":
        rls.warm_start(x_warm, y_warm, timestamps_ms=np.arange(-30, 0, dtype=np.int64) * 1_000)

    preds = rls.predict_and_update_stream(x_stream, y_stream, d_ts, ex_ts)
    assert preds.shape == (n_total,)
    assert bool(np.isfinite(preds).all())

    # Sentinel rows must never be ingested into RLS updates (same predictions on valid prefix as without tail).
    rls_clean = OnlineRLSAlpha(
        half_life_seconds=60.0,
        init_ridge_alpha=5.0,
        standardize=standardize,  # type: ignore[arg-type]
    )
    if standardize == "warm_start":
        rls_clean.warm_start(x_warm, y_warm, timestamps_ms=np.arange(-30, 0, dtype=np.int64) * 1_000)
    preds_clean = rls_clean.predict_and_update_stream(x_stream[:n_valid], y_stream[:n_valid], d_ts[:n_valid], ex_ts[:n_valid])
    assert np.array_equal(preds[:n_valid], preds_clean)

    # A FINITE target with exit_ts_ms < decision_time_ms must still fail closed!
    y_bad = y_stream.copy()
    y_bad[-1] = 1.0
    with pytest.raises(ValueError, match="exit_times_ms must be >= decision_times_ms"):
        rls.predict_and_update_stream(x_stream, y_bad, d_ts, ex_ts)

    # Also verify compare_batch_vs_online_rls handles unfiltered DataFrames with (y=NaN, exit_ts_ms=-1) tails.
    day_ms = 86_400_000
    n_day = 80
    base_ts = 1_711_000_000_000 - (1_711_000_000_000 % day_ms)
    x_list, y_list, d_list, ex_list, dt_list = [], [], [], [], []
    for di, dstr in enumerate(["2024-03-21", "2024-03-22"]):
        xd = rng.normal(size=(n_day, d))
        dts = base_ts + di * day_ms + np.arange(n_day, dtype=np.int64) * 1_000
        exs = dts + 5_000
        yd = xd[:, 0] * 1.2 + rng.normal(0.0, 0.2, size=n_day)
        yd[-5:] = np.nan
        exs[-5:] = -1
        x_list.append(xd)
        y_list.append(yd)
        d_list.append(dts)
        ex_list.append(exs)
        dt_list.extend([dstr] * n_day)
    x_all = np.vstack(x_list)
    df = pl.DataFrame(
        {
            "decision_time_ms": np.concatenate(d_list),
            "exit_ts_ms": np.concatenate(ex_list),
            "source_date": dt_list,
            "mid_ret_bps": np.concatenate(y_list),
            "f0": x_all[:, 0],
            "f1": x_all[:, 1],
            "f2": x_all[:, 2],
            "f3": x_all[:, 3],
        }
    )
    folds = PurgedWalkForwardCV(purge_ms=5_000, embargo_ms=5_000).split_by_dates(
        df["source_date"].to_list(),
        timestamps_ms=df["decision_time_ms"].to_numpy(),
        label_end_ms=df["exit_ts_ms"].to_numpy(),
        min_train_days=1,
        val_days=0,
        test_days=1,
    )
    comp = compare_batch_vs_online_rls(
        df,
        ["f0", "f1", "f2", "f3"],
        folds,
        half_lives_sec=(60.0,),
        ridge_alpha=5.0,
        standardize=standardize,  # type: ignore[arg-type]
    )
    assert comp.n_oos_obs == n_day - 5
    assert np.isfinite(comp.best_online_rls.oos_mse)


@pytest.mark.parametrize("metric", ["validation_sharpe", "validation_ic", "validation_log_loss"])
def test_taker_walk_forward_rejects_selection_metrics_it_does_not_compute(metric: str) -> None:
    with pytest.raises(ValueError, match="supports only"):
        run_purged_taker_walk_forward(pl.DataFrame(), [], [], selection_metric=metric)


def test_date_split_refuses_to_purge_without_timestamps() -> None:
    """Without timestamps nothing can be purged, so asking for it must not quietly return leaking folds."""
    dates = [day for day in ("2024-03-21", "2024-03-22", "2024-03-23") for _ in range(5)]
    for cv in (PurgedWalkForwardCV(purge_ms=1_000), PurgedWalkForwardCV(embargo_ms=1_000)):
        with pytest.raises(ValueError, match="timestamps_ms is required"):
            cv.split_by_dates(dates, min_train_days=1)
    with pytest.raises(ValueError, match="timestamps_ms is required"):
        PurgedWalkForwardCV().split_by_dates(dates, label_end_ms=np.arange(15), min_train_days=1)
    assert len(PurgedWalkForwardCV().split_by_dates(dates, min_train_days=1)) == 1


@pytest.mark.parametrize("density", [0.05, 0.9])
def test_non_overlapping_taker_matches_row_by_row_execution(density: float) -> None:
    rng = np.random.default_rng(5)
    n = 2_000
    actions = np.where(rng.random(n) < density, rng.choice([-1, 1], size=n), 0).astype(np.int8)
    decisions = np.cumsum(rng.integers(0, 2_000, size=n))
    exits = decisions + rng.integers(0, 9_000, size=n)
    long_gross, short_gross = rng.normal(size=n), rng.normal(size=n)
    no_exit = rng.random(n) < 0.1  # end-of-data rows: no target, exit timestamp -1
    exits[no_exit] = -1
    long_gross[no_exit] = short_gross[no_exit] = np.nan

    gross, net, side = np.zeros(n), np.zeros(n), np.zeros(n, dtype=np.int8)
    free_at = -1
    for i in range(n):
        if actions[i] != 0 and not no_exit[i] and decisions[i] >= free_at:
            edge, own = (long_net_edge_bps, long_gross) if actions[i] == 1 else (short_net_edge_bps, short_gross)
            gross[i], net[i], side[i] = own[i], float(edge(own[i], 1.5)), actions[i]
            free_at = exits[i]

    result = simulate_non_overlapping_taker(
        actions, decisions, exits, long_gross, short_gross, one_way_cost_bps=1.5
    )
    assert 0 < int(np.sum(side != 0)) < int(np.sum(actions != 0))
    for actual, expected in zip(result, (gross, net, side), strict=True):
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype


def test_online_rls_single_predictions_use_the_current_feature_scale() -> None:
    """Rows are scaled with moments that move at every update and restart at every warm start."""
    rng = np.random.default_rng(8)
    x = rng.normal(size=(120, 4)) * np.linspace(1.0, 30.0, 120)[:, None]
    y = 0.4 * x[:, 0] + rng.normal(size=120)
    rls = OnlineRLSAlpha(half_life_seconds=20.0, init_ridge_alpha=1.0)

    def _check(row: np.ndarray) -> None:
        single = rls.intercept_ + float(rls.coef_ @ rls._transform_one(row))
        assert single == pytest.approx(float(rls.predict(row[None, :])[0]), abs=1e-12)

    for i in range(60):
        rls.update(x[i], float(y[i]), timestamp_ms=i * 1_000)
        _check(x[i + 1])
    rls.warm_start(x[60:], y[60:])
    _check(x[0])
