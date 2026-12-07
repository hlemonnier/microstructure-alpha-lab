"""Purged walk-forward microstructure models and horizon/latency decay analyzer.

All scaling, feature imputation, model fitting, and threshold selection occur
strictly inside training/validation folds with explicit timestamp purging and
embargo so forward target windows never cross fold boundaries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from lob_forge.data_pipeline import QuoteTickStream, compute_forward_target
from lob_forge.econometrics import (
    DeflatedSharpeResult,
    HACResult,
    StationaryBootstrapResult,
    decompose_log_loss,
    deflated_sharpe_ratio,
    newey_west_hac,
    stationary_bootstrap_ci,
)
from lob_forge.holdout import assert_terminal_holdout_partition
from lob_forge.protocol import assert_valid_selection_metric, purged_walk_forward_indices

AlphaBackend = Literal["ridge", "hgb"]


def long_net_edge_bps(
    long_gross_bps: NDArray[np.float64] | float,
    one_way_cost_bps: float,
) -> NDArray[np.float64]:
    """Exact multiplicative round-trip net long return in bps: (1 - c) * g_L - 2c."""
    if one_way_cost_bps < 0.0:
        raise ValueError("one_way_cost_bps must be non-negative")
    c = one_way_cost_bps * 1e-4
    g = np.asarray(long_gross_bps, dtype=np.float64)
    return (1.0 - c) * g - 2.0 * one_way_cost_bps


def short_net_edge_bps(
    short_gross_bps: NDArray[np.float64] | float,
    one_way_cost_bps: float,
) -> NDArray[np.float64]:
    """Exact multiplicative round-trip net short return in bps: (1 + c) * g_S - 2c."""
    if one_way_cost_bps < 0.0:
        raise ValueError("one_way_cost_bps must be non-negative")
    c = one_way_cost_bps * 1e-4
    g = np.asarray(short_gross_bps, dtype=np.float64)
    return (1.0 + c) * g - 2.0 * one_way_cost_bps


@dataclass(frozen=True)
class FoldStandardizer:
    """Train-only feature imputer and z-score scaler (zero validation/test leakage)."""

    means: NDArray[np.float64]
    stds: NDArray[np.float64]
    clip_z: float | None = 10.0

    @classmethod
    def fit(cls, x_train: ArrayLike, *, clip_z: float | None = 10.0) -> FoldStandardizer:
        arr = np.asarray(x_train, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"x_train must be non-empty 2D array, got shape {arr.shape}")
        finite = np.where(np.isfinite(arr), arr, np.nan)
        with np.errstate(all="ignore"):
            means = np.nanmean(finite, axis=0)
            means = np.where(np.isfinite(means), means, 0.0)
            filled = np.where(np.isfinite(finite), finite, means[None, :])
            stds = np.std(filled, axis=0, ddof=0)
        stds = np.where(stds > 1e-12, stds, 1.0)
        return cls(means=means.astype(np.float64), stds=stds.astype(np.float64), clip_z=clip_z)

    def transform(self, x: ArrayLike) -> NDArray[np.float64]:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.means.shape[0]:
            raise ValueError(f"Expected 2D array with {self.means.shape[0]} features, got shape {arr.shape}")
        filled = np.where(np.isfinite(arr), arr, self.means[None, :])
        z = (filled - self.means[None, :]) / self.stds[None, :]
        if self.clip_z is not None:
            z = np.clip(z, -self.clip_z, self.clip_z)
        return np.asarray(z, dtype=np.float64)


@dataclass(frozen=True)
class CVFold:
    fold: int
    train_idx: NDArray[np.int64]
    val_idx: NDArray[np.int64]
    test_idx: NDArray[np.int64]
    train_purged: int
    val_purged: int
    train_dates: tuple[str, ...] = ()
    val_dates: tuple[str, ...] = ()
    test_dates: tuple[str, ...] = ()


class PurgedWalkForwardCV:
    """Chronological purged + embargoed walk-forward splitter by calendar dates or row blocks."""

    def __init__(
        self,
        *,
        purge_ms: int = 0,
        embargo_ms: int = 0,
    ) -> None:
        if purge_ms < 0 or embargo_ms < 0:
            raise ValueError("purge_ms and embargo_ms must be non-negative")
        self.purge_ms = int(purge_ms)
        self.embargo_ms = int(embargo_ms)

    def split_by_dates(
        self,
        dates: Sequence[str] | NDArray[np.str_],
        *,
        timestamps_ms: NDArray[np.int64] | Sequence[int] | None = None,
        label_end_ms: NDArray[np.int64] | Sequence[int] | None = None,
        min_train_days: int = 2,
        val_days: int = 1,
        test_days: int = 1,
        expanding: bool = True,
        max_train_days: int | None = None,
        step_days: int | None = None,
    ) -> list[CVFold]:
        if min_train_days <= 0 or val_days < 0 or test_days <= 0:
            raise ValueError("min_train_days and test_days must be positive, val_days >= 0")
        step = test_days if step_days is None else int(step_days)
        if step < test_days:
            raise ValueError("step_days must be >= test_days to prevent overlapping OOS test windows")

        date_arr = np.asarray(dates, dtype=object)
        n = int(date_arr.shape[0])
        if n == 0:
            return []
        ts_arr = np.asarray(timestamps_ms, dtype=np.int64) if timestamps_ms is not None else None
        end_arr = np.asarray(label_end_ms, dtype=np.int64) if label_end_ms is not None else None
        if ts_arr is not None and ts_arr.shape[0] != n:
            raise ValueError("timestamps_ms length must match dates")
        if end_arr is not None and end_arr.shape[0] != n:
            raise ValueError("label_end_ms length must match dates")

        unique_dates = sorted({str(d) for d in date_arr})
        n_days = len(unique_dates)
        if n_days < min_train_days + val_days + test_days:
            return []

        folds: list[CVFold] = []
        fold_num = 1
        train_end_pos = min_train_days
        while train_end_pos + val_days + test_days <= n_days:
            if expanding:
                train_start_pos = 0 if max_train_days is None else max(0, train_end_pos - max_train_days)
            else:
                train_start_pos = train_end_pos - min_train_days
            val_start_pos = train_end_pos
            val_end_pos = val_start_pos + val_days
            test_start_pos = val_end_pos
            test_end_pos = test_start_pos + test_days

            tr_dates = tuple(unique_dates[train_start_pos:train_end_pos])
            va_dates = tuple(unique_dates[val_start_pos:val_end_pos])
            te_dates = tuple(unique_dates[test_start_pos:test_end_pos])

            tr_raw = np.flatnonzero(np.isin(date_arr, tr_dates)).astype(np.int64)
            va_raw = np.flatnonzero(np.isin(date_arr, va_dates)).astype(np.int64) if va_dates else np.empty(0, dtype=np.int64)
            te_idx = np.flatnonzero(np.isin(date_arr, te_dates)).astype(np.int64)

            tr_idx, tr_purged = self._purge_prior_indices(
                tr_raw,
                next_idx=va_raw if va_raw.size > 0 else te_idx,
                timestamps_ms=ts_arr,
                label_end_ms=end_arr,
            )
            va_idx, va_purged = self._purge_prior_indices(
                va_raw,
                next_idx=te_idx,
                timestamps_ms=ts_arr,
                label_end_ms=end_arr,
            )
            folds.append(
                CVFold(
                    fold=fold_num,
                    train_idx=tr_idx,
                    val_idx=va_idx,
                    test_idx=te_idx,
                    train_purged=tr_purged,
                    val_purged=va_purged,
                    train_dates=tr_dates,
                    val_dates=va_dates,
                    test_dates=te_dates,
                )
            )
            fold_num += 1
            train_end_pos += step

        return folds

    def _purge_prior_indices(
        self,
        prior_idx: NDArray[np.int64],
        *,
        next_idx: NDArray[np.int64],
        timestamps_ms: NDArray[np.int64] | None,
        label_end_ms: NDArray[np.int64] | None,
    ) -> tuple[NDArray[np.int64], int]:
        if prior_idx.size == 0 or next_idx.size == 0 or timestamps_ms is None:
            return prior_idx, 0
        boundary_ts = int(np.min(timestamps_ms[next_idx]))
        keep = timestamps_ms[prior_idx] < (boundary_ts - self.purge_ms - self.embargo_ms)
        if label_end_ms is not None:
            keep = keep & (label_end_ms[prior_idx] < (boundary_ts - self.embargo_ms))
        kept = prior_idx[keep]
        return kept, int(prior_idx.size - kept.size)

    def split_by_rows(
        self,
        row_count: int,
        *,
        train_size: int,
        validation_size: int,
        test_size: int,
        step_size: int | None = None,
        prediction_horizon_rows: int = 1,
        latency_buffer_rows: int = 0,
        embargo_rows: int = 0,
    ) -> list[CVFold]:
        raw_splits = purged_walk_forward_indices(
            row_count,
            train_size=train_size,
            validation_size=validation_size,
            test_size=test_size,
            step_size=step_size,
            prediction_horizon=prediction_horizon_rows,
            latency_buffer=latency_buffer_rows,
            embargo=embargo_rows,
        )
        return [
            CVFold(
                fold=idx,
                train_idx=np.asarray(split.train_indices, dtype=np.int64),
                val_idx=np.asarray(split.validation_indices, dtype=np.int64),
                test_idx=np.asarray(split.test_indices, dtype=np.int64),
                train_purged=split.train_purged,
                val_purged=split.validation_purged,
            )
            for idx, split in enumerate(raw_splits, start=1)
        ]


def split_development_and_holdout(
    df: pl.DataFrame,
    *,
    development_dates: Sequence[str],
    holdout_dates: Sequence[str],
    date_col: str = "source_date",
    purge_ms: int = 0,
    timestamp_col: str = "decision_time_ms",
    label_end_col: str | None = "exit_ts_ms",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Enforce chronological terminal holdout separation and purge crossing dev labels."""
    dev_dates, hold_dates = assert_terminal_holdout_partition(development_dates, holdout_dates)
    if date_col not in df.columns:
        raise ValueError(f"Column {date_col!r} missing from DataFrame")

    dev_df = df.filter(pl.col(date_col).is_in(list(dev_dates)))
    hold_df = df.filter(pl.col(date_col).is_in(list(hold_dates)))
    if dev_df.height == 0:
        raise ValueError("development partition selected zero rows")
    if hold_df.height == 0:
        raise ValueError("holdout partition selected zero rows")

    if timestamp_col in df.columns:
        hold_start_ts = int(hold_df[timestamp_col].min())  # type: ignore[arg-type]
        if purge_ms > 0:
            dev_df = dev_df.filter(pl.col(timestamp_col) < hold_start_ts - purge_ms)
        if label_end_col is not None and label_end_col in dev_df.columns:
            dev_df = dev_df.filter(
                pl.col(label_end_col).is_null() | (pl.col(label_end_col) < hold_start_ts)
            )
    return dev_df, hold_df


class RidgeExpectedEdge:
    """Standardized L2-regularized expected-edge model predicting executable gross returns."""

    def __init__(self, *, alpha: float = 100.0, clip_z: float | None = 10.0) -> None:
        if alpha <= 0.0:
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)
        self.clip_z = clip_z
        self._standardizer: FoldStandardizer | None = None
        self._long_model: Ridge | None = None
        self._short_model: Ridge | None = None

    def fit(
        self,
        x_train: ArrayLike,
        long_gross_bps: ArrayLike,
        short_gross_bps: ArrayLike,
    ) -> RidgeExpectedEdge:
        x = np.asarray(x_train, dtype=np.float64)
        y_long = np.asarray(long_gross_bps, dtype=np.float64)
        y_short = np.asarray(short_gross_bps, dtype=np.float64)
        valid = np.isfinite(y_long) & np.isfinite(y_short)
        if int(np.sum(valid)) < 2:
            raise ValueError("Need at least 2 finite training targets for RidgeExpectedEdge")
        x_v = x[valid]
        self._standardizer = FoldStandardizer.fit(x_v, clip_z=self.clip_z)
        z_v = self._standardizer.transform(x_v)
        self._long_model = Ridge(alpha=self.alpha, fit_intercept=True)
        self._short_model = Ridge(alpha=self.alpha, fit_intercept=True)
        self._long_model.fit(z_v, y_long[valid])
        self._short_model.fit(z_v, y_short[valid])
        return self

    def predict_gross_bps(self, x: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self._standardizer is None or self._long_model is None or self._short_model is None:
            raise RuntimeError("RidgeExpectedEdge must be fitted before prediction")
        z = self._standardizer.transform(x)
        pred_long = np.asarray(self._long_model.predict(z), dtype=np.float64)
        pred_short = np.asarray(self._short_model.predict(z), dtype=np.float64)
        return pred_long, pred_short

    def predict_net_edge_bps(
        self,
        x: ArrayLike,
        *,
        one_way_cost_bps: float = 0.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        pred_long, pred_short = self.predict_gross_bps(x)
        return (
            long_net_edge_bps(pred_long, one_way_cost_bps),
            short_net_edge_bps(pred_short, one_way_cost_bps),
        )

    def predict_action(
        self,
        x: ArrayLike,
        *,
        one_way_cost_bps: float = 0.0,
        edge_threshold_bps: float = 0.0,
    ) -> NDArray[np.int8]:
        net_long, net_short = self.predict_net_edge_bps(x, one_way_cost_bps=one_way_cost_bps)
        go_long = (net_long > edge_threshold_bps) & (net_long >= net_short)
        go_short = (net_short > edge_threshold_bps) & (net_short > net_long)
        return np.where(go_long, 1, np.where(go_short, -1, 0)).astype(np.int8)


class HGBExpectedEdge:
    """Histogram Gradient Boosting expected-edge model with early_stopping=False (no shuffled split)."""

    def __init__(
        self,
        *,
        max_iter: int = 120,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        min_samples_leaf: int = 100,
        l2_regularization: float = 10.0,
        random_state: int = 42,
        clip_z: float | None = 10.0,
    ) -> None:
        self.max_iter = int(max_iter)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.random_state = int(random_state)
        self.clip_z = clip_z
        self._standardizer: FoldStandardizer | None = None
        self._long_model: HistGradientBoostingRegressor | None = None
        self._short_model: HistGradientBoostingRegressor | None = None

    def fit(
        self,
        x_train: ArrayLike,
        long_gross_bps: ArrayLike,
        short_gross_bps: ArrayLike,
    ) -> HGBExpectedEdge:
        x = np.asarray(x_train, dtype=np.float64)
        y_long = np.asarray(long_gross_bps, dtype=np.float64)
        y_short = np.asarray(short_gross_bps, dtype=np.float64)
        valid = np.isfinite(y_long) & np.isfinite(y_short)
        if int(np.sum(valid)) < 2:
            raise ValueError("Need at least 2 finite training targets for HGBExpectedEdge")
        x_v = x[valid]
        self._standardizer = FoldStandardizer.fit(x_v, clip_z=self.clip_z)
        z_v = self._standardizer.transform(x_v)

        kwargs = {
            "early_stopping": False,
            "max_iter": self.max_iter,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_samples_leaf": min(self.min_samples_leaf, max(1, int(z_v.shape[0] // 4))),
            "l2_regularization": self.l2_regularization,
            "random_state": self.random_state,
        }
        self._long_model = HistGradientBoostingRegressor(**kwargs)
        self._short_model = HistGradientBoostingRegressor(**kwargs)
        self._long_model.fit(z_v, y_long[valid])
        self._short_model.fit(z_v, y_short[valid])
        return self

    def predict_gross_bps(self, x: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self._standardizer is None or self._long_model is None or self._short_model is None:
            raise RuntimeError("HGBExpectedEdge must be fitted before prediction")
        z = self._standardizer.transform(x)
        pred_long = np.asarray(self._long_model.predict(z), dtype=np.float64)
        pred_short = np.asarray(self._short_model.predict(z), dtype=np.float64)
        return pred_long, pred_short

    def predict_net_edge_bps(
        self,
        x: ArrayLike,
        *,
        one_way_cost_bps: float = 0.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        pred_long, pred_short = self.predict_gross_bps(x)
        return (
            long_net_edge_bps(pred_long, one_way_cost_bps),
            short_net_edge_bps(pred_short, one_way_cost_bps),
        )

    def predict_action(
        self,
        x: ArrayLike,
        *,
        one_way_cost_bps: float = 0.0,
        edge_threshold_bps: float = 0.0,
    ) -> NDArray[np.int8]:
        net_long, net_short = self.predict_net_edge_bps(x, one_way_cost_bps=one_way_cost_bps)
        go_long = (net_long > edge_threshold_bps) & (net_long >= net_short)
        go_short = (net_short > edge_threshold_bps) & (net_short > net_long)
        return np.where(go_long, 1, np.where(go_short, -1, 0)).astype(np.int8)


class AlphaSignalModel:
    """Continuous forward mid-return predictor (bps) for passive market-making skew."""

    def __init__(
        self,
        *,
        backend: AlphaBackend = "ridge",
        alpha: float = 100.0,
        max_iter: int = 120,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        min_samples_leaf: int = 100,
        l2_regularization: float = 10.0,
        random_state: int = 42,
        clip_z: float | None = 10.0,
    ) -> None:
        if backend not in {"ridge", "hgb"}:
            raise ValueError(f"backend must be 'ridge' or 'hgb', got {backend!r}")
        self.backend: AlphaBackend = backend
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.random_state = int(random_state)
        self.clip_z = clip_z
        self._standardizer: FoldStandardizer | None = None
        self._model: Ridge | HistGradientBoostingRegressor | None = None
        self._train_target_mean: float = 0.0

    def fit(self, x_train: ArrayLike, y_mid_ret_bps: ArrayLike) -> AlphaSignalModel:
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_mid_ret_bps, dtype=np.float64)
        valid = np.isfinite(y)
        if int(np.sum(valid)) < 2:
            raise ValueError("Need at least 2 finite training targets for AlphaSignalModel")
        x_v = x[valid]
        y_v = y[valid]
        self._train_target_mean = float(np.mean(y_v))
        self._standardizer = FoldStandardizer.fit(x_v, clip_z=self.clip_z)
        z_v = self._standardizer.transform(x_v)

        if self.backend == "ridge":
            model: Ridge | HistGradientBoostingRegressor = Ridge(alpha=self.alpha, fit_intercept=True)
        else:
            model = HistGradientBoostingRegressor(
                early_stopping=False,
                max_iter=self.max_iter,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                min_samples_leaf=min(self.min_samples_leaf, max(1, int(z_v.shape[0] // 4))),
                l2_regularization=self.l2_regularization,
                random_state=self.random_state,
            )
        model.fit(z_v, y_v)
        self._model = model
        return self

    def predict_alpha_bps(self, x: ArrayLike) -> NDArray[np.float64]:
        if self._standardizer is None or self._model is None:
            raise RuntimeError("AlphaSignalModel must be fitted before prediction")
        z = self._standardizer.transform(x)
        return np.asarray(self._model.predict(z), dtype=np.float64)

    @property
    def train_target_mean(self) -> float:
        return self._train_target_mean


@dataclass(frozen=True)
class HorizonLatencyPoint:
    horizon_ms: int
    latency_ms: int
    n_train: int
    n_test: int
    oos_r2: float
    pearson_ic: float
    spearman_ic: float
    top_decile_markout_bps: float
    bottom_decile_markout_bps: float
    decile_spread_bps: float
    mean_spread_bps: float
    top_decile_long_gross_bps: float
    bottom_decile_short_gross_bps: float
    decile_taker_gross_bps: float
    total_log_loss: float
    movement_binary_log_loss: float
    movement_rate: float
    conditional_direction_log_loss: float
    movement_auc: float
    conditional_direction_auc: float
    null_total_log_loss: float


def _safe_pearson(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    corr = float(np.corrcoef(x, y)[0, 1])
    return corr if math.isfinite(corr) else 0.0


def _safe_spearman(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    res = stats.spearmanr(x, y)
    val = float(res.statistic)
    return val if math.isfinite(val) else 0.0


def _predict_3class_probs(
    z_train: NDArray[np.float64],
    y_train: NDArray[np.int8],
    z_test: NDArray[np.float64],
    *,
    c_reg: float = 1.0,
) -> NDArray[np.float64]:
    """Fit standardized 3-class logistic regression and return aligned (N, 3) probs for [-1, 0, +1]."""
    classes = np.unique(y_train)
    n_test = z_test.shape[0]
    if classes.size < 2:
        probs = np.full((n_test, 3), 1e-6, dtype=np.float64)
        only_col = int(classes[0]) + 1
        probs[:, only_col] = 1.0 - 2e-6
        return probs

    clf = LogisticRegression(C=c_reg, max_iter=200, solver="lbfgs")
    clf.fit(z_train, y_train)
    raw = np.asarray(clf.predict_proba(z_test), dtype=np.float64)
    aligned = np.full((n_test, 3), 1e-9, dtype=np.float64)
    for col_idx, cls_val in enumerate(clf.classes_):
        aligned[:, int(cls_val) + 1] = raw[:, col_idx]
    aligned /= np.sum(aligned, axis=1, keepdims=True)
    return aligned


def analyze_horizon_latency_decay(
    features_df: pl.DataFrame,
    raw_quotes: QuoteTickStream,
    feature_cols: Sequence[str],
    horizons_ms: Sequence[int],
    latencies_ms: Sequence[int],
    *,
    train_frac: float = 0.6,
    ridge_alpha: float = 100.0,
    embargo_ms: int = 0,
    min_tick: float | int | str = 0.01,
    label_mode: str = "half_spread",
    compute_decomposition: bool = True,
) -> list[HorizonLatencyPoint]:
    """Measure OOS predictability, markout, taker edge, and volatility/direction split over (H, L).

    Strictly enforces chronological split with exact forward-window purging: every
    training row whose target window ``d + L + H`` reaches or crosses the first
    test decision timestamp (minus ``embargo_ms``) is purged before standardization
    and model fitting.
    """
    if not (0.1 <= train_frac <= 0.9):
        raise ValueError("train_frac must lie in [0.1, 0.9]")
    if "decision_time_ms" not in features_df.columns:
        raise ValueError("features_df must contain 'decision_time_ms'")
    missing = [col for col in feature_cols if col not in features_df.columns]
    if missing:
        raise ValueError(f"features_df missing feature columns: {missing}")

    base_df = features_df.filter(~pl.col("is_stale")) if "is_stale" in features_df.columns else features_df

    n_total = base_df.height
    if n_total < 20:
        raise ValueError(f"Need at least 20 non-stale feature rows, got {n_total}")

    d_ts = np.asarray(base_df["decision_time_ms"].to_numpy(), dtype=np.int64)
    x_all = np.column_stack(
        [np.asarray(base_df[col].cast(pl.Float64).to_numpy(), dtype=np.float64) for col in feature_cols]
    )

    split_idx = int(n_total * train_frac)
    test_start_ts = int(d_ts[split_idx])

    results: list[HorizonLatencyPoint] = []
    for latency in latencies_ms:
        lat_int = int(latency)
        for horizon in horizons_ms:
            hor_int = int(horizon)
            target = compute_forward_target(
                d_ts,
                raw_quotes,
                latency_ms=lat_int,
                horizon_ms=hor_int,
                min_tick=min_tick,
                label_mode=label_mode,
                compute_labels=compute_decomposition,
            )
            valid = target.valid & np.isfinite(target.mid_ret_bps)
            train_mask = (
                (np.arange(n_total) < split_idx)
                & valid
                & (target.exit_ts_ms < test_start_ts - embargo_ms)
                & (d_ts + lat_int + hor_int < test_start_ts - embargo_ms)
            )
            test_mask = (np.arange(n_total) >= split_idx) & valid

            n_train = int(np.sum(train_mask))
            n_test = int(np.sum(test_mask))
            if n_train < 10 or n_test < 10:
                continue

            x_tr = x_all[train_mask]
            y_tr = target.mid_ret_bps[train_mask]
            x_te = x_all[test_mask]
            y_te = target.mid_ret_bps[test_mask]

            scaler = FoldStandardizer.fit(x_tr)
            z_tr = scaler.transform(x_tr)
            z_te = scaler.transform(x_te)

            reg = Ridge(alpha=ridge_alpha, fit_intercept=True)
            reg.fit(z_tr, y_tr)
            preds = np.asarray(reg.predict(z_te), dtype=np.float64)

            y_bar_tr = float(np.mean(y_tr))
            sse = float(np.sum((y_te - preds) ** 2))
            sst = float(np.sum((y_te - y_bar_tr) ** 2))
            oos_r2 = 1.0 - sse / sst if sst > 1e-18 else 0.0

            pearson_ic = _safe_pearson(preds, y_te)
            spearman_ic = _safe_spearman(preds, y_te)

            q10, q90 = np.quantile(preds, [0.10, 0.90])
            top_mask = preds >= q90
            bot_mask = preds <= q10

            top_markout = float(np.mean(y_te[top_mask])) if bool(top_mask.any()) else 0.0
            bot_markout = float(np.mean(y_te[bot_mask])) if bool(bot_mask.any()) else 0.0
            decile_spread = 0.5 * (top_markout - bot_markout)

            eb_te = target.entry_bid[test_mask]
            ea_te = target.entry_ask[test_mask]
            em_te = 0.5 * (eb_te + ea_te)
            mean_spread = float(np.mean(10_000.0 * (ea_te - eb_te) / em_te))

            lg_te = target.long_gross_bps[test_mask]
            sg_te = target.short_gross_bps[test_mask]
            top_long_gross = float(np.mean(lg_te[top_mask])) if bool(top_mask.any()) else 0.0
            bot_short_gross = float(np.mean(sg_te[bot_mask])) if bool(bot_mask.any()) else 0.0
            decile_taker_gross = 0.5 * (top_long_gross + bot_short_gross)

            if compute_decomposition and target.label is not None:
                y_cls_tr = target.label[train_mask]
                y_cls_te = target.label[test_mask]
                probs_te = _predict_3class_probs(z_tr, y_cls_tr, z_te)
                decomp = decompose_log_loss(y_cls_te, probs_te)
                total_ll = decomp.total_log_loss
                move_ll = decomp.movement_binary_log_loss
                move_rate = decomp.movement_rate
                cond_dir_ll = decomp.conditional_direction_log_loss
                move_auc = decomp.movement_auc
                cond_dir_auc = decomp.conditional_direction_auc
                null_total_ll = decomp.null_total_log_loss
            else:
                total_ll = float("nan")
                move_ll = float("nan")
                move_rate = float("nan")
                cond_dir_ll = float("nan")
                move_auc = float("nan")
                cond_dir_auc = float("nan")
                null_total_ll = float("nan")

            results.append(
                HorizonLatencyPoint(
                    horizon_ms=hor_int,
                    latency_ms=lat_int,
                    n_train=n_train,
                    n_test=n_test,
                    oos_r2=oos_r2,
                    pearson_ic=pearson_ic,
                    spearman_ic=spearman_ic,
                    top_decile_markout_bps=top_markout,
                    bottom_decile_markout_bps=bot_markout,
                    decile_spread_bps=decile_spread,
                    mean_spread_bps=mean_spread,
                    top_decile_long_gross_bps=top_long_gross,
                    bottom_decile_short_gross_bps=bot_short_gross,
                    decile_taker_gross_bps=decile_taker_gross,
                    total_log_loss=total_ll,
                    movement_binary_log_loss=move_ll,
                    movement_rate=move_rate,
                    conditional_direction_log_loss=cond_dir_ll,
                    movement_auc=move_auc,
                    conditional_direction_auc=cond_dir_auc,
                    null_total_log_loss=null_total_ll,
                )
            )
    return results


def decay_results_to_dataframe(results: Sequence[HorizonLatencyPoint]) -> pl.DataFrame:
    """Convert horizon/latency decay analysis points to a Polars DataFrame."""
    if not results:
        return pl.DataFrame()
    return pl.DataFrame([point.__dict__ for point in results])


@dataclass(frozen=True)
class TakerBacktestSummary:
    model_name: str
    taker_fee_bps: float
    edge_threshold_bps: float
    n_oos_bars: int
    n_trades: int
    long_trades: int
    short_trades: int
    win_rate: float
    total_gross_bps: float
    total_net_bps: float
    mean_net_bps_per_trade: float
    mean_net_bps_per_bar: float
    daily_net_bps: dict[str, float]
    sharpe_bar: float
    sharpe_daily_annualized: float
    hac: HACResult
    bootstrap: StationaryBootstrapResult
    dsr: DeflatedSharpeResult


def simulate_non_overlapping_taker(
    actions: NDArray[np.int8],
    decision_times_ms: NDArray[np.int64],
    exit_times_ms: NDArray[np.int64],
    long_gross_bps: NDArray[np.float64],
    short_gross_bps: NDArray[np.float64],
    *,
    one_way_cost_bps: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int8]]:
    """Execute non-overlapping single-position taker trades respecting exit timestamps."""
    n = int(actions.shape[0])
    bar_gross = np.zeros(n, dtype=np.float64)
    bar_net = np.zeros(n, dtype=np.float64)
    exec_side = np.zeros(n, dtype=np.int8)

    net_long = long_net_edge_bps(long_gross_bps, one_way_cost_bps)
    net_short = short_net_edge_bps(short_gross_bps, one_way_cost_bps)

    next_free_ts = np.iinfo(np.int64).min
    for i in range(n):
        side = int(actions[i])
        if side == 0:
            continue
        ts_i = int(decision_times_ms[i])
        if ts_i < next_free_ts:
            continue
        if side == 1 and math.isfinite(float(long_gross_bps[i])):
            bar_gross[i] = float(long_gross_bps[i])
            bar_net[i] = float(net_long[i])
            exec_side[i] = 1
            next_free_ts = int(exit_times_ms[i])
        elif side == -1 and math.isfinite(float(short_gross_bps[i])):
            bar_gross[i] = float(short_gross_bps[i])
            bar_net[i] = float(net_short[i])
            exec_side[i] = -1
            next_free_ts = int(exit_times_ms[i])
    return bar_gross, bar_net, exec_side


def run_purged_taker_walk_forward(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    folds: Sequence[CVFold],
    *,
    model_type: AlphaBackend = "ridge",
    taker_fee_bps_grid: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 4.0),
    edge_thresholds_bps: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0),
    selection_metric: str = "validation_net_pnl",
    ridge_alpha: float = 100.0,
    n_trials_for_dsr: int | None = None,
    bootstrap_block_size: float = 60.0,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> list[TakerBacktestSummary]:
    """Run purged walk-forward expected-edge taker evaluation across a fee grid.

    For each fee tier and fold, fits the expected-edge model strictly on train,
    selects ``edge_threshold_bps`` strictly on validation (when ``val_idx`` is
    non-empty; otherwise 0.0), and evaluates non-overlapping OOS test trades.
    """
    assert_valid_selection_metric(selection_metric)
    required = {"decision_time_ms", "exit_ts_ms", "source_date", "long_gross_bps", "short_gross_bps", *feature_cols}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")
    if not folds:
        raise ValueError("folds cannot be empty")

    x_all = np.column_stack(
        [np.asarray(df[col].cast(pl.Float64).to_numpy(), dtype=np.float64) for col in feature_cols]
    )
    d_ts = np.asarray(df["decision_time_ms"].to_numpy(), dtype=np.int64)
    x_ts = np.asarray(df["exit_ts_ms"].to_numpy(), dtype=np.int64)
    dates = np.asarray(df["source_date"].to_numpy(), dtype=np.object_)
    lg_all = np.asarray(df["long_gross_bps"].cast(pl.Float64).to_numpy(), dtype=np.float64)
    sg_all = np.asarray(df["short_gross_bps"].cast(pl.Float64).to_numpy(), dtype=np.float64)

    # Fit one model per fold (gross returns do not depend on fee tier!).
    fold_preds: list[tuple[CVFold, tuple[NDArray[np.float64], NDArray[np.float64]] | None, tuple[NDArray[np.float64], NDArray[np.float64]]]] = []
    for fold in folds:
        if fold.train_idx.size < 10 or fold.test_idx.size == 0:
            continue
        model: RidgeExpectedEdge | HGBExpectedEdge
        if model_type == "ridge":
            model = RidgeExpectedEdge(alpha=ridge_alpha)
        else:
            model = HGBExpectedEdge(random_state=seed + fold.fold)
        model.fit(x_all[fold.train_idx], lg_all[fold.train_idx], sg_all[fold.train_idx])
        val_pred = model.predict_gross_bps(x_all[fold.val_idx]) if fold.val_idx.size > 0 else None
        test_pred = model.predict_gross_bps(x_all[fold.test_idx])
        fold_preds.append((fold, val_pred, test_pred))

    if not fold_preds:
        raise ValueError("No valid walk-forward folds with sufficient training data")

    total_trials = (
        int(n_trials_for_dsr)
        if n_trials_for_dsr is not None
        else max(1, len(taker_fee_bps_grid) * len(edge_thresholds_bps))
    )

    summaries: list[TakerBacktestSummary] = []
    for fee_bps in taker_fee_bps_grid:
        oos_gross_chunks: list[NDArray[np.float64]] = []
        oos_net_chunks: list[NDArray[np.float64]] = []
        oos_side_chunks: list[NDArray[np.int8]] = []
        oos_date_chunks: list[NDArray[np.object_]] = []
        chosen_thresholds: list[float] = []

        for fold, val_pred, (te_lg_pred, te_sg_pred) in fold_preds:
            best_thr = float(edge_thresholds_bps[0])
            if val_pred is not None and fold.val_idx.size > 0:
                va_lg_pred, va_sg_pred = val_pred
                va_net_l = long_net_edge_bps(va_lg_pred, fee_bps)
                va_net_s = short_net_edge_bps(va_sg_pred, fee_bps)
                best_score = -math.inf
                for thr in edge_thresholds_bps:
                    va_act = np.where(
                        (va_net_l > thr) & (va_net_l >= va_net_s),
                        1,
                        np.where((va_net_s > thr) & (va_net_s > va_net_l), -1, 0),
                    ).astype(np.int8)
                    va_gross, va_net, _ = simulate_non_overlapping_taker(
                        va_act,
                        d_ts[fold.val_idx],
                        x_ts[fold.val_idx],
                        lg_all[fold.val_idx],
                        sg_all[fold.val_idx],
                        one_way_cost_bps=fee_bps,
                    )
                    score = float(np.sum(va_gross)) if selection_metric == "validation_gross_pnl" else float(np.sum(va_net))
                    if score > best_score:
                        best_score = score
                        best_thr = float(thr)
            chosen_thresholds.append(best_thr)

            te_net_l = long_net_edge_bps(te_lg_pred, fee_bps)
            te_net_s = short_net_edge_bps(te_sg_pred, fee_bps)
            te_act = np.where(
                (te_net_l > best_thr) & (te_net_l >= te_net_s),
                1,
                np.where((te_net_s > best_thr) & (te_net_s > te_net_l), -1, 0),
            ).astype(np.int8)
            te_gross, te_net, te_side = simulate_non_overlapping_taker(
                te_act,
                d_ts[fold.test_idx],
                x_ts[fold.test_idx],
                lg_all[fold.test_idx],
                sg_all[fold.test_idx],
                one_way_cost_bps=fee_bps,
            )
            oos_gross_chunks.append(te_gross)
            oos_net_chunks.append(te_net)
            oos_side_chunks.append(te_side)
            oos_date_chunks.append(dates[fold.test_idx])

        oos_gross = np.concatenate(oos_gross_chunks)
        oos_net = np.concatenate(oos_net_chunks)
        oos_side = np.concatenate(oos_side_chunks)
        oos_dates = np.concatenate(oos_date_chunks)

        traded_mask = oos_side != 0
        n_trades = int(np.sum(traded_mask))
        long_trades = int(np.sum(oos_side == 1))
        short_trades = int(np.sum(oos_side == -1))
        win_rate = float(np.mean(oos_net[traded_mask] > 0.0)) if n_trades > 0 else 0.0
        total_gross = float(np.sum(oos_gross))
        total_net = float(np.sum(oos_net))
        mean_per_trade = total_net / n_trades if n_trades > 0 else 0.0
        mean_per_bar = float(np.mean(oos_net))

        daily_net: dict[str, float] = {}
        for day_val in sorted({str(d) for d in oos_dates}):
            daily_net[day_val] = float(np.sum(oos_net[oos_dates == day_val]))
        daily_arr = np.asarray(list(daily_net.values()), dtype=np.float64)
        daily_std = float(np.std(daily_arr, ddof=1)) if daily_arr.size > 1 else 0.0
        sharpe_daily_ann = (float(np.mean(daily_arr)) / daily_std) * math.sqrt(365.0) if daily_std > 1e-12 else 0.0

        bar_std = float(np.std(oos_net, ddof=1)) if oos_net.size > 1 else 0.0
        sharpe_bar = mean_per_bar / bar_std if bar_std > 1e-12 else 0.0
        skew = float(stats.skew(oos_net)) if bar_std > 1e-12 else 0.0
        ex_kurt = float(stats.kurtosis(oos_net, fisher=True)) if bar_std > 1e-12 else 0.0

        hac = newey_west_hac(oos_net)
        boot = stationary_bootstrap_ci(
            oos_net,
            expected_block_size=bootstrap_block_size,
            samples=bootstrap_samples,
            seed=seed,
        )
        dsr = deflated_sharpe_ratio(
            sharpe_bar,
            n_obs=int(oos_net.size),
            n_trials=total_trials,
            skewness=skew,
            excess_kurtosis=ex_kurt,
        )

        summaries.append(
            TakerBacktestSummary(
                model_name=f"{model_type}_expected_edge",
                taker_fee_bps=float(fee_bps),
                edge_threshold_bps=float(np.median(chosen_thresholds)),
                n_oos_bars=int(oos_net.size),
                n_trades=n_trades,
                long_trades=long_trades,
                short_trades=short_trades,
                win_rate=win_rate,
                total_gross_bps=total_gross,
                total_net_bps=total_net,
                mean_net_bps_per_trade=mean_per_trade,
                mean_net_bps_per_bar=mean_per_bar,
                daily_net_bps=daily_net,
                sharpe_bar=sharpe_bar,
                sharpe_daily_annualized=sharpe_daily_ann,
                hac=hac,
                bootstrap=boot,
                dsr=dsr,
            )
        )
    return summaries


def generate_oos_walk_forward_alpha(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    folds: Sequence[CVFold],
    *,
    target_col: str = "mid_ret_bps",
    backend: AlphaBackend = "ridge",
    ridge_alpha: float = 100.0,
    seed: int = 42,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Generate strictly out-of-sample alpha predictions aligned to test decision timestamps.

    Returns ``(signal_ts_ms, alpha_bps, vol_bps)`` ready for passive market-making replay.
    """
    required = {"decision_time_ms", target_col, *feature_cols}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")

    x_all = np.column_stack(
        [np.asarray(df[col].cast(pl.Float64).to_numpy(), dtype=np.float64) for col in feature_cols]
    )
    y_all = np.asarray(df[target_col].cast(pl.Float64).to_numpy(), dtype=np.float64)
    d_ts = np.asarray(df["decision_time_ms"].to_numpy(), dtype=np.int64)
    vol_all = (
        np.asarray(df["rv_60s_bps"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy(), dtype=np.float64)
        if "rv_60s_bps" in df.columns
        else np.zeros(df.height, dtype=np.float64)
    )

    ts_chunks: list[NDArray[np.int64]] = []
    alpha_chunks: list[NDArray[np.float64]] = []
    vol_chunks: list[NDArray[np.float64]] = []

    for fold in folds:
        if fold.train_idx.size < 10 or fold.test_idx.size == 0:
            continue
        model = AlphaSignalModel(backend=backend, alpha=ridge_alpha, random_state=seed + fold.fold)
        model.fit(x_all[fold.train_idx], y_all[fold.train_idx])
        preds = model.predict_alpha_bps(x_all[fold.test_idx])
        ts_chunks.append(d_ts[fold.test_idx])
        alpha_chunks.append(preds)
        vol_chunks.append(vol_all[fold.test_idx])

    if not ts_chunks:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.concatenate(ts_chunks),
        np.concatenate(alpha_chunks),
        np.concatenate(vol_chunks),
    )
