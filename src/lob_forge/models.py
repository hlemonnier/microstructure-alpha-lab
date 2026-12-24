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
from scipy.linalg import blas as scipy_blas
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
StandardizeMode = Literal["online", "warm_start", "none"]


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
        if ts_arr is None and (self.purge_ms > 0 or self.embargo_ms > 0 or end_arr is not None):
            raise ValueError("timestamps_ms is required to apply purge_ms, embargo_ms or label_end_ms")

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
        timestamps_ms: NDArray[np.int64] | None = None,
        label_end_ms: NDArray[np.int64] | None = None,
    ) -> list[CVFold]:
        """Split by row blocks; pass timestamps to also apply ``purge_ms``/``embargo_ms`` at each boundary."""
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
        folds: list[CVFold] = []
        for idx, split in enumerate(raw_splits, start=1):
            val_raw = np.asarray(split.validation_indices, dtype=np.int64)
            test_idx = np.asarray(split.test_indices, dtype=np.int64)
            train_idx, train_purged = self._purge_prior_indices(
                np.asarray(split.train_indices, dtype=np.int64),
                next_idx=val_raw if val_raw.size > 0 else test_idx,
                timestamps_ms=timestamps_ms,
                label_end_ms=label_end_ms,
            )
            val_idx, val_purged = self._purge_prior_indices(
                val_raw, next_idx=test_idx, timestamps_ms=timestamps_ms, label_end_ms=label_end_ms
            )
            folds.append(
                CVFold(
                    fold=idx,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    test_idx=test_idx,
                    train_purged=split.train_purged + train_purged,
                    val_purged=split.validation_purged + val_purged,
                )
            )
        return folds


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

    if not c_reg > 0:
        raise ValueError("c_reg must be positive")
    clf = LogisticRegression(max_iter=200, solver="lbfgs")
    # scikit-learn 1.10 replaced inverse regularization C with alpha = 1 / C.
    if "alpha" in clf.get_params(deep=False):
        clf.set_params(alpha=1.0 / c_reg)
    else:
        clf.set_params(C=c_reg)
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

    # Only rows with a signal and a known exit can trade; walk those alone.
    can_trade = ((actions == 1) & np.isfinite(long_gross_bps)) | ((actions == -1) & np.isfinite(short_gross_bps))
    signal_rows = np.flatnonzero(can_trade)
    entries = decision_times_ms[signal_rows].tolist()
    exits = exit_times_ms[signal_rows].tolist()
    taken: list[int] = []
    next_free_ts = np.iinfo(np.int64).min
    for i, (entry_ts, exit_ts) in enumerate(zip(entries, exits, strict=True)):
        if entry_ts >= next_free_ts:
            taken.append(i)
            next_free_ts = exit_ts

    rows = signal_rows[taken]
    is_long = actions[rows] == 1
    gross_long, gross_short = long_gross_bps[rows], short_gross_bps[rows]
    bar_gross[rows] = np.where(is_long, gross_long, gross_short)
    bar_net[rows] = np.where(
        is_long, long_net_edge_bps(gross_long, one_way_cost_bps), short_net_edge_bps(gross_short, one_way_cost_bps)
    )
    exec_side[rows] = np.where(is_long, 1, -1)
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
    if selection_metric not in {"validation_net_pnl", "validation_gross_pnl"}:
        raise ValueError(
            f"taker threshold selection supports only validation_net_pnl or validation_gross_pnl, got {selection_metric!r}"
        )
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


class OnlineRLSAlpha:
    """Strictly causal exponentially-weighted Recursive Least Squares (RLS) alpha predictor.

    Uses rank-1 Sherman-Morrison updates over a centered unpenalized intercept
    formulation so that when ``forgetting_factor == 1.0`` (and all labels are
    released), weights and predictions match closed-form
    ``Ridge(alpha=init_ridge_alpha, fit_intercept=fit_intercept)`` to machine
    precision (< 1e-10).

    Delayed-label causality contract:
    In :meth:`predict_and_update_stream`, at decision time ``d_t``, predictions
    are formed strictly BEFORE observing ``y_t``, and an observation ``(x_k, y_k)``
    is ingested into both the causal standardizer and the RLS covariance/weight
    recursion ONLY once its forward label has physically realized:
    ``exit_ts_ms[k] <= decision_time_ms[t]`` (and ``decision_time_ms[k] < decision_time_ms[t]``
    when ``exit_ts_ms[k] == decision_time_ms[t]``).
    """

    def __init__(
        self,
        *,
        forgetting_factor: float | None = None,
        half_life_updates: float | None = None,
        half_life_seconds: float | None = None,
        init_ridge_alpha: float = 100.0,
        fit_intercept: bool = True,
        standardize: StandardizeMode = "online",
        clip_z: float | None = 10.0,
        min_p_diag: float = 1e-10,
        max_p_diag: float | None = None,
        maintain_ridge_prior: bool = True,
        min_std_updates: int = 2,
    ) -> None:
        specified = sum(
            param is not None for param in (forgetting_factor, half_life_updates, half_life_seconds)
        )
        if specified > 1:
            raise ValueError(
                "Specify at most one of forgetting_factor, half_life_updates, or half_life_seconds"
            )
        if not math.isfinite(init_ridge_alpha) or init_ridge_alpha <= 0.0:
            raise ValueError("init_ridge_alpha must be positive and finite")
        if standardize not in {"online", "warm_start", "none"}:
            raise ValueError(f"standardize must be 'online', 'warm_start', or 'none', got {standardize!r}")
        if clip_z is not None and (not math.isfinite(clip_z) or clip_z <= 0.0):
            raise ValueError("clip_z must be positive and finite when provided")
        if not math.isfinite(min_p_diag) or min_p_diag <= 0.0:
            raise ValueError("min_p_diag must be positive and finite")
        resolved_max_p = max(10.0 / float(init_ridge_alpha), 1.0) if max_p_diag is None else float(max_p_diag)
        if not math.isfinite(resolved_max_p) or resolved_max_p <= min_p_diag:
            raise ValueError("max_p_diag must be finite and strictly greater than min_p_diag")
        if min_std_updates < 1:
            raise ValueError("min_std_updates must be >= 1")

        self._mode: Literal["fixed", "time"] = "fixed"
        self._fixed_lambda: float = 1.0
        self._half_life_updates: float | None = None
        self._half_life_seconds: float | None = None

        if forgetting_factor is not None:
            lam = float(forgetting_factor)
            if not math.isfinite(lam) or not (0.0 < lam <= 1.0):
                raise ValueError("forgetting_factor must lie in (0, 1]")
            self._fixed_lambda = lam
            self._mode = "fixed"
        elif half_life_updates is not None:
            hl_u = float(half_life_updates)
            if math.isnan(hl_u) or hl_u <= 0.0:
                raise ValueError("half_life_updates must be positive")
            self._half_life_updates = hl_u
            self._fixed_lambda = 1.0 if math.isinf(hl_u) else math.pow(2.0, -1.0 / hl_u)
            self._mode = "fixed"
        elif half_life_seconds is not None:
            hl_s = float(half_life_seconds)
            if math.isnan(hl_s) or hl_s <= 0.0:
                raise ValueError("half_life_seconds must be positive")
            self._half_life_seconds = hl_s
            self._mode = "fixed" if math.isinf(hl_s) else "time"
            self._fixed_lambda = 1.0

        self.init_ridge_alpha = float(init_ridge_alpha)
        self.fit_intercept = bool(fit_intercept)
        self.standardize: StandardizeMode = standardize
        self.clip_z = clip_z
        self.min_p_diag = float(min_p_diag)
        self.max_p_diag = resolved_max_p
        self.maintain_ridge_prior = bool(maintain_ridge_prior)
        self.min_std_updates = int(min_std_updates)

        self._n_features: int | None = None
        self._p: NDArray[np.float64] | None = None
        self._theta: NDArray[np.float64] | None = None
        self._mu_z: NDArray[np.float64] | None = None
        self._mu_y: float = 0.0
        self._weight_sum: float = 0.0
        self._n_updates: int = 0
        self._last_update_ts_ms: int | None = None
        self._cum_log_lambda: float = 0.0
        self._last_reg_log_lambda: NDArray[np.float64] | None = None

        self._fixed_standardizer: FoldStandardizer | None = None
        self._feat_mean: NDArray[np.float64] | None = None
        self._feat_m2: NDArray[np.float64] | None = None
        self._feat_std: NDArray[np.float64] | None = None  # stds of the current moments, once computed
        self._feat_weight: float = 0.0
        self._feat_count: int = 0

    @property
    def is_unweighted(self) -> bool:
        return self._mode == "fixed" and self._fixed_lambda == 1.0

    @property
    def n_updates(self) -> int:
        return self._n_updates

    @property
    def coef_(self) -> NDArray[np.float64]:
        if self._theta is None:
            raise RuntimeError("OnlineRLSAlpha has not been initialized or updated yet")
        return self._theta.copy()

    @property
    def intercept_(self) -> float:
        if self._theta is None or self._mu_z is None:
            raise RuntimeError("OnlineRLSAlpha has not been initialized or updated yet")
        if not self.fit_intercept:
            return 0.0
        return float(self._mu_y - float(np.dot(self._theta, self._mu_z)))

    @property
    def covariance_(self) -> NDArray[np.float64]:
        if self._p is None:
            raise RuntimeError("OnlineRLSAlpha has not been initialized or updated yet")
        return self._p.copy()

    def _init_state(self, n_features: int) -> None:
        if n_features <= 0:
            raise ValueError("n_features must be positive")
        self._n_features = n_features
        init_diag = min(max(1.0 / self.init_ridge_alpha, self.min_p_diag), self.max_p_diag)
        self._p = np.asfortranarray(np.eye(n_features, dtype=np.float64) * init_diag)
        self._theta = np.zeros(n_features, dtype=np.float64)
        self._mu_z = np.zeros(n_features, dtype=np.float64)
        self._mu_y = 0.0
        self._weight_sum = 0.0
        self._n_updates = 0
        self._last_update_ts_ms = None
        self._cum_log_lambda = 0.0
        self._last_reg_log_lambda = np.zeros(n_features, dtype=np.float64)
        self._feat_mean = np.zeros(n_features, dtype=np.float64)
        self._feat_m2 = np.zeros(n_features, dtype=np.float64)
        self._feat_std = None
        self._feat_weight = 0.0
        self._feat_count = 0

    def _step_lambda(self, timestamp_ms: int | None) -> float:
        if self._n_updates == 0:
            return 1.0
        if self._mode == "fixed":
            return self._fixed_lambda
        assert self._half_life_seconds is not None
        if self._last_update_ts_ms is None or timestamp_ms is None:
            dt_sec = 1.0
        else:
            dt_sec = max(0.0, (int(timestamp_ms) - self._last_update_ts_ms) / 1000.0)
        if dt_sec <= 0.0:
            return 1.0
        return max(1e-6, math.pow(2.0, -dt_sec / self._half_life_seconds))

    def _stabilize_p(self) -> None:
        assert self._p is not None
        p = self._p
        p += p.T
        p *= 0.5
        diag = p.diagonal()
        if float(np.min(diag)) < self.min_p_diag:
            idx = np.flatnonzero(diag < self.min_p_diag)
            p[idx, idx] = self.min_p_diag
            diag = p.diagonal()
        if float(np.max(diag)) > self.max_p_diag:
            # PSD-preserving symmetric diagonal scaling D P D.
            scale = np.minimum(1.0, np.sqrt(self.max_p_diag / np.maximum(diag, self.min_p_diag)))
            p *= scale[:, None]
            p *= scale[None, :]
            p += p.T
            p *= 0.5

    def _clip_row(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # np.clip costs several times more on one short row.
        return z if self.clip_z is None else np.minimum(np.maximum(z, -self.clip_z), self.clip_z)

    def _online_stds(self) -> NDArray[np.float64]:
        if self._feat_std is None:
            assert self._feat_m2 is not None
            var = self._feat_m2 / self._feat_weight
            self._feat_std = np.where(var > 1e-12, np.sqrt(np.maximum(var, 0.0)), 1.0)
        return self._feat_std

    def _transform_one(self, x_row: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.standardize == "none":
            return np.asarray(np.where(np.isfinite(x_row), x_row, 0.0), dtype=np.float64)

        if self.standardize == "warm_start":
            if self._fixed_standardizer is not None:
                filled = np.where(np.isfinite(x_row), x_row, self._fixed_standardizer.means)
                z = (filled - self._fixed_standardizer.means) / self._fixed_standardizer.stds
                if self.clip_z is not None:
                    z = np.clip(z, -self.clip_z, self.clip_z)
                return np.asarray(z, dtype=np.float64)
            z = np.where(np.isfinite(x_row), x_row, 0.0)
            if self.clip_z is not None:
                z = np.clip(z, -self.clip_z, self.clip_z)
            return np.asarray(z, dtype=np.float64)

        # Causal online standardizer (uses ONLY released/past statistics).
        assert self._feat_mean is not None and self._feat_m2 is not None
        if self._feat_count == 0:
            z = np.where(np.isfinite(x_row), x_row, 0.0)
        else:
            filled = np.where(np.isfinite(x_row), x_row, self._feat_mean)
            if self._feat_count < self.min_std_updates or self._feat_weight <= 0.0:
                z = filled - self._feat_mean
            else:
                z = (filled - self._feat_mean) / self._online_stds()
        return self._clip_row(z)

    def _update_online_standardizer(self, x_row: NDArray[np.float64], lam: float) -> NDArray[np.float64]:
        assert self._feat_mean is not None and self._feat_m2 is not None
        if self._feat_count == 0:
            clean = np.where(np.isfinite(x_row), x_row, 0.0)
            self._feat_mean[:] = clean
            self._feat_m2[:] = 0.0
            self._feat_weight = 1.0
            self._feat_count = 1
            return np.zeros_like(clean)

        clean = np.where(np.isfinite(x_row), x_row, self._feat_mean)
        w_prev = lam * self._feat_weight
        w_new = w_prev + 1.0
        diff = clean - self._feat_mean
        self._feat_mean += diff / w_new
        diff2 = clean - self._feat_mean
        self._feat_m2 *= lam
        self._feat_m2 += diff * diff2
        self._feat_weight = w_new
        self._feat_count += 1
        self._feat_std = None

        if self._feat_count < self.min_std_updates:
            return self._clip_row(clean - self._feat_mean)
        return self._clip_row((clean - self._feat_mean) / self._online_stds())

    def warm_start(
        self,
        x_train: ArrayLike,
        y_train: ArrayLike,
        *,
        timestamps_ms: ArrayLike | None = None,
    ) -> OnlineRLSAlpha:
        """Initialize RLS state directly from a purged training fold (vectorized exact fit)."""
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError(f"x_train must be non-empty 2D array, got shape {x.shape}")
        if y.ndim != 1 or y.shape[0] != x.shape[0]:
            raise ValueError("y_train must be 1D with the same length as x_train")

        valid = np.isfinite(y)
        min_required = 2 if self.standardize != "none" else 1
        n_valid = int(np.sum(valid))
        if n_valid < min_required:
            raise ValueError(f"Need at least {min_required} finite targets for warm_start, got {n_valid}")

        x_v = x[valid]
        y_v = y[valid]
        d = int(x_v.shape[1])
        self._init_state(d)

        ts_v: NDArray[np.int64] | None = None
        if timestamps_ms is not None:
            ts_all = np.asarray(timestamps_ms, dtype=np.int64)
            if ts_all.ndim != 1 or ts_all.shape[0] != x.shape[0]:
                raise ValueError("timestamps_ms must be 1D with the same length as x_train")
            ts_v = ts_all[valid]

        if self.is_unweighted:
            weights = np.ones(n_valid, dtype=np.float64)
        elif self._mode == "fixed":
            ages = np.arange(n_valid - 1, -1, -1, dtype=np.float64)
            weights = np.power(self._fixed_lambda, ages)
        else:
            assert self._half_life_seconds is not None
            if ts_v is not None:
                dt_sec = np.maximum(0.0, (int(ts_v[-1]) - ts_v).astype(np.float64) / 1000.0)
            else:
                dt_sec = np.arange(n_valid - 1, -1, -1, dtype=np.float64)
            weights = np.power(2.0, -dt_sec / self._half_life_seconds)

        w_sum = float(np.sum(weights))
        if w_sum <= 0.0:
            raise ValueError("Effective training weight sum must be positive")

        if self.standardize == "warm_start":
            self._fixed_standardizer = FoldStandardizer.fit(x_v, clip_z=self.clip_z)
            z_v = self._fixed_standardizer.transform(x_v)
        elif self.standardize == "online":
            finite_mask = np.isfinite(x_v)
            w_col = weights[:, None]
            w_feat = np.sum(np.where(finite_mask, w_col, 0.0), axis=0)
            x_zero = np.where(finite_mask, x_v, 0.0)
            feat_mean = np.where(w_feat > 0.0, np.sum(x_zero * w_col, axis=0) / np.where(w_feat > 0.0, w_feat, 1.0), 0.0)
            x_filled = np.where(finite_mask, x_v, feat_mean[None, :])
            diffs = x_filled - feat_mean[None, :]
            feat_m2 = np.sum((diffs * diffs) * w_col, axis=0)
            feat_var = feat_m2 / w_sum
            stds = np.where(feat_var > 1e-12, np.sqrt(np.maximum(feat_var, 0.0)), 1.0)
            z_v = (x_filled - feat_mean[None, :]) / stds[None, :]
            if self.clip_z is not None:
                z_v = np.clip(z_v, -self.clip_z, self.clip_z)
            assert self._feat_mean is not None and self._feat_m2 is not None
            self._feat_mean[:] = feat_mean
            self._feat_m2[:] = feat_m2
            self._feat_weight = w_sum
            self._feat_count = n_valid
        else:
            z_v = np.where(np.isfinite(x_v), x_v, 0.0)

        if self.fit_intercept:
            mu_z = np.asarray((weights @ z_v) / w_sum, dtype=np.float64)
            mu_y = float(np.dot(weights, y_v) / w_sum)
            zc = z_v - mu_z[None, :]
            yc = y_v - mu_y
            scatter = (zc * weights[:, None]).T @ zc
            rhs = zc.T @ (weights * yc)
        else:
            mu_z = np.zeros(d, dtype=np.float64)
            mu_y = 0.0
            scatter = (z_v * weights[:, None]).T @ z_v
            rhs = z_v.T @ (weights * y_v)

        prior_scale = (
            self.init_ridge_alpha
            if (self.maintain_ridge_prior or self.is_unweighted)
            else max(self.init_ridge_alpha * float(weights[0]), 1.0 / self.max_p_diag)
        )
        precision = scatter + prior_scale * np.eye(d, dtype=np.float64)
        precision = 0.5 * (precision + precision.T)
        p_mat = np.linalg.solve(precision, np.eye(d, dtype=np.float64))
        theta = np.linalg.solve(precision, rhs)

        self._p = np.asfortranarray(0.5 * (p_mat + p_mat.T))
        self._theta = np.asarray(theta, dtype=np.float64)
        self._mu_z = mu_z
        self._mu_y = mu_y
        self._weight_sum = w_sum
        self._n_updates = n_valid
        self._cum_log_lambda = 0.0
        assert self._last_reg_log_lambda is not None
        self._last_reg_log_lambda[:] = 0.0
        self._last_update_ts_ms = int(ts_v[-1]) if ts_v is not None else None
        self._stabilize_p()
        return self

    def _replenish_prior_coord(self, j: int, dger: object) -> None:
        assert self._p is not None and self._theta is not None and self._last_reg_log_lambda is not None
        log_gap = self._cum_log_lambda - float(self._last_reg_log_lambda[j])
        self._last_reg_log_lambda[j] = self._cum_log_lambda
        decay = 0.0 if log_gap < -500.0 else math.exp(log_gap)
        w_r = (1.0 - decay) * self.init_ridge_alpha
        if w_r <= 1e-18:
            return
        p_j = self._p[:, j].copy()
        p_jj = float(p_j[j])
        denom = 1.0 + w_r * p_jj
        if denom <= 1e-18:
            return
        scale = w_r / denom
        self._theta -= (scale * float(self._theta[j])) * p_j
        dger(-scale, p_j, p_j, a=self._p, overwrite_a=1)  # type: ignore[operator]

    def _update_z_fast(
        self,
        z: NDArray[np.float64],
        y_val: float,
        dger: object,
        lam: float,
    ) -> None:
        assert self._p is not None and self._theta is not None and self._mu_z is not None
        p = self._p
        theta = self._theta
        mu_z = self._mu_z

        if self.fit_intercept:
            w_prev = lam * self._weight_sum
            w_new = w_prev + 1.0
            gamma = w_prev / w_new
            delta = z - mu_z
            ey = y_val - self._mu_y
            mu_z += delta / w_new
            self._mu_y += ey / w_new
            self._weight_sum = w_new
            if gamma > 0.0:
                u = p @ delta
                denom = lam + gamma * float(np.dot(delta, u))
                if denom > 1e-18:
                    scale = gamma / denom
                    err = ey - float(np.dot(delta, theta))
                    theta += (scale * err) * u
                    dger(-scale, u, u, a=p, overwrite_a=1)  # type: ignore[operator]
                if lam < 1.0:
                    p *= 1.0 / lam
        else:
            u = p @ z
            denom = lam + float(np.dot(z, u))
            if denom > 1e-18:
                inv_denom = 1.0 / denom
                err = y_val - float(np.dot(z, theta))
                theta += (err * inv_denom) * u
                dger(-inv_denom, u, u, a=p, overwrite_a=1)  # type: ignore[operator]
            if lam < 1.0:
                p *= 1.0 / lam
            self._weight_sum = lam * self._weight_sum + 1.0

        self._n_updates += 1

        if lam < 1.0 and self.maintain_ridge_prior:
            self._cum_log_lambda += math.log(lam)
            d = int(theta.shape[0])
            if lam < 0.9:
                for coord in range(d):
                    self._replenish_prior_coord(coord, dger)
            else:
                self._replenish_prior_coord((self._n_updates - 1) % d, dger)

        self._stabilize_p()

    def _update_row_fast(
        self,
        x_row: NDArray[np.float64],
        y_val: float,
        timestamp_ms: int | None,
        dger: object,
    ) -> None:
        if not math.isfinite(y_val):
            return
        if self._n_features is None:
            self._init_state(int(x_row.shape[0]))
        elif int(x_row.shape[0]) != self._n_features:
            raise ValueError(f"Expected {self._n_features} features, got {x_row.shape[0]}")

        lam = self._step_lambda(timestamp_ms)
        if timestamp_ms is not None:
            self._last_update_ts_ms = int(timestamp_ms)

        z = self._update_online_standardizer(x_row, lam) if self.standardize == "online" else self._transform_one(x_row)
        self._update_z_fast(z, y_val, dger, lam)

    def update(
        self,
        x: ArrayLike,
        y: float,
        *,
        timestamp_ms: int | None = None,
    ) -> OnlineRLSAlpha:
        """Ingest one realized observation ``(x, y)`` via rank-1 Sherman-Morrison update."""
        x_row = np.asarray(x, dtype=np.float64)
        if x_row.ndim != 1 or x_row.size == 0:
            raise ValueError(f"x must be non-empty 1D feature vector, got shape {x_row.shape}")
        self._update_row_fast(x_row, float(y), timestamp_ms, scipy_blas.dger)
        return self

    def predict_one(self, x: ArrayLike) -> float:
        """Predict target for a single feature vector using current causal weights."""
        x_row = np.asarray(x, dtype=np.float64)
        if x_row.ndim != 1 or x_row.size == 0:
            raise ValueError(f"x must be non-empty 1D feature vector, got shape {x_row.shape}")
        if self._n_features is None or self._theta is None or self._mu_z is None:
            return 0.0
        if int(x_row.shape[0]) != self._n_features:
            raise ValueError(f"Expected {self._n_features} features, got {x_row.shape[0]}")
        z = self._transform_one(x_row)
        if self.fit_intercept:
            return float(self._mu_y + float(np.dot(self._theta, z - self._mu_z)))
        return float(np.dot(self._theta, z))

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        """Batch-predict with current frozen causal weights (does not mutate state)."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] == 0:
            raise ValueError(f"x must be 2D array, got shape {arr.shape}")
        if arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self._n_features is None or self._theta is None or self._mu_z is None:
            return np.zeros(arr.shape[0], dtype=np.float64)
        if int(arr.shape[1]) != self._n_features:
            raise ValueError(f"Expected {self._n_features} features, got {arr.shape[1]}")

        if self.standardize == "none":
            z = np.where(np.isfinite(arr), arr, 0.0)
        elif self.standardize == "warm_start" and self._fixed_standardizer is not None:
            z = self._fixed_standardizer.transform(arr)
        elif self.standardize == "online" and self._feat_mean is not None and self._feat_m2 is not None:
            if self._feat_count == 0:
                z = np.where(np.isfinite(arr), arr, 0.0)
            else:
                filled = np.where(np.isfinite(arr), arr, self._feat_mean[None, :])
                if self._feat_count < self.min_std_updates or self._feat_weight <= 0.0:
                    z = filled - self._feat_mean[None, :]
                else:
                    var = self._feat_m2 / self._feat_weight
                    stds = np.where(var > 1e-12, np.sqrt(np.maximum(var, 0.0)), 1.0)
                    z = (filled - self._feat_mean[None, :]) / stds[None, :]
            if self.clip_z is not None:
                z = np.clip(z, -self.clip_z, self.clip_z)
        else:
            z = np.where(np.isfinite(arr), arr, 0.0)
            if self.clip_z is not None:
                z = np.clip(z, -self.clip_z, self.clip_z)

        if self.fit_intercept:
            return np.asarray(self._mu_y + (z - self._mu_z[None, :]) @ self._theta, dtype=np.float64)
        return np.asarray(z @ self._theta, dtype=np.float64)

    def predict_and_update_stream(
        self,
        x: ArrayLike,
        y: ArrayLike,
        decision_times_ms: ArrayLike,
        exit_times_ms: ArrayLike,
    ) -> NDArray[np.float64]:
        """Run strictly causal delayed-label online prediction and updating on a stream.

        At each step ``t`` (ordered chronologically by ``decision_times_ms``):
        1. Releases ONLY past observations ``k`` whose label has physically realized:
           ``exit_times_ms[k] <= decision_times_ms[t]`` (and ``decision_times_ms[k] < decision_times_ms[t]``
           if ``exit_times_ms[k] == decision_times_ms[t]``), ingesting ``(x[k], y[k])``
           into the RLS filter via Sherman-Morrison.
        2. Predicts ``y_hat[t]`` using weights ``w_{t-1}`` strictly BEFORE ``y[t]`` can
           ever be observed.
        """
        x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
        y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float64))
        d_ts = np.ascontiguousarray(np.asarray(decision_times_ms, dtype=np.int64))
        ex_ts = np.ascontiguousarray(np.asarray(exit_times_ms, dtype=np.int64))

        if x_arr.ndim != 2 or x_arr.shape[1] == 0:
            raise ValueError(f"x must be 2D with >= 1 feature, got shape {x_arr.shape}")
        n = int(x_arr.shape[0])
        if y_arr.shape != (n,) or d_ts.shape != (n,) or ex_ts.shape != (n,):
            raise ValueError("x, y, decision_times_ms, and exit_times_ms must have matching lengths")
        if n == 0:
            return np.empty(0, dtype=np.float64)
        if n > 1 and bool(np.any(d_ts[1:] < d_ts[:-1])):
            raise ValueError("decision_times_ms must be sorted in non-decreasing chronological order")
        finite_idx = np.flatnonzero(np.isfinite(y_arr)).astype(np.int64)
        if finite_idx.size > 0 and bool(np.any(ex_ts[finite_idx] < d_ts[finite_idx])):
            raise ValueError("exit_times_ms must be >= decision_times_ms for all finite-target observations")

        if self._n_features is None:
            self._init_state(int(x_arr.shape[1]))
        elif int(x_arr.shape[1]) != self._n_features:
            raise ValueError(f"Expected {self._n_features} features, got {x_arr.shape[1]}")

        # Sort release cursor over finite-target rows by (exit_times_ms, decision_times_ms)
        # so invalid NaN-target sentinel rows (e.g. exit_ts_ms == -1) still receive causal
        # predictions without crashing or ever releasing labels.
        release_order = (
            finite_idx[np.lexsort((d_ts[finite_idx], ex_ts[finite_idx]))]
            if finite_idx.size > 0
            else np.empty(0, dtype=np.int64)
        )
        n_release = int(release_order.shape[0])
        release_ptr = 0
        preds = np.empty(n, dtype=np.float64)
        dger = scipy_blas.dger
        assert self._theta is not None and self._mu_z is not None
        theta = self._theta
        mu_z = self._mu_z

        if self.standardize != "online":
            # Pure row-wise transformation using frozen train-only scaler (or identity):
            # zero cross-row dependence, strictly identical to per-row _transform_one.
            if self.standardize == "warm_start" and self._fixed_standardizer is not None:
                z_arr = np.ascontiguousarray(self._fixed_standardizer.transform(x_arr), dtype=np.float64)
            else:
                z_arr = np.ascontiguousarray(np.where(np.isfinite(x_arr), x_arr, 0.0), dtype=np.float64)
                if self.standardize == "warm_start" and self.clip_z is not None:
                    np.clip(z_arr, -self.clip_z, self.clip_z, out=z_arr)

            fit_int = self.fit_intercept
            intercept = float(self._mu_y - float(np.dot(theta, mu_z))) if fit_int else 0.0
            for t in range(n):
                dt = int(d_ts[t])
                updated = False
                while release_ptr < n_release:
                    k = int(release_order[release_ptr])
                    ex_k = int(ex_ts[k])
                    if ex_k > dt or (ex_k == dt and int(d_ts[k]) >= dt):
                        break
                    release_ptr += 1
                    lam = self._step_lambda(ex_k)
                    self._last_update_ts_ms = ex_k
                    self._update_z_fast(z_arr[k], float(y_arr[k]), dger, lam)
                    updated = True
                if updated and fit_int:
                    intercept = float(self._mu_y - float(np.dot(theta, mu_z)))
                preds[t] = (intercept + float(np.dot(theta, z_arr[t]))) if fit_int else float(np.dot(theta, z_arr[t]))
            return preds

        fit_int = self.fit_intercept
        for t in range(n):
            dt = int(d_ts[t])
            while release_ptr < n_release:
                k = int(release_order[release_ptr])
                ex_k = int(ex_ts[k])
                if ex_k > dt or (ex_k == dt and int(d_ts[k]) >= dt):
                    break
                release_ptr += 1
                self._update_row_fast(x_arr[k], float(y_arr[k]), ex_k, dger)

            zt = self._transform_one(x_arr[t])
            preds[t] = float(self._mu_y + float(np.dot(theta, zt - mu_z))) if fit_int else float(np.dot(theta, zt))

        return preds


@dataclass(frozen=True)
class RLSModelMetrics:
    model_name: str
    half_life_seconds: float | None
    n_oos_obs: int
    oos_mse: float
    oos_r2: float
    pearson_ic: float
    spearman_ic: float
    daily_ic: dict[str, float]
    daily_pearson_ic: dict[str, float]
    daily_mse: dict[str, float]
    daily_r2: dict[str, float]
    intraday_early_mse: float
    intraday_late_mse: float
    intraday_early_ic: float
    intraday_late_ic: float
    intraday_mse_improvement_gain: float
    mse_improvement_vs_batch: float
    mse_improvement_pct: float
    mse_improvement_hac: HACResult | None
    mean_weight_l2_drift: float


@dataclass(frozen=True)
class BatchVsOnlineRLSComparison:
    target_col: str
    ridge_alpha: float
    n_folds: int
    n_oos_obs: int
    oos_dates: tuple[str, ...]
    batch_ridge: RLSModelMetrics
    online_rls: tuple[RLSModelMetrics, ...]
    best_online_rls: RLSModelMetrics
    intraday_hourly_mse_diff: dict[str, dict[int, float]]
    intraday_hourly_ic: dict[str, dict[int, float]]


def _summarize_rls_predictions(
    *,
    model_name: str,
    half_life_seconds: float | None,
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
    baseline_mean: NDArray[np.float64],
    dates: NDArray[np.object_],
    utc_hours: NDArray[np.int8],
    batch_sq_err: NDArray[np.float64] | None,
    batch_early_mse: float | None,
    batch_late_mse: float | None,
    mean_weight_l2_drift: float,
    hac_lags: int | None,
) -> tuple[RLSModelMetrics, dict[int, float], dict[int, float]]:
    sq_err = (y_true - y_pred) ** 2
    oos_mse = float(np.mean(sq_err))
    sst = float(np.sum((y_true - baseline_mean) ** 2))
    sse = float(np.sum(sq_err))
    oos_r2 = 1.0 - sse / sst if sst > 1e-18 else 0.0
    pearson_ic = _safe_pearson(y_pred, y_true)
    spearman_ic = _safe_spearman(y_pred, y_true)

    daily_ic: dict[str, float] = {}
    daily_pearson_ic: dict[str, float] = {}
    daily_mse: dict[str, float] = {}
    daily_r2: dict[str, float] = {}
    for day in sorted({str(d) for d in dates}):
        mask = dates == day
        y_d = y_true[mask]
        p_d = y_pred[mask]
        b_d = baseline_mean[mask]
        daily_ic[day] = _safe_spearman(p_d, y_d)
        daily_pearson_ic[day] = _safe_pearson(p_d, y_d)
        daily_mse[day] = float(np.mean((y_d - p_d) ** 2))
        sst_d = float(np.sum((y_d - b_d) ** 2))
        daily_r2[day] = 1.0 - float(np.sum((y_d - p_d) ** 2)) / sst_d if sst_d > 1e-18 else 0.0

    early_mask = utc_hours < 12
    late_mask = utc_hours >= 12
    early_mse = float(np.mean(sq_err[early_mask])) if bool(early_mask.any()) else oos_mse
    late_mse = float(np.mean(sq_err[late_mask])) if bool(late_mask.any()) else oos_mse
    early_ic = _safe_spearman(y_pred[early_mask], y_true[early_mask]) if bool(early_mask.any()) else spearman_ic
    late_ic = _safe_spearman(y_pred[late_mask], y_true[late_mask]) if bool(late_mask.any()) else spearman_ic

    hourly_mse_diff: dict[int, float] = {}
    hourly_ic: dict[int, float] = {}
    for hr in range(24):
        h_mask = utc_hours == hr
        if not bool(h_mask.any()):
            continue
        hourly_ic[hr] = _safe_spearman(y_pred[h_mask], y_true[h_mask])
        if batch_sq_err is not None:
            hourly_mse_diff[hr] = float(np.mean(batch_sq_err[h_mask] - sq_err[h_mask]))
        else:
            hourly_mse_diff[hr] = 0.0

    if batch_sq_err is not None:
        mse_diff_series = batch_sq_err - sq_err
        mse_imp = float(np.mean(mse_diff_series))
        batch_mse_val = float(np.mean(batch_sq_err))
        mse_imp_pct = (100.0 * mse_imp / batch_mse_val) if batch_mse_val > 1e-18 else 0.0
        hac_res: HACResult | None = newey_west_hac(mse_diff_series, lags=hac_lags)
        b_early = batch_early_mse if batch_early_mse is not None else early_mse
        b_late = batch_late_mse if batch_late_mse is not None else late_mse
        intraday_gain = (b_late - late_mse) - (b_early - early_mse)
    else:
        mse_imp = 0.0
        mse_imp_pct = 0.0
        hac_res = None
        intraday_gain = 0.0

    metrics = RLSModelMetrics(
        model_name=model_name,
        half_life_seconds=half_life_seconds,
        n_oos_obs=int(y_true.size),
        oos_mse=oos_mse,
        oos_r2=oos_r2,
        pearson_ic=pearson_ic,
        spearman_ic=spearman_ic,
        daily_ic=daily_ic,
        daily_pearson_ic=daily_pearson_ic,
        daily_mse=daily_mse,
        daily_r2=daily_r2,
        intraday_early_mse=early_mse,
        intraday_late_mse=late_mse,
        intraday_early_ic=early_ic,
        intraday_late_ic=late_ic,
        intraday_mse_improvement_gain=intraday_gain,
        mse_improvement_vs_batch=mse_imp,
        mse_improvement_pct=mse_imp_pct,
        mse_improvement_hac=hac_res,
        mean_weight_l2_drift=mean_weight_l2_drift,
    )
    return metrics, hourly_mse_diff, hourly_ic


def compare_batch_vs_online_rls(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    folds: Sequence[CVFold],
    *,
    target_col: str = "mid_ret_bps",
    half_lives_sec: Sequence[float] = (1800.0, 7200.0, 28800.0),
    ridge_alpha: float = 100.0,
    standardize: StandardizeMode = "online",
    clip_z: float | None = 10.0,
    maintain_ridge_prior: bool = True,
    continuous_across_folds: bool = False,
    hac_lags: int | None = None,
) -> BatchVsOnlineRLSComparison:
    """Compare daily-retrained batch Ridge vs strictly causal Online RLS across walk-forward folds.

    For each fold:
    - Batch Ridge is trained strictly on ``fold.train_idx`` and held static across ``fold.test_idx``.
    - Each Online RLS model (one per ``half_lives_sec``) is warm-started strictly on
      ``fold.train_idx`` (or on ``folds[0].train_idx`` when ``continuous_across_folds=True``)
      and adapts online across ``fold.test_idx`` ingesting labels ONLY after
      ``exit_ts_ms[k] <= decision_time_ms[t]``.

    Returns OOS R^2, Spearman/Pearson IC, per-day IC/MSE, intraday early-vs-late and
    hourly adaptation metrics, and Newey-West HAC t-statistics for MSE improvement
    (``batch_sq_err - rls_sq_err``).
    """
    required = {"decision_time_ms", "exit_ts_ms", "source_date", target_col, *feature_cols}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")
    if not folds:
        raise ValueError("folds cannot be empty")
    if not half_lives_sec:
        raise ValueError("half_lives_sec cannot be empty")

    x_all = np.ascontiguousarray(
        np.column_stack(
            [np.asarray(df[col].cast(pl.Float64).to_numpy(), dtype=np.float64) for col in feature_cols]
        ),
        dtype=np.float64,
    )
    y_all = np.ascontiguousarray(np.asarray(df[target_col].cast(pl.Float64).to_numpy(), dtype=np.float64))
    d_ts_all = np.ascontiguousarray(np.asarray(df["decision_time_ms"].to_numpy(), dtype=np.int64))
    ex_ts_all = np.ascontiguousarray(np.asarray(df["exit_ts_ms"].to_numpy(), dtype=np.int64))
    dates_all = np.asarray(df["source_date"].to_numpy(), dtype=np.object_)
    if "utc_hour" in df.columns:
        hours_all = np.asarray(df["utc_hour"].cast(pl.Int8).to_numpy(), dtype=np.int8)
    else:
        hours_all = ((d_ts_all // 3_600_000) % 24).astype(np.int8)

    valid_folds = [f for f in folds if f.train_idx.size >= 10 and f.test_idx.size > 0]
    if not valid_folds:
        raise ValueError("No valid walk-forward folds with sufficient training and test rows")

    # 1) Daily / per-fold batch Ridge baseline.
    y_true_chunks: list[NDArray[np.float64]] = []
    batch_pred_chunks: list[NDArray[np.float64]] = []
    baseline_chunks: list[NDArray[np.float64]] = []
    date_chunks: list[NDArray[np.object_]] = []
    hour_chunks: list[NDArray[np.int8]] = []
    valid_test_masks: list[NDArray[np.bool_]] = []

    for fold in valid_folds:
        tr_idx = fold.train_idx
        te_idx = fold.test_idx
        tr_valid = np.isfinite(y_all[tr_idx])
        te_valid = np.isfinite(y_all[te_idx])
        valid_test_masks.append(te_valid)
        if int(np.sum(tr_valid)) < 2 or not bool(te_valid.any()):
            continue

        batch_model = AlphaSignalModel(backend="ridge", alpha=ridge_alpha, clip_z=clip_z)
        batch_model.fit(x_all[tr_idx[tr_valid]], y_all[tr_idx[tr_valid]])
        te_idx_v = te_idx[te_valid]
        batch_preds = batch_model.predict_alpha_bps(x_all[te_idx_v])

        y_true_chunks.append(y_all[te_idx_v])
        batch_pred_chunks.append(batch_preds)
        baseline_chunks.append(np.full(te_idx_v.size, batch_model.train_target_mean, dtype=np.float64))
        date_chunks.append(dates_all[te_idx_v])
        hour_chunks.append(hours_all[te_idx_v])

    if not y_true_chunks:
        raise ValueError("No finite OOS test targets found across folds")

    y_oos = np.concatenate(y_true_chunks)
    batch_oos = np.concatenate(batch_pred_chunks)
    baseline_oos = np.concatenate(baseline_chunks)
    dates_oos = np.concatenate(date_chunks)
    hours_oos = np.concatenate(hour_chunks)
    batch_sq_err = (y_oos - batch_oos) ** 2

    batch_metrics, batch_h_diff, batch_h_ic = _summarize_rls_predictions(
        model_name="batch_ridge",
        half_life_seconds=None,
        y_true=y_oos,
        y_pred=batch_oos,
        baseline_mean=baseline_oos,
        dates=dates_oos,
        utc_hours=hours_oos,
        batch_sq_err=None,
        batch_early_mse=None,
        batch_late_mse=None,
        mean_weight_l2_drift=0.0,
        hac_lags=hac_lags,
    )

    hourly_mse_diff_all: dict[str, dict[int, float]] = {"batch_ridge": batch_h_diff}
    hourly_ic_all: dict[str, dict[int, float]] = {"batch_ridge": batch_h_ic}

    # 2) Online RLS models across candidate half-lives.
    rls_results: list[RLSModelMetrics] = []
    for hl_raw in half_lives_sec:
        hl_sec = float(hl_raw)
        model_name = f"online_rls_hl_{int(round(hl_sec))}s" if math.isfinite(hl_sec) else "online_rls_hl_inf"

        rls_pred_chunks: list[NDArray[np.float64]] = []
        drifts: list[float] = []
        persistent_rls: OnlineRLSAlpha | None = None

        for fold_idx, fold in enumerate(valid_folds):
            tr_idx = fold.train_idx
            te_idx = fold.test_idx
            tr_valid = np.isfinite(y_all[tr_idx])
            te_valid = valid_test_masks[fold_idx]
            if int(np.sum(tr_valid)) < 2 or not bool(te_valid.any()):
                continue

            if continuous_across_folds and persistent_rls is not None:
                rls = persistent_rls
            else:
                rls = OnlineRLSAlpha(
                    half_life_seconds=hl_sec,
                    init_ridge_alpha=ridge_alpha,
                    fit_intercept=True,
                    standardize=standardize,
                    clip_z=clip_z,
                    maintain_ridge_prior=maintain_ridge_prior,
                )
                tr_v = tr_idx[tr_valid]
                rls.warm_start(x_all[tr_v], y_all[tr_v], timestamps_ms=ex_ts_all[tr_v])
                if continuous_across_folds:
                    persistent_rls = rls

            theta_start = rls.coef_
            te_preds_all = rls.predict_and_update_stream(
                x_all[te_idx],
                y_all[te_idx],
                d_ts_all[te_idx],
                ex_ts_all[te_idx],
            )
            theta_end = rls.coef_
            drifts.append(float(np.linalg.norm(theta_end - theta_start)))
            rls_pred_chunks.append(te_preds_all[te_valid])

        rls_oos = np.concatenate(rls_pred_chunks)
        rls_metrics, h_diff, h_ic = _summarize_rls_predictions(
            model_name=model_name,
            half_life_seconds=hl_sec,
            y_true=y_oos,
            y_pred=rls_oos,
            baseline_mean=baseline_oos,
            dates=dates_oos,
            utc_hours=hours_oos,
            batch_sq_err=batch_sq_err,
            batch_early_mse=batch_metrics.intraday_early_mse,
            batch_late_mse=batch_metrics.intraday_late_mse,
            mean_weight_l2_drift=float(np.mean(drifts)) if drifts else 0.0,
            hac_lags=hac_lags,
        )
        rls_results.append(rls_metrics)
        hourly_mse_diff_all[model_name] = h_diff
        hourly_ic_all[model_name] = h_ic

    best_rls = min(rls_results, key=lambda item: item.oos_mse)
    oos_dates = tuple(sorted({str(d) for d in dates_oos}))
    return BatchVsOnlineRLSComparison(
        target_col=target_col,
        ridge_alpha=float(ridge_alpha),
        n_folds=len(valid_folds),
        n_oos_obs=int(y_oos.size),
        oos_dates=oos_dates,
        batch_ridge=batch_metrics,
        online_rls=tuple(rls_results),
        best_online_rls=best_rls,
        intraday_hourly_mse_diff=hourly_mse_diff_all,
        intraday_hourly_ic=hourly_ic_all,
    )
