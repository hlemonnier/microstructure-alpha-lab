"""Dependence-aware econometric inference and multiple-testing controls.

Implements:
- Newey-West (1987, 1994) HAC standard errors with Bartlett kernel and automatic lag selection.
- Politis-Romano (1994) circular stationary block bootstrap for mean and Sharpe ratio.
- Paired calendar-date cluster/block bootstrap confidence intervals.
- Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) with non-normality adjustment.
- White's (2000) Reality Check for data snooping across M tested strategies.
- Benjamini-Hochberg (FDR) and Bonferroni (FWER) multiple-testing adjustments.
- Exact 3-class log-loss decomposition into movement (volatility) and conditional direction.
- Finite-validated sample lag-k autocorrelation for return and risk diagnostics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

_EULER_MASCHERONI = 0.5772156649015329


@dataclass(frozen=True)
class HACResult:
    mean: float
    se: float
    t_stat: float
    p_one_sided: float
    p_two_sided: float
    lags: int
    n_obs: int
    long_run_variance: float


@dataclass(frozen=True)
class StationaryBootstrapResult:
    mean: float
    mean_se: float
    mean_ci_low: float
    mean_ci_high: float
    p_one_sided: float
    p_two_sided: float
    sharpe: float
    sharpe_se: float
    sharpe_ci_low: float
    sharpe_ci_high: float
    n_obs: int
    expected_block_size: float
    samples: int
    confidence: float


@dataclass(frozen=True)
class PairedClusterCIResult:
    mean: float
    se: float
    ci_low: float
    ci_high: float
    p_one_sided: float
    p_two_sided: float
    n_dates: int
    block_length: int
    samples: int
    confidence: float


@dataclass(frozen=True)
class DeflatedSharpeResult:
    dsr: float
    p_value: float
    z_stat: float
    observed_sharpe: float
    expected_max_sharpe: float
    psr_zero: float
    n_obs: int
    n_trials: int
    skewness: float
    excess_kurtosis: float


@dataclass(frozen=True)
class RealityCheckResult:
    p_value: float
    test_statistic: float
    best_strategy_index: int
    best_mean_diff: float
    strategy_means: tuple[float, ...]
    n_obs: int
    n_strategies: int
    expected_block_size: float
    samples: int


@dataclass(frozen=True)
class MultipleTestingResult:
    method: str
    threshold: float
    raw_p_values: tuple[float, ...]
    adjusted_p_values: tuple[float, ...]
    rejected: tuple[bool, ...]
    n_rejected: int


@dataclass(frozen=True)
class LogLossDecomposition:
    total_log_loss: float
    movement_binary_log_loss: float
    movement_rate: float
    conditional_direction_log_loss: float
    movement_auc: float
    conditional_direction_auc: float
    null_total_log_loss: float
    null_movement_log_loss: float
    null_conditional_direction_log_loss: float
    n_obs: int
    n_movers: int


def _as_finite_1d(values: ArrayLike, *, name: str = "values") -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty")
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _newey_west_auto_lags(n_obs: int) -> int:
    if n_obs <= 1:
        return 0
    raw_lag = int(math.floor(4.0 * ((n_obs / 100.0) ** (2.0 / 9.0))))
    return max(0, min(raw_lag, n_obs - 1))


def newey_west_hac(values: ArrayLike, lags: int | None = None) -> HACResult:
    """Newey-West HAC inference for the mean of a serially correlated series.

    Uses Bartlett kernel weights w_l = 1 - l / (L + 1) and automatic Newey-West
    (1994) lag selection floor(4 * (n / 100)^(2/9)) when ``lags`` is None.
    P-values use Student-t with n - 1 degrees of freedom (one-sided tests H1: mean > 0).
    """
    arr = _as_finite_1d(values)
    n = int(arr.size)
    lag = _newey_west_auto_lags(n) if lags is None else int(lags)
    if lag < 0 or lag >= n:
        raise ValueError(f"lags must satisfy 0 <= lags < n_obs ({n}), got {lag}")

    mean = float(np.mean(arr))
    if n == 1:
        return HACResult(
            mean=mean,
            se=0.0,
            t_stat=0.0,
            p_one_sided=0.5,
            p_two_sided=1.0,
            lags=0,
            n_obs=1,
            long_run_variance=0.0,
        )

    centered = arr - mean
    gamma0 = float(np.dot(centered, centered) / n)
    lrv = gamma0
    for ell in range(1, lag + 1):
        weight = 1.0 - ell / (lag + 1.0)
        gamma_ell = float(np.dot(centered[ell:], centered[:-ell]) / n)
        lrv += 2.0 * weight * gamma_ell
    lrv = max(lrv, 0.0)
    se = math.sqrt(lrv / n)

    if se == 0.0:
        if mean == 0.0:
            t_stat, p_one, p_two = 0.0, 0.5, 1.0
        elif mean > 0.0:
            t_stat, p_one, p_two = math.inf, 0.0, 0.0
        else:
            t_stat, p_one, p_two = -math.inf, 1.0, 0.0
    else:
        t_stat = mean / se
        df = n - 1
        p_one = float(stats.t.sf(t_stat, df=df))
        p_two = float(min(1.0, 2.0 * stats.t.sf(abs(t_stat), df=df)))

    return HACResult(
        mean=mean,
        se=se,
        t_stat=t_stat,
        p_one_sided=p_one,
        p_two_sided=p_two,
        lags=lag,
        n_obs=n,
        long_run_variance=lrv,
    )


def _stationary_bootstrap_blocks(
    n_obs: int,
    expected_block_size: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Sample circular block starts and geometric lengths summing to exactly n_obs."""
    p = 1.0 / expected_block_size
    est_blocks = max(16, int(math.ceil(1.6 * n_obs * p)) + 16)
    lengths_chunks: list[NDArray[np.int64]] = []
    total = 0
    while total < n_obs:
        draw = rng.geometric(p, size=est_blocks).astype(np.int64)
        lengths_chunks.append(draw)
        total += int(draw.sum())
    lengths = np.concatenate(lengths_chunks) if len(lengths_chunks) > 1 else lengths_chunks[0]
    csum = np.cumsum(lengths)
    cutoff = int(np.searchsorted(csum, n_obs, side="left"))
    kept = lengths[: cutoff + 1].copy()
    prev_sum = int(csum[cutoff - 1]) if cutoff > 0 else 0
    kept[-1] = n_obs - prev_sum
    starts = np.asarray(rng.integers(0, n_obs, size=int(kept.shape[0])), dtype=np.int64)
    return starts, kept


def stationary_bootstrap_ci(
    values: ArrayLike,
    expected_block_size: float,
    *,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    annualization_factor: float = 1.0,
) -> StationaryBootstrapResult:
    """Politis & Romano (1994) circular stationary block bootstrap for mean and Sharpe.

    Uses exact circular prefix-sum evaluation over geometric-length blocks, giving
    identical draws to explicit index resampling in O(samples * n / block_size) time.
    """
    arr = _as_finite_1d(values)
    n = int(arr.size)
    if expected_block_size < 1.0 or not math.isfinite(expected_block_size):
        raise ValueError("expected_block_size must be finite and >= 1.0")
    if samples <= 0:
        raise ValueError("samples must be positive")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")
    if annualization_factor <= 0.0 or not math.isfinite(annualization_factor):
        raise ValueError("annualization_factor must be positive and finite")

    obs_mean = float(np.mean(arr))
    obs_std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ann_scale = math.sqrt(annualization_factor)
    obs_sharpe = (obs_mean / obs_std) * ann_scale if obs_std > 0.0 else 0.0

    if n == 1:
        return StationaryBootstrapResult(
            mean=obs_mean,
            mean_se=0.0,
            mean_ci_low=obs_mean,
            mean_ci_high=obs_mean,
            p_one_sided=0.5,
            p_two_sided=1.0,
            sharpe=0.0,
            sharpe_se=0.0,
            sharpe_ci_low=0.0,
            sharpe_ci_high=0.0,
            n_obs=1,
            expected_block_size=float(expected_block_size),
            samples=samples,
            confidence=confidence,
        )

    # Circular doubled prefix sums for O(1) sum and sum-of-squares per block.
    doubled = np.concatenate([arr, arr])
    cum_x = np.empty(2 * n + 1, dtype=np.float64)
    cum_x[0] = 0.0
    np.cumsum(doubled, out=cum_x[1:])

    cum_x2 = np.empty(2 * n + 1, dtype=np.float64)
    cum_x2[0] = 0.0
    np.cumsum(doubled * doubled, out=cum_x2[1:])

    total_x = float(cum_x[n])
    total_x2 = float(cum_x2[n])

    rng = np.random.default_rng(seed)
    boot_means = np.empty(samples, dtype=np.float64)
    boot_sharpes = np.empty(samples, dtype=np.float64)

    for b in range(samples):
        starts, lengths = _stationary_bootstrap_blocks(n, expected_block_size, rng)
        wraps = lengths // n
        rem = lengths - wraps * n
        ends = starts + rem
        sum_x = float(np.sum(wraps * total_x + (cum_x[ends] - cum_x[starts])))
        sum_x2 = float(np.sum(wraps * total_x2 + (cum_x2[ends] - cum_x2[starts])))
        mean_b = sum_x / n
        var_b = max((sum_x2 - n * mean_b * mean_b) / (n - 1), 0.0)
        boot_means[b] = mean_b
        boot_sharpes[b] = (mean_b / math.sqrt(var_b)) * ann_scale if var_b > 1e-24 else 0.0

    alpha = 1.0 - confidence
    mean_lo, mean_hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    sh_lo, sh_hi = np.quantile(boot_sharpes, [alpha / 2.0, 1.0 - alpha / 2.0])
    centered_means = boot_means - obs_mean
    p_one = float((1 + int(np.sum(centered_means >= obs_mean))) / (samples + 1))
    p_two = float((1 + int(np.sum(np.abs(centered_means) >= abs(obs_mean)))) / (samples + 1))

    return StationaryBootstrapResult(
        mean=obs_mean,
        mean_se=float(np.std(boot_means, ddof=1)) if samples > 1 else 0.0,
        mean_ci_low=float(mean_lo),
        mean_ci_high=float(mean_hi),
        p_one_sided=p_one,
        p_two_sided=p_two,
        sharpe=obs_sharpe,
        sharpe_se=float(np.std(boot_sharpes, ddof=1)) if samples > 1 else 0.0,
        sharpe_ci_low=float(sh_lo),
        sharpe_ci_high=float(sh_hi),
        n_obs=n,
        expected_block_size=float(expected_block_size),
        samples=samples,
        confidence=confidence,
    )


def paired_date_cluster_ci(
    deltas_by_date: Mapping[str, float] | Sequence[float] | NDArray[np.float64],
    *,
    block_length: int = 1,
    samples: int = 5000,
    confidence: float = 0.95,
    seed: int = 42,
) -> PairedClusterCIResult:
    """Paired calendar-date cluster or circular moving-block bootstrap CI."""
    if isinstance(deltas_by_date, Mapping):
        ordered = [float(deltas_by_date[key]) for key in sorted(deltas_by_date.keys())]
        arr = _as_finite_1d(ordered, name="deltas_by_date")
    else:
        arr = _as_finite_1d(deltas_by_date, name="deltas_by_date")

    n = int(arr.size)
    if block_length <= 0 or block_length > n:
        raise ValueError(f"block_length must satisfy 1 <= block_length <= n_dates ({n}), got {block_length}")
    if samples <= 0:
        raise ValueError("samples must be positive")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")

    obs_mean = float(np.mean(arr))
    if n == 1:
        return PairedClusterCIResult(
            mean=obs_mean,
            se=0.0,
            ci_low=obs_mean,
            ci_high=obs_mean,
            p_one_sided=1.0,
            p_two_sided=1.0,
            n_dates=1,
            block_length=block_length,
            samples=samples,
            confidence=confidence,
        )

    rng = np.random.default_rng(seed)
    if block_length == 1:
        idx = rng.integers(0, n, size=(samples, n))
        boot_means = np.mean(arr[idx], axis=1)
    else:
        n_blocks = int(math.ceil(n / block_length))
        starts = rng.integers(0, n, size=(samples, n_blocks))
        offsets = np.arange(block_length, dtype=np.int64)
        idx = (starts[:, :, None] + offsets[None, None, :]).reshape(samples, -1)[:, :n] % n
        boot_means = np.mean(arr[idx], axis=1)

    alpha = 1.0 - confidence
    ci_lo, ci_hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    centered = boot_means - obs_mean
    p_one = float((1 + int(np.sum(centered >= obs_mean))) / (samples + 1))
    p_two = float((1 + int(np.sum(np.abs(centered) >= abs(obs_mean)))) / (samples + 1))

    return PairedClusterCIResult(
        mean=obs_mean,
        se=float(np.std(boot_means, ddof=1)) if samples > 1 else 0.0,
        ci_low=float(ci_lo),
        ci_high=float(ci_hi),
        p_one_sided=p_one,
        p_two_sided=p_two,
        n_dates=n,
        block_length=block_length,
        samples=samples,
        confidence=confidence,
    )


def expected_max_normal(n_trials: int) -> float:
    """Bailey & Lopez de Prado (2014) False Strategy expected max of M standard normals."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    m = float(n_trials)
    z1 = float(stats.norm.ppf(1.0 - 1.0 / m))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (m * math.e)))
    return (1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_obs: int,
    n_trials: int,
    *,
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
    sharpe_variance_across_trials: float | None = None,
    annualization_factor: float = 1.0,
) -> DeflatedSharpeResult:
    """Exact Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).

    Computes the probability that the observed Sharpe ratio exceeds the expected
    maximum Sharpe ratio from ``n_trials`` independent/correlated strategy trials,
    accounting for sample length ``n_obs`` and return non-normality (skewness and
    excess kurtosis, where Gaussian has skewness=0 and excess_kurtosis=0).

    Note: ``observed_sharpe`` and ``sharpe_variance_across_trials`` are interpreted
    at the scale specified by ``annualization_factor`` (default 1.0 = per-observation
    Sharpe ratio; pass e.g. 365.0 if ``observed_sharpe`` is annualized daily Sharpe).
    """
    if n_obs <= 1:
        raise ValueError("n_obs must be >= 2")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if not all(math.isfinite(x) for x in (observed_sharpe, skewness, excess_kurtosis, annualization_factor)):
        raise ValueError("observed_sharpe, skewness, excess_kurtosis, annualization_factor must be finite")
    if annualization_factor <= 0.0:
        raise ValueError("annualization_factor must be positive")
    if sharpe_variance_across_trials is not None and (
        not math.isfinite(sharpe_variance_across_trials) or sharpe_variance_across_trials < 0.0
    ):
        raise ValueError("sharpe_variance_across_trials must be finite and non-negative")

    ann_sqrt = math.sqrt(annualization_factor)
    sr_obs = float(observed_sharpe) / ann_sqrt

    if n_trials == 1:
        sr_star = 0.0
    else:
        if sharpe_variance_across_trials is not None:
            trial_var = float(sharpe_variance_across_trials) / annualization_factor
        else:
            # Under H0: SR=0, i.i.d. normal trials have sampling variance 1 / (T - 1).
            trial_var = 1.0 / (n_obs - 1.0)
        sr_star = math.sqrt(trial_var) * expected_max_normal(n_trials)

    # Raw kurtosis kappa = excess_kurtosis + 3 => (kappa - 1) / 4 = (excess_kurtosis + 2) / 4.
    non_normality_var = 1.0 - skewness * sr_obs + ((excess_kurtosis + 2.0) / 4.0) * (sr_obs * sr_obs)
    denom = math.sqrt(max(non_normality_var, 1e-12))
    scale = math.sqrt(n_obs - 1.0) / denom

    z_stat = (sr_obs - sr_star) * scale
    dsr = float(stats.norm.cdf(z_stat))
    psr_zero = float(stats.norm.cdf(sr_obs * scale))

    return DeflatedSharpeResult(
        dsr=dsr,
        p_value=1.0 - dsr,
        z_stat=z_stat,
        observed_sharpe=float(observed_sharpe),
        expected_max_sharpe=sr_star * ann_sqrt,
        psr_zero=psr_zero,
        n_obs=n_obs,
        n_trials=n_trials,
        skewness=float(skewness),
        excess_kurtosis=float(excess_kurtosis),
    )


def whites_reality_check(
    benchmark_losses_or_returns: ArrayLike,
    strategy_matrix: ArrayLike,
    expected_block_size: float,
    *,
    samples: int = 2000,
    seed: int = 42,
    higher_is_better: bool = True,
) -> RealityCheckResult:
    """White's (2000) Reality Check for data snooping using Politis-Romano stationary bootstrap.

    Parameters
    ----------
    benchmark_losses_or_returns:
        1D array of shape (T,) representing benchmark returns (if ``higher_is_better=True``)
        or benchmark losses (if ``higher_is_better=False``).
    strategy_matrix:
        2D array of shape (T, M) representing M candidate strategies aligned with the benchmark.
    expected_block_size:
        Expected circular block length >= 1.0 for the stationary bootstrap.
    higher_is_better:
        True for returns/PnL (f = strategy - benchmark); False for losses (f = benchmark - strategy).
    """
    bench = _as_finite_1d(benchmark_losses_or_returns, name="benchmark_losses_or_returns")
    mat = np.asarray(strategy_matrix, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    if mat.ndim != 2:
        raise ValueError(f"strategy_matrix must be 2D (T, M), got shape {mat.shape}")
    if mat.shape[0] != bench.shape[0] or mat.shape[1] == 0:
        raise ValueError(
            f"strategy_matrix shape {mat.shape} incompatible with benchmark length {bench.shape[0]}"
        )
    if not bool(np.isfinite(mat).all()):
        raise ValueError("strategy_matrix must contain only finite values")
    if expected_block_size < 1.0 or not math.isfinite(expected_block_size):
        raise ValueError("expected_block_size must be finite and >= 1.0")
    if samples <= 0:
        raise ValueError("samples must be positive")

    n_obs, n_strats = int(mat.shape[0]), int(mat.shape[1])
    diff = (mat - bench[:, None]) if higher_is_better else (bench[:, None] - mat)
    obs_means = np.mean(diff, axis=0)
    best_idx = int(np.argmax(obs_means))
    best_mean = float(obs_means[best_idx])
    sqrt_n = math.sqrt(n_obs)
    obs_stat = sqrt_n * best_mean

    # Shared circular doubled prefix sums preserve contemporaneous cross-strategy correlation.
    doubled = np.vstack([diff, diff])
    cum_f = np.zeros((2 * n_obs + 1, n_strats), dtype=np.float64)
    np.cumsum(doubled, axis=0, out=cum_f[1:])
    total_f = cum_f[n_obs]

    rng = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(samples):
        starts, lengths = _stationary_bootstrap_blocks(n_obs, expected_block_size, rng)
        wraps = lengths // n_obs
        rem = lengths - wraps * n_obs
        ends = starts + rem
        block_sums = wraps[:, None] * total_f[None, :] + (cum_f[ends] - cum_f[starts])
        boot_means = np.sum(block_sums, axis=0) / n_obs
        boot_stat = float(sqrt_n * np.max(boot_means - obs_means))
        if boot_stat >= obs_stat:
            exceedances += 1

    p_val = float((1 + exceedances) / (samples + 1))
    return RealityCheckResult(
        p_value=p_val,
        test_statistic=obs_stat,
        best_strategy_index=best_idx,
        best_mean_diff=best_mean,
        strategy_means=tuple(float(v) for v in obs_means),
        n_obs=n_obs,
        n_strategies=n_strats,
        expected_block_size=float(expected_block_size),
        samples=samples,
    )


def _validate_p_values(p_values: ArrayLike) -> NDArray[np.float64]:
    arr = _as_finite_1d(p_values, name="p_values")
    if bool(np.any((arr < 0.0) | (arr > 1.0))):
        raise ValueError("p_values must lie in [0, 1]")
    return arr


def benjamini_hochberg(p_values: ArrayLike, q: float = 0.05) -> MultipleTestingResult:
    """Benjamini-Hochberg (1995) step-up FDR procedure with monotone adjusted q-values."""
    if not (0.0 < q <= 1.0):
        raise ValueError("q must lie in (0, 1]")
    p = _validate_p_values(p_values)
    m = int(p.size)
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)

    adjusted_sorted = np.minimum.accumulate((sorted_p * m / ranks)[::-1])[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)

    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted

    passing = np.where(sorted_p <= (ranks / m) * q)[0]
    rejected = np.zeros(m, dtype=np.bool_)
    if passing.size > 0:
        max_k = int(passing[-1])
        rejected[order[: max_k + 1]] = True

    return MultipleTestingResult(
        method="benjamini_hochberg",
        threshold=float(q),
        raw_p_values=tuple(float(v) for v in p),
        adjusted_p_values=tuple(float(v) for v in adjusted),
        rejected=tuple(bool(v) for v in rejected),
        n_rejected=int(np.sum(rejected)),
    )


def bonferroni(p_values: ArrayLike, alpha: float = 0.05) -> MultipleTestingResult:
    """Bonferroni FWER multiple-testing correction."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must lie in (0, 1]")
    p = _validate_p_values(p_values)
    m = int(p.size)
    adjusted = np.clip(p * m, 0.0, 1.0)
    rejected = p <= (alpha / m)
    return MultipleTestingResult(
        method="bonferroni",
        threshold=float(alpha),
        raw_p_values=tuple(float(v) for v in p),
        adjusted_p_values=tuple(float(v) for v in adjusted),
        rejected=tuple(bool(v) for v in rejected),
        n_rejected=int(np.sum(rejected)),
    )


def _roc_auc(y_binary: NDArray[np.bool_], scores: NDArray[np.float64]) -> float:
    """Exact rank-based ROC AUC handling ties via average ranks (Mann-Whitney U)."""
    n_pos = int(np.sum(y_binary))
    n_neg = int(y_binary.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(scores, method="average")
    pos_rank_sum = float(np.sum(ranks[y_binary]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def decompose_log_loss(
    y_true: ArrayLike,
    probs: ArrayLike,
    *,
    eps: float = 1e-15,
) -> LogLossDecomposition:
    """Exact chain-rule decomposition of 3-class log loss into movement + direction.

    Parameters
    ----------
    y_true:
        1D integer array with labels in {-1, 0, +1} (down, flat, up).
    probs:
        2D float array of shape (N, 3) with columns [P(y=-1), P(y=0), P(y=+1)].

    Exact Identity
    --------------
    total_log_loss == movement_binary_log_loss + movement_rate * conditional_direction_log_loss
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 2 or p.shape != (y.shape[0], 3):
        raise ValueError(f"Expected y_true (N,) and probs (N, 3), got {y.shape} and {p.shape}")
    if y.size == 0:
        raise ValueError("y_true and probs cannot be empty")
    if not bool(np.isin(y, (-1, 0, 1)).all()):
        raise ValueError("y_true must contain only labels in {-1, 0, 1}")
    if not bool(np.isfinite(p).all()) or bool(np.any(p < 0.0)):
        raise ValueError("probs must contain finite non-negative probabilities")
    row_sums = np.sum(p, axis=1)
    if bool(np.any(np.abs(row_sums - 1.0) > 1e-3)):
        raise ValueError("each row of probs must sum to 1.0 (within 1e-3)")

    # Clip and renormalize for numerical safety while preserving exact identity.
    p_norm = np.clip(p / row_sums[:, None], eps, 1.0)
    p_norm = p_norm / np.sum(p_norm, axis=1, keepdims=True)

    p_down = p_norm[:, 0]
    p_flat = p_norm[:, 1]
    p_up = p_norm[:, 2]
    p_move = p_down + p_up

    n = int(y.size)
    is_move = y != 0
    n_movers = int(np.sum(is_move))
    move_rate = float(n_movers / n)

    # Exact total 3-class log loss.
    class_idx = (y + 1).astype(np.int64)  # -1 -> 0, 0 -> 1, +1 -> 2
    p_true = p_norm[np.arange(n), class_idx]
    total_ll = float(-np.mean(np.log(p_true)))

    # Binary movement log loss: P(move) = p_down + p_up, P(flat) = p_flat.
    move_ll = float(-np.mean(np.where(is_move, np.log(p_move), np.log(p_flat))))
    move_auc = _roc_auc(is_move, p_move)

    if n_movers > 0:
        q_up = p_up[is_move] / p_move[is_move]
        q_down = p_down[is_move] / p_move[is_move]
        y_up = y[is_move] == 1
        cond_dir_ll = float(-np.mean(np.where(y_up, np.log(q_up), np.log(q_down))))
        cond_dir_auc = _roc_auc(y_up, q_up)

        pi_up_cond = float(np.mean(y_up))
        null_cond_dir_ll = _binary_entropy(pi_up_cond)
    else:
        cond_dir_ll = 0.0
        cond_dir_auc = float("nan")
        null_cond_dir_ll = 0.0

    # Empirical prior baseline losses for reference.
    counts = np.array([np.sum(y == -1), np.sum(y == 0), np.sum(y == 1)], dtype=np.float64) / n
    null_total_ll = float(-np.sum(np.where(counts > 0.0, counts * np.log(np.where(counts > 0.0, counts, 1.0)), 0.0)))
    null_move_ll = _binary_entropy(move_rate)

    return LogLossDecomposition(
        total_log_loss=total_ll,
        movement_binary_log_loss=move_ll,
        movement_rate=move_rate,
        conditional_direction_log_loss=cond_dir_ll,
        movement_auc=move_auc,
        conditional_direction_auc=cond_dir_auc,
        null_total_log_loss=null_total_ll,
        null_movement_log_loss=null_move_ll,
        null_conditional_direction_log_loss=null_cond_dir_ll,
        n_obs=n,
        n_movers=n_movers,
    )


def _binary_entropy(rate: float) -> float:
    if rate <= 0.0 or rate >= 1.0:
        return 0.0
    return float(-(rate * math.log(rate) + (1.0 - rate) * math.log(1.0 - rate)))


def autocorrelation(values: ArrayLike, *, lag: int = 1) -> float:
    """Sample lag-k autocorrelation with finite validation and zero-variance guard.

    Computes sum((x[t] - mean) * (x[t - lag] - mean)) / sum((x - mean)^2).
    Returns 0.0 when len(values) <= lag or variance is zero.
    """
    if lag <= 0:
        raise ValueError("lag must be positive")
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"values must be 1D, got shape {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise ValueError("values must contain only finite values")
    if arr.size <= lag:
        return 0.0
    centered = arr - float(np.mean(arr))
    denominator = float(np.dot(centered, centered))
    if denominator == 0.0:
        return 0.0
    numerator = float(np.dot(centered[lag:], centered[:-lag]))
    return numerator / denominator
