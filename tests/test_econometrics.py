import math

import numpy as np
import pytest
from scipy import stats

from lob_forge.econometrics import (
    autocorrelation,
    benjamini_hochberg,
    bonferroni,
    decompose_log_loss,
    deflated_sharpe_ratio,
    newey_west_hac,
    paired_date_cluster_ci,
    stationary_bootstrap_ci,
    whites_reality_check,
)


def test_newey_west_hac_exact_hand_formula_and_autocorrelation_inflation() -> None:
    x = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    # Zero lags matches sqrt(var_mle / n).
    res0 = newey_west_hac(x, lags=0)
    assert res0.mean == pytest.approx(5.0)
    expected_se0 = math.sqrt(float(np.mean((x - 5.0) ** 2)) / 5.0)
    assert res0.se == pytest.approx(expected_se0, rel=1e-12)
    assert res0.t_stat == pytest.approx(5.0 / expected_se0, rel=1e-12)

    # Hand-computed lag=1 Bartlett weight = 0.5.
    u = x - 5.0
    g0 = float(np.dot(u, u) / 5.0)
    g1 = float(np.dot(u[1:], u[:-1]) / 5.0)
    lrv1 = g0 + 2.0 * 0.5 * g1
    res1 = newey_west_hac(x, lags=1)
    assert res1.long_run_variance == pytest.approx(lrv1, rel=1e-12)
    assert res1.se == pytest.approx(math.sqrt(lrv1 / 5.0), rel=1e-12)

    # Positively autocorrelated AR(1) series must have much larger HAC SE than naive i.i.d. SE.
    rng = np.random.default_rng(123)
    n = 2_000
    ar = np.empty(n)
    ar[0] = rng.normal()
    for t in range(1, n):
        ar[t] = 0.8 * ar[t - 1] + rng.normal()
    hac = newey_west_hac(ar)
    naive_se = float(np.std(ar, ddof=1) / math.sqrt(n))
    assert hac.lags == math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))
    assert hac.se > 2.0 * naive_se


def test_stationary_bootstrap_ci_reproducibility_and_dependence_widening() -> None:
    rng = np.random.default_rng(7)
    n = 1_000
    ar = np.empty(n)
    ar[0] = rng.normal()
    for t in range(1, n):
        ar[t] = 0.75 * ar[t - 1] + rng.normal()
    ar += 0.35

    r1 = stationary_bootstrap_ci(ar, expected_block_size=20.0, samples=500, seed=99)
    r2 = stationary_bootstrap_ci(ar, expected_block_size=20.0, samples=500, seed=99)
    r_iid = stationary_bootstrap_ci(ar, expected_block_size=1.0, samples=500, seed=99)

    assert r1 == r2
    assert r1.mean_ci_low < r1.mean < r1.mean_ci_high
    assert r1.sharpe_ci_low < r1.sharpe < r1.sharpe_ci_high
    # Block bootstrap SE must be substantially wider than i.i.d. bootstrap SE on AR(1).
    assert r1.mean_se > 1.5 * r_iid.mean_se


def test_paired_date_cluster_ci_detects_positive_and_null_deltas() -> None:
    pos = {f"2024-03-{d:02d}": 1.5 + 0.1 * (d % 3) for d in range(1, 15)}
    res_pos = paired_date_cluster_ci(pos, block_length=2, samples=2000, seed=11)
    assert res_pos.n_dates == 14
    assert res_pos.ci_low > 0.0
    assert res_pos.p_one_sided < 0.01

    null_deltas = [(-1.0) ** i for i in range(14)]
    res_null = paired_date_cluster_ci(null_deltas, block_length=1, samples=2000, seed=11)
    assert res_null.ci_low <= 0.0 <= res_null.ci_high
    assert res_null.p_two_sided > 0.2


def test_deflated_sharpe_ratio_matches_bailey_lopez_de_prado_2014() -> None:
    # Single trial Gaussian exact formula: Phi(SR * sqrt(T - 1) / sqrt(1 + 0.5 * SR^2)).
    sr = 0.12
    n_obs = 500
    r1 = deflated_sharpe_ratio(sr, n_obs=n_obs, n_trials=1, skewness=0.0, excess_kurtosis=0.0)
    expected_z = sr * math.sqrt(n_obs - 1) / math.sqrt(1.0 + 0.5 * sr * sr)
    assert r1.expected_max_sharpe == pytest.approx(0.0)
    assert r1.z_stat == pytest.approx(expected_z, rel=1e-12)
    assert r1.dsr == pytest.approx(float(stats.norm.cdf(expected_z)), rel=1e-12)
    assert r1.dsr == pytest.approx(r1.psr_zero, rel=1e-12)

    # More trials monotonically increases expected_max_sharpe and lowers DSR.
    r10 = deflated_sharpe_ratio(sr, n_obs=n_obs, n_trials=10)
    r100 = deflated_sharpe_ratio(sr, n_obs=n_obs, n_trials=100)
    assert 0.0 < r10.expected_max_sharpe < r100.expected_max_sharpe
    assert r1.dsr > r10.dsr > r100.dsr

    # Negative skewness & heavy tails reduce DSR for positive Sharpe.
    r_nonnorm = deflated_sharpe_ratio(sr, n_obs=n_obs, n_trials=10, skewness=-2.0, excess_kurtosis=6.0)
    assert r_nonnorm.dsr < r10.dsr

    # Annualization scaling invariance.
    ann = 365.0
    r_ann = deflated_sharpe_ratio(sr * math.sqrt(ann), n_obs=n_obs, n_trials=10, annualization_factor=ann)
    assert r_ann.dsr == pytest.approx(r10.dsr, rel=1e-12)
    assert r_ann.expected_max_sharpe == pytest.approx(r10.expected_max_sharpe * math.sqrt(ann), rel=1e-12)


def test_whites_reality_check_controls_snooping_and_detects_true_alpha() -> None:
    rng = np.random.default_rng(42)
    t_len = 600
    bench = np.zeros(t_len)

    # Pure noise across 20 strategies -> Reality Check should NOT falsely reject at 5%.
    noise_strats = rng.normal(0.0, 1.0, size=(t_len, 20))
    rc_null = whites_reality_check(bench, noise_strats, expected_block_size=10.0, samples=600, seed=17)
    assert rc_null.n_strategies == 20
    assert rc_null.p_value > 0.05

    # One genuinely strong strategy (index 7) among 20 -> Reality Check detects it cleanly.
    alpha_strats = noise_strats.copy()
    alpha_strats[:, 7] += 0.35
    rc_sig = whites_reality_check(bench, alpha_strats, expected_block_size=10.0, samples=600, seed=17)
    assert rc_sig.best_strategy_index == 7
    assert rc_sig.p_value < 0.01

    # Loss mode (higher_is_better=False): lower loss beats benchmark.
    losses = np.ones((t_len, 5)) * 1.0 + rng.normal(0.0, 0.1, size=(t_len, 5))
    losses[:, 2] -= 0.25
    rc_loss = whites_reality_check(np.ones(t_len), losses, expected_block_size=5.0, samples=400, seed=3, higher_is_better=False)
    assert rc_loss.best_strategy_index == 2
    assert rc_loss.p_value < 0.01


def test_benjamini_hochberg_and_bonferroni() -> None:
    pvals = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.50]
    bh = benjamini_hochberg(pvals, q=0.05)
    # Ranks 1..5 have p <= k/7 * 0.05? Wait: 5/7*0.05 = 0.0357 < 0.042; 2/7*0.05 = 0.01428 >= 0.008!
    # Check 3/7*0.05 = 0.0214 < 0.039 -> so exactly first 2 rejected!
    assert bh.rejected == (True, True, False, False, False, False, False)
    assert bh.n_rejected == 2
    assert bh.adjusted_p_values[0] == pytest.approx(0.007)
    assert bh.adjusted_p_values[1] == pytest.approx(0.028)

    bonf = bonferroni(pvals, alpha=0.05)
    # Threshold 0.05 / 7 = 0.00714 -> only index 0 (0.001) rejected.
    assert bonf.rejected == (True, False, False, False, False, False, False)
    assert bonf.n_rejected == 1
    assert bonf.adjusted_p_values[0] == pytest.approx(0.007)
    assert bonf.adjusted_p_values[-1] == pytest.approx(1.0)


def test_decompose_log_loss_exact_identity_and_volatility_vs_direction_separation() -> None:
    rng = np.random.default_rng(5)
    n = 1_000
    y = rng.choice([-1, 0, 1], size=n, p=[0.2, 0.6, 0.2])
    raw = rng.dirichlet([1.0, 2.0, 1.0], size=n)

    dec = decompose_log_loss(y, raw)
    reconstructed = dec.movement_binary_log_loss + dec.movement_rate * dec.conditional_direction_log_loss
    assert dec.total_log_loss == pytest.approx(reconstructed, abs=1e-12)
    assert dec.n_obs == n
    assert dec.n_movers == int(np.sum(y != 0))

    # Pure volatility oracle: predicts movement with high confidence, but 50/50 on up vs down!
    vol_oracle = np.where(
        (y != 0)[:, None],
        np.array([[0.45, 0.10, 0.45]]),
        np.array([[0.05, 0.90, 0.05]]),
    )
    dec_vol = decompose_log_loss(y, vol_oracle)
    assert dec_vol.movement_auc == pytest.approx(1.0)
    assert dec_vol.conditional_direction_auc == pytest.approx(0.5)
    assert dec_vol.total_log_loss == pytest.approx(
        dec_vol.movement_binary_log_loss + dec_vol.movement_rate * dec_vol.conditional_direction_log_loss,
        abs=1e-12,
    )


def test_autocorrelation_exact_formula_edge_cases_and_validation() -> None:
    # Exact hand-computed values on [1, 2, 3, 4]: mean=2.5, centered=[-1.5, -0.5, 0.5, 1.5], denom=5.0.
    vals = [1.0, 2.0, 3.0, 4.0]
    assert autocorrelation(vals, lag=1) == pytest.approx(1.25 / 5.0, rel=1e-12)
    assert autocorrelation(np.asarray(vals), lag=2) == pytest.approx(-1.5 / 5.0, rel=1e-12)

    # Alternating series has strongly negative lag-1 autocorrelation.
    alt = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    assert autocorrelation(alt, lag=1) == pytest.approx(-5.0 / 6.0, rel=1e-12)

    # Short series (len <= lag) and zero-variance series return 0.0.
    assert autocorrelation([], lag=1) == 0.0
    assert autocorrelation([42.0], lag=1) == 0.0
    assert autocorrelation([1.0, 2.0], lag=2) == 0.0
    assert autocorrelation([5.0, 5.0, 5.0, 5.0], lag=1) == 0.0

    # Validation errors.
    with pytest.raises(ValueError, match="lag must be positive"):
        autocorrelation(vals, lag=0)
    with pytest.raises(ValueError, match="lag must be positive"):
        autocorrelation(vals, lag=-2)
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            autocorrelation([1.0, bad], lag=1)
        with pytest.raises(ValueError, match="finite"):
            autocorrelation([bad], lag=1)
