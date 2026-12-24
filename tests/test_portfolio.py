import csv
from pathlib import Path

import pytest

from lob_forge.econometrics import autocorrelation
from lob_forge.portfolio import (
    PortfolioConfig,
    Trade,
    capped_expected_edge_notional,
    evaluate_oos_variance_stability,
    format_variance_stability_report,
    fractional_kelly_notional,
    gated_fractional_kelly_notional,
    simulate_fixed_notional_portfolio,
)


def test_fixed_notional_portfolio_reports_risk_metrics() -> None:
    trades = [
        Trade(0, 1000, 1, 100.0, 101.0, predicted_edge_bps=1.0),
        Trade(500, 1500, -1, 100.0, 99.0, predicted_edge_bps=1.0),
        Trade(2000, 3000, 1, 100.0, 99.0, predicted_edge_bps=1.0),
    ]
    config = PortfolioConfig(
        capital=10_000.0,
        base_notional=1_000.0,
        max_notional=1_000.0,
        taker_fee_bps=0.0,
        initial_margin_rate=0.1,
        max_inventory_notional=3_000.0,
        daily_loss_limit=20.0,
    )

    result = simulate_fixed_notional_portfolio(trades, config)

    assert result.total_net_pnl == 10.0
    assert result.max_concurrency == 2
    assert result.max_leverage == 0.2
    assert result.max_margin_used == 200.0
    assert result.daily_risk[0].trade_count == 3


def test_inventory_limit_rejects_excess_trade() -> None:
    trades = [
        Trade(0, 2000, -1, 100.0, 99.0, predicted_edge_bps=1.0),
        Trade(500, 2500, -1, 100.0, 99.0, predicted_edge_bps=1.0),
    ]
    config = PortfolioConfig(
        capital=10_000.0, base_notional=1_000.0, max_notional=1_000.0, max_inventory_notional=1_500.0
    )

    result = simulate_fixed_notional_portfolio(trades, config)

    assert result.trades[1].rejected
    assert result.trades[1].rejection_reason == "max_inventory_notional"


def test_portfolio_kill_switch_rejects_entries_after_loss_is_realized() -> None:
    trades = [
        Trade(0, 1000, 1, 100.0, 99.0, predicted_edge_bps=1.0),
        Trade(2000, 3000, 1, 100.0, 101.0, predicted_edge_bps=1.0),
    ]
    config = PortfolioConfig(
        capital=10_000.0,
        base_notional=1_000.0,
        max_notional=1_000.0,
        daily_loss_limit=5.0,
    )

    result = simulate_fixed_notional_portfolio(trades, config)

    assert result.kill_switch_triggered
    assert result.trades[1].rejected
    assert result.trades[1].rejection_reason == "kill_switch"


def test_portfolio_does_not_use_future_exit_pnl_for_kill_switch() -> None:
    trades = [
        Trade(0, 100, 1, 100.0, 99.0, predicted_edge_bps=1.0),
        Trade(50, 150, 1, 100.0, 101.0, predicted_edge_bps=1.0),
        Trade(100, 200, 1, 100.0, 101.0, predicted_edge_bps=1.0),
    ]
    config = PortfolioConfig(
        capital=10_000.0,
        base_notional=1_000.0,
        max_notional=1_000.0,
        daily_loss_limit=5.0,
    )

    result = simulate_fixed_notional_portfolio(trades, config)

    assert not result.trades[1].rejected
    assert result.trades[2].rejected
    assert result.trades[2].rejection_reason == "kill_switch"
    assert result.max_concurrency == 2
    assert result.total_net_pnl == 0.0


def test_rolling_kill_switch_uses_exit_order_not_entry_order() -> None:
    trades = [
        Trade(0, 200, 1, 100.0, 102.0, predicted_edge_bps=1.0),
        Trade(10, 100, 1, 100.0, 99.0, predicted_edge_bps=1.0),
        Trade(150, 250, 1, 100.0, 101.0, predicted_edge_bps=1.0),
    ]
    config = PortfolioConfig(
        capital=10_000.0,
        base_notional=1_000.0,
        max_notional=1_000.0,
        rolling_loss_limit=5.0,
        rolling_window=2,
    )

    result = simulate_fixed_notional_portfolio(trades, config)

    assert not result.trades[1].rejected
    assert result.trades[2].rejected
    assert result.trades[2].rejection_reason == "kill_switch"
    assert result.total_net_pnl == 10.0


def test_signed_inventory_is_distinct_from_gross_exposure_and_margin() -> None:
    trades = [
        Trade(0, 1000, 1, 100.0, 101.0, predicted_edge_bps=1.0),
        Trade(100, 1500, -1, 100.0, 99.0, predicted_edge_bps=1.0),
    ]
    config = PortfolioConfig(
        capital=10_000.0,
        base_notional=1_000.0,
        max_notional=1_000.0,
        initial_margin_rate=0.1,
        max_inventory_notional=1_000.0,
    )

    result = simulate_fixed_notional_portfolio(trades, config)

    assert not result.trades[1].rejected
    assert result.trades[0].inventory_notional == 1_000.0
    assert result.trades[1].inventory_notional == 0.0
    assert result.trades[1].margin_used == 200.0
    assert result.max_inventory == 1_000.0
    assert result.max_exposure == 2_000.0
    assert result.max_leverage == 0.2
    assert result.max_margin_used == 200.0


def test_portfolio_rejects_invalid_trade_inputs() -> None:
    config = PortfolioConfig(capital=10_000.0, base_notional=1_000.0, max_notional=1_000.0)
    cases = [
        (Trade(0, 1000, 0, 100.0, 101.0), "trade side"),
        (Trade(1000, 1000, 1, 100.0, 101.0), "exit_time_ms"),
        (Trade(0, 1000, 1, 0.0, 101.0), "trade prices"),
        (Trade(0, 1000, 1, 100.0, 101.0, notional=-1.0), "trade notional"),
    ]

    for trade, message in cases:
        try:
            simulate_fixed_notional_portfolio([trade], config)
        except ValueError as exc:
            assert message in str(exc)
        else:
            raise AssertionError(f"expected invalid trade to fail: {trade}")


def test_sizing_helpers_are_capped() -> None:
    assert capped_expected_edge_notional(0.5, base_notional=1000, max_notional=5000, full_size_edge_bps=1.0) == 500
    assert (
        fractional_kelly_notional(mean_edge=0.01, variance=0.02, capital=10000, fraction=0.25, cap_fraction=0.01) == 100
    )


def test_inventory_penalty_reduces_net_pnl() -> None:
    trades = [Trade(0, 1000, 1, 100.0, 101.0, predicted_edge_bps=1.0)]
    no_penalty = simulate_fixed_notional_portfolio(
        trades,
        PortfolioConfig(capital=10_000.0, base_notional=1_000.0, max_notional=1_000.0),
    )
    penalty = simulate_fixed_notional_portfolio(
        trades,
        PortfolioConfig(
            capital=10_000.0,
            base_notional=1_000.0,
            max_notional=1_000.0,
            inventory_penalty_bps=10.0,
        ),
    )

    assert penalty.total_net_pnl < no_penalty.total_net_pnl


def test_kelly_variance_gate_passes_stable_oos_variance(tmp_path: Path) -> None:
    path = tmp_path / "folds.csv"
    _write_fold_pnl(path, [1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0])

    report = evaluate_oos_variance_stability(
        path,
        column="test_net_pnl",
        min_observations=9,
        window_size=3,
        max_variance_cv=0.01,
        normalization_notional=100.0,
        horizon_steps=1,
    )
    text = format_variance_stability_report(report)
    csv_text = format_variance_stability_report(report, output_format="csv")
    notional = gated_fractional_kelly_notional(
        mean_edge=0.01,
        capital=10_000.0,
        variance_report=report,
        fraction=0.25,
        cap_fraction=0.01,
        mean_horizon_steps=1,
    )

    assert report.passed
    assert abs(report.variance_mean - 0.0001) < 1e-12
    assert "passed=1" in text
    assert csv_text.splitlines()[1].endswith(",1")
    assert notional == 100.0


def test_gated_kelly_returns_zero_for_unstable_variance(tmp_path: Path) -> None:
    path = tmp_path / "folds.csv"
    _write_fold_pnl(path, [1.0, 1.1, 1.2, -10.0, 0.0, 10.0, 1.0, 1.1, 1.2])

    report = evaluate_oos_variance_stability(
        path,
        column="test_net_pnl",
        min_observations=9,
        window_size=3,
        max_variance_cv=0.1,
    )
    notional = gated_fractional_kelly_notional(
        mean_edge=0.01,
        capital=10_000.0,
        variance_report=report,
    )

    assert not report.passed
    assert notional == 0.0


def test_variance_gate_ignores_summary_rows(tmp_path: Path) -> None:
    path = tmp_path / "folds.csv"
    _write_fold_pnl(path, [1.0, 2.0, 3.0, 2.0])
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["fold", "test_net_pnl"])
        writer.writerow({"fold": "summary", "test_net_pnl": 1000.0})

    report = evaluate_oos_variance_stability(
        path,
        column="test_net_pnl",
        min_observations=4,
        window_size=2,
        max_variance_cv=0.5,
    )

    assert report.observations == 4
    assert report.window_variances == (0.5, 0.5)


def _write_fold_pnl(path: Path, values: list[float]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["fold", "test_net_pnl"])
        writer.writeheader()
        for index, value in enumerate(values, start=1):
            writer.writerow({"fold": index, "test_net_pnl": value})


def test_calmar_is_invariant_under_capital_and_position_scaling() -> None:
    ratios = []
    for scale in (1, 10):
        trades = [
            Trade(0, 1000, 1, 100, 99, notional=1000 * scale),
            Trade(86400000, 86401000, 1, 100, 102, notional=1000 * scale),
        ]
        result = simulate_fixed_notional_portfolio(trades, PortfolioConfig(10000 * scale, 1000 * scale, 1000 * scale))
        ratios.append(result.calmar_like)
    assert ratios == [1, 1]


def test_exact_exit_turnover_fees_and_initial_margin() -> None:
    trade = Trade(0, 1000, 1, 100, 200, notional=100)
    result = simulate_fixed_notional_portfolio([trade], PortfolioConfig(1000, 100, 100, taker_fee_bps=100))
    assert result.total_net_pnl == 97
    rejected = simulate_fixed_notional_portfolio([trade], PortfolioConfig(50, 100, 100))
    assert rejected.trades[0].rejection_reason == "insufficient_initial_margin"
    capped = simulate_fixed_notional_portfolio([trade], PortfolioConfig(1000, 50, 50))
    assert capped.trades[0].rejection_reason == "max_notional"


def test_calendar_zero_days_and_daily_stop_resets() -> None:
    day = 86400000
    trades = [
        Trade(0, 1000, 1, 100, 99, notional=100),
        Trade(2000, 3000, 1, 100, 102, notional=100),
        Trade(2 * day, 2 * day + 1000, 1, 100, 102, notional=100),
    ]
    result = simulate_fixed_notional_portfolio(trades, PortfolioConfig(1000, 100, 100, daily_loss_limit=0.5))
    assert result.trades[1].rejected and not result.trades[2].rejected
    assert [row.pnl for row in result.daily_risk] == [-1, 0, 2]
    assert result.daily_risk[1].trade_count == 0


def test_kelly_rejects_unnormalized_and_mismatched_horizon(tmp_path: Path) -> None:
    path = tmp_path / "pnl.csv"
    _write_fold_pnl(path, [1, 2, 3, 1, 2, 3])
    raw = evaluate_oos_variance_stability(path, column="test_net_pnl", min_observations=6, window_size=3)
    assert raw.passed
    assert gated_fractional_kelly_notional(mean_edge=0.01, capital=1000, variance_report=raw, mean_horizon_steps=1) == 0
    normalized = evaluate_oos_variance_stability(
        path, column="test_net_pnl", min_observations=6, window_size=3, normalization_notional=100, horizon_steps=1
    )
    assert (
        gated_fractional_kelly_notional(mean_edge=0.01, capital=1000, variance_report=normalized, mean_horizon_steps=2)
        == 0
    )
    assert (
        gated_fractional_kelly_notional(mean_edge=0.01, capital=1000, variance_report=normalized, mean_horizon_steps=1)
        > 0
    )
    with pytest.raises(ValueError, match="finite"):
        fractional_kelly_notional(mean_edge=float("nan"), variance=1, capital=1000)


def test_mtm_equity_enforces_margin_and_kill_switch_on_unrealized_loss() -> None:
    # Open long 10 units @ 100 ($1000 notional); at t=500 price drops to 90 -> -$100 unrealized loss.
    # Capital=250, initial_margin_rate=1.0 -> realized_equity=250 would wrongly allow $200 gross exposure,
    # whereas MTM equity is 250 - 100 = 150 < 200 -> rejects second entry for insufficient initial margin!
    trades = [
        Trade(0, 1000, 1, 100.0, 95.0, notional=1000.0),
        Trade(500, 1500, 1, 90.0, 95.0, notional=1000.0),
    ]
    margin_result = simulate_fixed_notional_portfolio(
        trades,
        PortfolioConfig(
            capital=250.0,
            base_notional=1000.0,
            max_notional=1000.0,
            initial_margin_rate=0.1,
        ),
    )
    assert not margin_result.trades[0].rejected
    assert margin_result.trades[1].rejected
    assert margin_result.trades[1].rejection_reason == "insufficient_initial_margin"
    assert margin_result.trades[1].mtm_equity_at_entry == pytest.approx(150.0)
    assert margin_result.min_mtm_equity == pytest.approx(150.0)

    # Unrealized loss of -$100 also triggers daily kill_switch (limit=50) BEFORE Trade 0 exits!
    ks_result = simulate_fixed_notional_portfolio(
        trades,
        PortfolioConfig(
            capital=10_000.0,
            base_notional=1000.0,
            max_notional=1000.0,
            initial_margin_rate=0.1,
            daily_loss_limit=50.0,
        ),
    )
    assert ks_result.kill_switch_triggered
    assert ks_result.trades[1].rejected
    assert ks_result.trades[1].rejection_reason == "kill_switch"


def test_mtm_kill_switch_triggers_from_causal_mark_price_series() -> None:
    trades = [
        Trade(0, 2000, 1, 100.0, 100.0, notional=1000.0),
        Trade(1000, 2500, 1, 100.0, 101.0, notional=1000.0),
    ]
    # Mid-trade flash crash to 90 at t=500 triggers daily_loss_limit=50 before t=1000 entry.
    result = simulate_fixed_notional_portfolio(
        trades,
        PortfolioConfig(
            capital=10_000.0,
            base_notional=1000.0,
            max_notional=1000.0,
            daily_loss_limit=50.0,
        ),
        mark_prices=[(500, 90.0), (1000, 100.0)],
    )
    assert result.kill_switch_triggered
    assert result.trades[1].rejected
    assert result.trades[1].rejection_reason == "kill_switch"


def test_quadratic_holding_time_inventory_penalty_never_charges_risk_reducing_trade() -> None:
    # Trade 0 opens +1000 long for 1s; Trade 1 reduces inventory from +1000 to 0 (-1000 short);
    # Trade 2 doubles inventory (+1000 -> +2000) in the comparison run.
    reducing_trades = [
        Trade(0, 2000, 1, 100.0, 100.0, notional=1000.0),
        Trade(500, 1500, -1, 100.0, 100.0, notional=1000.0),
    ]
    cfg = PortfolioConfig(
        capital=10_000.0,
        base_notional=1000.0,
        max_notional=1000.0,
        max_inventory_notional=2000.0,
        inventory_penalty_bps=10.0,
        inventory_penalty_horizon_ms=1000.0,
    )
    red_res = simulate_fixed_notional_portfolio(reducing_trades, cfg)
    assert red_res.trades[0].inventory_penalty > 0.0
    assert red_res.trades[1].inventory_penalty == 0.0
    assert red_res.trades[1].net_pnl == 0.0

    # Quadratic convexity: increasing 0->1000 costs 1x, increasing 1000->2000 costs 3x (for identical 1s hold).
    increasing_trades = [
        Trade(0, 1000, 1, 100.0, 100.0, notional=1000.0),
        Trade(100, 1100, 1, 100.0, 100.0, notional=1000.0),
    ]
    inc_res = simulate_fixed_notional_portfolio(increasing_trades, cfg)
    assert inc_res.trades[1].inventory_penalty == pytest.approx(3.0 * inc_res.trades[0].inventory_penalty)

    # Holding-time scaling: holding 2x longer costs 2x more.
    long_hold = simulate_fixed_notional_portfolio([Trade(0, 2000, 1, 100.0, 100.0, notional=1000.0)], cfg)
    short_hold = simulate_fixed_notional_portfolio([Trade(0, 1000, 1, 100.0, 100.0, notional=1000.0)], cfg)
    assert long_hold.total_inventory_cost == pytest.approx(2.0 * short_hold.total_inventory_cost)


def test_active_day_sharpe_is_invariant_to_multi_week_calendar_gaps() -> None:
    day = 86_400_000
    contiguous = [
        Trade(0 * day, 0 * day + 1000, 1, 100.0, 102.0, notional=1000.0),
        Trade(1 * day, 1 * day + 1000, 1, 100.0, 101.0, notional=1000.0),
        Trade(2 * day, 2 * day + 1000, 1, 100.0, 103.0, notional=1000.0),
        Trade(3 * day, 3 * day + 1000, 1, 100.0, 102.0, notional=1000.0),
    ]
    # Insert a 30-day multi-week gap between Day 1 and Day 32!
    gapped = [
        Trade(0 * day, 0 * day + 1000, 1, 100.0, 102.0, notional=1000.0),
        Trade(1 * day, 1 * day + 1000, 1, 100.0, 101.0, notional=1000.0),
        Trade(32 * day, 32 * day + 1000, 1, 100.0, 103.0, notional=1000.0),
        Trade(33 * day, 33 * day + 1000, 1, 100.0, 102.0, notional=1000.0),
    ]
    cfg = PortfolioConfig(capital=10_000.0, base_notional=1000.0, max_notional=1000.0)
    res_contig = simulate_fixed_notional_portfolio(contiguous, cfg)
    res_gap = simulate_fixed_notional_portfolio(gapped, cfg)

    assert res_contig.active_trading_days == 4
    assert res_gap.active_trading_days == 4
    assert res_gap.calendar_days == 34
    assert res_gap.daily_sharpe == pytest.approx(res_contig.daily_sharpe)
    assert res_gap.active_day_sharpe == pytest.approx(res_contig.active_day_sharpe)
    assert res_gap.calendar_day_sharpe != pytest.approx(res_gap.active_day_sharpe)

    cal_cfg = PortfolioConfig(
        capital=10_000.0, base_notional=1000.0, max_notional=1000.0, sharpe_day_basis="calendar"
    )
    res_cal = simulate_fixed_notional_portfolio(gapped, cal_cfg)
    assert res_cal.daily_sharpe == pytest.approx(res_gap.calendar_day_sharpe)
    assert res_cal.risk_measurement_basis == "mark_to_market_equity_calendar_days"


def test_portfolio_daily_autocorrelation_uses_econometrics_implementation() -> None:
    day = 86_400_000
    trades = [
        Trade(0 * day, 0 * day + 1000, 1, 100.0, 101.0, notional=1000.0),
        Trade(1 * day, 1 * day + 1000, 1, 100.0, 102.0, notional=1000.0),
        Trade(2 * day, 2 * day + 1000, 1, 100.0, 103.0, notional=1000.0),
        Trade(3 * day, 3 * day + 1000, 1, 100.0, 104.0, notional=1000.0),
    ]
    cfg = PortfolioConfig(capital=10_000.0, base_notional=1000.0, max_notional=1000.0)
    res = simulate_fixed_notional_portfolio(trades, cfg)
    daily_returns = [row.return_on_capital for row in res.daily_risk]
    assert res.daily_autocorrelation == pytest.approx(autocorrelation(daily_returns), rel=1e-12)

    empty_res = simulate_fixed_notional_portfolio([], cfg)
    assert empty_res.daily_autocorrelation == 0.0


def test_mtm_equity_includes_entry_costs_of_open_trades() -> None:
    trades = [Trade(0, 10_000, 1, 100.0, 100.0, notional=500.0), Trade(1_000, 9_000, -1, 100.0, 100.0, notional=500.0)]
    config = PortfolioConfig(
        capital=1_000.0, base_notional=500.0, max_notional=500.0, taker_fee_bps=8.0, slippage_bps=2.0
    )

    result = simulate_fixed_notional_portfolio(trades, config, mark_prices=[(500, 100.0)])

    # The first entry already cost 0.50, so 999.50 of equity cannot margin 1,000 of exposure.
    assert result.trades[1].mtm_equity_at_entry == pytest.approx(999.5)
    assert result.trades[1].rejection_reason == "insufficient_initial_margin"
    assert result.total_net_pnl == pytest.approx(-1.0)
    assert result.min_mtm_equity == pytest.approx(999.0)
