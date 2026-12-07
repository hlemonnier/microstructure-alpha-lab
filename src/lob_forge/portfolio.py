from __future__ import annotations

import csv
import heapq
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


@dataclass(frozen=True)
class PortfolioConfig:
    capital: float
    base_notional: float
    max_notional: float
    taker_fee_bps: float = 0.0
    slippage_bps: float = 0.0
    initial_margin_rate: float = 1.0
    inventory_penalty_bps: float = 0.0
    max_inventory_notional: float | None = None
    daily_loss_limit: float | None = None
    rolling_loss_limit: float | None = None
    rolling_window: int = 20
    periods_per_year: float = 365.0
    enforce_margin: bool = True
    inventory_penalty_horizon_ms: float = 1000.0
    sharpe_day_basis: str = "active"


@dataclass(frozen=True)
class Trade:
    entry_time_ms: int
    exit_time_ms: int
    side: int
    entry_price: float
    exit_price: float
    predicted_edge_bps: float = 0.0
    notional: float | None = None


@dataclass(frozen=True)
class SimulatedTrade:
    trade: Trade
    notional: float
    quantity: float
    gross_pnl: float
    net_pnl: float
    return_on_capital: float
    inventory_notional: float  # Signed net inventory immediately after this entry decision.
    margin_used: float  # Initial margin on gross active exposure after this entry decision.
    rejected: bool = False
    rejection_reason: str = ""
    inventory_penalty: float = 0.0
    mtm_equity_at_entry: float = 0.0


@dataclass(frozen=True)
class DailyRisk:
    day: str
    pnl: float
    return_on_capital: float
    trade_count: int
    kill_switch_triggered: bool


@dataclass(frozen=True)
class PortfolioResult:
    trades: list[SimulatedTrade]
    daily_risk: list[DailyRisk]
    total_net_pnl: float
    return_on_capital: float
    max_leverage: float
    max_exposure: float  # Peak gross active notional.
    max_margin_used: float
    max_concurrency: int
    max_inventory: float  # Peak absolute signed net inventory.
    daily_sharpe: float
    daily_autocorrelation: float
    calmar_like: float
    kill_switch_triggered: bool
    risk_measurement_basis: str = "mark_to_market_equity_active_days"
    active_day_sharpe: float = 0.0
    calendar_day_sharpe: float = 0.0
    active_trading_days: int = 0
    calendar_days: int = 0
    total_inventory_cost: float = 0.0
    min_mtm_equity: float = 0.0


@dataclass(frozen=True)
class VarianceStabilityReport:
    path: Path
    column: str
    observations: int
    window_size: int
    window_variances: tuple[float, ...]
    variance_mean: float
    variance_std: float
    variance_cv: float
    min_observations: int
    max_variance_cv: float
    value_unit: str = "unspecified"
    horizon_steps: int | None = None

    @property
    def passed(self) -> bool:
        return (
            self.observations >= self.min_observations
            and len(self.window_variances) >= 2
            and self.variance_mean > 0.0
            and self.variance_cv <= self.max_variance_cv
        )


def simulate_fixed_notional_portfolio(
    trades: list[Trade],
    config: PortfolioConfig,
    *,
    mark_prices: list[tuple[int, float]] | dict[int, float] | None = None,
) -> PortfolioResult:
    if not math.isfinite(config.capital) or config.capital <= 0.0:
        raise ValueError("capital must be positive")
    if (
        not math.isfinite(config.base_notional)
        or not math.isfinite(config.max_notional)
        or config.base_notional <= 0.0
        or config.max_notional <= 0.0
    ):
        raise ValueError("notional limits must be positive")
    if not math.isfinite(config.initial_margin_rate) or config.initial_margin_rate < 0.0:
        raise ValueError("initial_margin_rate must be non-negative")
    if not math.isfinite(config.inventory_penalty_bps) or config.inventory_penalty_bps < 0.0:
        raise ValueError("inventory_penalty_bps must be non-negative")
    if not math.isfinite(config.inventory_penalty_horizon_ms) or config.inventory_penalty_horizon_ms <= 0.0:
        raise ValueError("inventory_penalty_horizon_ms must be positive and finite")
    if (
        not math.isfinite(config.taker_fee_bps)
        or not math.isfinite(config.slippage_bps)
        or config.taker_fee_bps < 0.0
        or config.slippage_bps < 0.0
    ):
        raise ValueError("fees and slippage must be non-negative")
    if config.max_inventory_notional is not None and (
        not math.isfinite(config.max_inventory_notional) or config.max_inventory_notional < 0.0
    ):
        raise ValueError("max_inventory_notional must be non-negative")
    if config.daily_loss_limit is not None and not math.isfinite(config.daily_loss_limit):
        raise ValueError("daily_loss_limit must be finite")
    if config.rolling_loss_limit is not None and not math.isfinite(config.rolling_loss_limit):
        raise ValueError("rolling_loss_limit must be finite")
    if config.rolling_window <= 0:
        raise ValueError("rolling_window must be positive")
    if not math.isfinite(config.periods_per_year) or config.periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive and finite")
    if config.sharpe_day_basis not in {"active", "calendar"}:
        raise ValueError("sharpe_day_basis must be 'active' or 'calendar'")
    for trade in trades:
        _validate_trade(trade)

    ordered_marks: list[tuple[int, float]] = []
    if mark_prices is not None:
        raw_marks = list(mark_prices.items()) if isinstance(mark_prices, dict) else list(mark_prices)
        for _ts, price in raw_marks:
            if not math.isfinite(price) or price <= 0.0:
                raise ValueError("mark prices must be positive and finite")
        ordered_marks = sorted(raw_marks, key=lambda item: item[0])

    simulated: list[SimulatedTrade] = []
    active: list[tuple[int, int, SimulatedTrade]] = []
    kill_switch = False
    rolling_halt = False
    realized_equity = config.capital
    min_mtm_equity = config.capital
    rolling_pnl: list[float] = []
    daily_pnl: dict[str, float] = {}
    daily_counts: dict[str, int] = {}
    daily_kill_days: set[str] = set()
    current_inventory = 0.0
    current_exposure = 0.0
    max_inventory = 0.0
    max_exposure = 0.0
    total_inventory_cost = 0.0
    mark_index = 0
    latest_external_mark: float | None = None

    def update_peaks() -> None:
        nonlocal max_inventory, max_exposure
        max_inventory = max(max_inventory, abs(current_inventory))
        max_exposure = max(max_exposure, current_exposure)

    def unrealized_at(mark_price: float) -> float:
        return sum(
            item.trade.side * item.quantity * (mark_price - item.trade.entry_price)
            for _, _, item in active
        )

    def check_mtm_risk(timestamp_ms: int, mark_price: float) -> float:
        nonlocal kill_switch, rolling_halt, min_mtm_equity
        unrealized = unrealized_at(mark_price)
        mtm_equity = realized_equity + unrealized
        min_mtm_equity = min(min_mtm_equity, mtm_equity)
        day = _day(timestamp_ms)
        if config.daily_loss_limit is not None and daily_pnl.get(day, 0.0) + unrealized <= -abs(config.daily_loss_limit):
            daily_kill_days.add(day)
            kill_switch = True
        if config.rolling_loss_limit is not None and sum(rolling_pnl) + unrealized <= -abs(config.rolling_loss_limit):
            kill_switch = True
            rolling_halt = True
        return mtm_equity

    def realize(item: SimulatedTrade) -> None:
        nonlocal current_inventory, current_exposure, kill_switch, rolling_halt, realized_equity, min_mtm_equity
        current_inventory -= item.trade.side * item.notional
        current_exposure = max(0.0, current_exposure - item.notional)
        if abs(current_inventory) <= 1e-12 * max(1.0, current_exposure):
            current_inventory = 0.0
        update_peaks()

        day = _day(item.trade.exit_time_ms)
        daily_pnl[day] = daily_pnl.get(day, 0.0) + item.net_pnl
        realized_equity += item.net_pnl
        min_mtm_equity = min(min_mtm_equity, realized_equity + unrealized_at(item.trade.exit_price))
        daily_counts[day] = daily_counts.get(day, 0) + 1
        rolling_pnl.append(item.net_pnl)
        if len(rolling_pnl) > config.rolling_window:
            rolling_pnl.pop(0)
        if config.daily_loss_limit is not None and daily_pnl[day] <= -abs(config.daily_loss_limit):
            daily_kill_days.add(day)
            kill_switch = True
        if config.rolling_loss_limit is not None and sum(rolling_pnl) <= -abs(config.rolling_loss_limit):
            kill_switch = True
            rolling_halt = True

    def realize_through(timestamp_ms: int) -> None:
        while active and active[0][0] <= timestamp_ms:
            _, _, item = heapq.heappop(active)
            realize(item)

    def advance_marks_through(timestamp_ms: int) -> None:
        nonlocal mark_index, latest_external_mark
        while mark_index < len(ordered_marks) and ordered_marks[mark_index][0] <= timestamp_ms:
            mark_ts, mark_price = ordered_marks[mark_index]
            mark_index += 1
            realize_through(mark_ts)
            latest_external_mark = mark_price
            if active:
                check_mtm_risk(mark_ts, mark_price)

    ref_inventory_notional = (
        config.max_inventory_notional
        if config.max_inventory_notional is not None and config.max_inventory_notional > 0.0
        else config.max_notional
    )

    for sequence, trade in enumerate(sorted(trades, key=lambda item: item.entry_time_ms)):
        # Advance causal mark observations and realize exits at or before entry_time_ms.
        advance_marks_through(trade.entry_time_ms)
        realize_through(trade.entry_time_ms)
        current_mark = latest_external_mark if latest_external_mark is not None else trade.entry_price
        mtm_equity = check_mtm_risk(trade.entry_time_ms, current_mark)

        if rolling_halt or _day(trade.entry_time_ms) in daily_kill_days:
            simulated.append(
                SimulatedTrade(
                    trade=trade,
                    notional=0.0,
                    quantity=0.0,
                    gross_pnl=0.0,
                    net_pnl=0.0,
                    return_on_capital=0.0,
                    inventory_notional=current_inventory,
                    margin_used=current_exposure * config.initial_margin_rate,
                    rejected=True,
                    rejection_reason="kill_switch",
                    mtm_equity_at_entry=mtm_equity,
                )
            )
            continue
        notional = (
            trade.notional
            if trade.notional is not None
            else capped_expected_edge_notional(
                trade.predicted_edge_bps,
                base_notional=config.base_notional,
                max_notional=config.max_notional,
            )
        )
        proposed_inventory = current_inventory + trade.side * notional
        proposed_exposure = current_exposure + notional
        rejection = ""
        if notional > config.max_notional:
            rejection = "max_notional"
        elif config.enforce_margin and (
            mtm_equity <= 0.0 or proposed_exposure * config.initial_margin_rate > mtm_equity
        ):
            rejection = "insufficient_initial_margin"
        if rejection:
            simulated.append(
                SimulatedTrade(
                    trade=trade,
                    notional=0.0,
                    quantity=0.0,
                    gross_pnl=0.0,
                    net_pnl=0.0,
                    return_on_capital=0.0,
                    inventory_notional=current_inventory,
                    margin_used=current_exposure * config.initial_margin_rate,
                    rejected=True,
                    rejection_reason=rejection,
                    mtm_equity_at_entry=mtm_equity,
                )
            )
            continue
        if config.max_inventory_notional is not None and abs(proposed_inventory) > config.max_inventory_notional:
            simulated.append(
                SimulatedTrade(
                    trade=trade,
                    notional=0.0,
                    quantity=0.0,
                    gross_pnl=0.0,
                    net_pnl=0.0,
                    return_on_capital=0.0,
                    inventory_notional=current_inventory,
                    margin_used=current_exposure * config.initial_margin_rate,
                    rejected=True,
                    rejection_reason="max_inventory_notional",
                    mtm_equity_at_entry=mtm_equity,
                )
            )
            continue

        quantity = notional / trade.entry_price
        gross_return = trade.side * (trade.exit_price - trade.entry_price) / trade.entry_price
        gross_pnl = gross_return * notional
        cost = (
            quantity * (trade.entry_price + trade.exit_price) * (config.taker_fee_bps + config.slippage_bps) / 10000.0
        )
        # Quadratic holding-time inventory risk charge: penalizes only net
        # increases in squared inventory, never charging inventory-reducing trades.
        delta_sq = max(0.0, proposed_inventory * proposed_inventory - current_inventory * current_inventory)
        holding_scale = (trade.exit_time_ms - trade.entry_time_ms) / config.inventory_penalty_horizon_ms
        inventory_penalty = (
            (delta_sq / ref_inventory_notional) * (config.inventory_penalty_bps / 10000.0) * holding_scale
        )
        total_inventory_cost += inventory_penalty
        net_pnl = gross_pnl - cost - inventory_penalty

        item = SimulatedTrade(
            trade=trade,
            notional=notional,
            quantity=quantity,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            return_on_capital=net_pnl / config.capital,
            inventory_notional=proposed_inventory,
            margin_used=proposed_exposure * config.initial_margin_rate,
            inventory_penalty=inventory_penalty,
            mtm_equity_at_entry=mtm_equity,
        )
        simulated.append(item)
        current_inventory = proposed_inventory
        current_exposure = proposed_exposure
        update_peaks()
        heapq.heappush(active, (trade.exit_time_ms, sequence, item))

    while mark_index < len(ordered_marks):
        mark_ts, mark_price = ordered_marks[mark_index]
        mark_index += 1
        realize_through(mark_ts)
        if active:
            check_mtm_risk(mark_ts, mark_price)

    while active:
        _, _, item = heapq.heappop(active)
        realize(item)

    if trades:
        first_day = datetime.fromtimestamp(min(trade.entry_time_ms for trade in trades) / 1000, tz=timezone.utc).date()
        last_day = datetime.fromtimestamp(max(trade.exit_time_ms for trade in trades) / 1000, tz=timezone.utc).date()
        for offset in range((last_day - first_day).days + 1):
            day = str(first_day + timedelta(days=offset))
            daily_pnl.setdefault(day, 0.0)
            daily_counts.setdefault(day, 0)
    daily_risk = [
        DailyRisk(
            day=day,
            pnl=pnl,
            return_on_capital=pnl / config.capital,
            trade_count=daily_counts[day],
            kill_switch_triggered=day in daily_kill_days,
        )
        for day, pnl in sorted(daily_pnl.items())
    ]
    calendar_returns = [item.return_on_capital for item in daily_risk]
    active_returns = [item.return_on_capital for item in daily_risk if item.trade_count > 0]
    active_day_sharpe = _sharpe(active_returns, periods_per_year=config.periods_per_year)
    calendar_day_sharpe = _sharpe(calendar_returns, periods_per_year=config.periods_per_year)
    selected_returns = active_returns if config.sharpe_day_basis == "active" else calendar_returns
    selected_sharpe = active_day_sharpe if config.sharpe_day_basis == "active" else calendar_day_sharpe
    basis_label = (
        "mark_to_market_equity_active_days"
        if config.sharpe_day_basis == "active"
        else "mark_to_market_equity_calendar_days"
    )

    total_net = sum(item.net_pnl for item in simulated)
    max_margin_used = max((item.margin_used for item in simulated), default=0.0)
    max_concurrency = _max_concurrency([item.trade for item in simulated if not item.rejected])
    max_drawdown = _max_drawdown([item.pnl for item in daily_risk])
    return PortfolioResult(
        trades=simulated,
        daily_risk=daily_risk,
        total_net_pnl=total_net,
        return_on_capital=total_net / config.capital,
        max_leverage=max_exposure / config.capital,
        max_exposure=max_exposure,
        max_margin_used=max_margin_used,
        max_concurrency=max_concurrency,
        max_inventory=max_inventory,
        daily_sharpe=selected_sharpe,
        daily_autocorrelation=_autocorrelation(selected_returns),
        calmar_like=total_net / abs(max_drawdown) if max_drawdown else 0.0,
        kill_switch_triggered=kill_switch,
        risk_measurement_basis=basis_label,
        active_day_sharpe=active_day_sharpe,
        calendar_day_sharpe=calendar_day_sharpe,
        active_trading_days=len(active_returns),
        calendar_days=len(calendar_returns),
        total_inventory_cost=total_inventory_cost,
        min_mtm_equity=min_mtm_equity,
    )


def capped_expected_edge_notional(
    edge_bps: float,
    *,
    base_notional: float,
    max_notional: float,
    full_size_edge_bps: float = 1.0,
) -> float:
    if base_notional <= 0.0 or max_notional <= 0.0:
        raise ValueError("notional limits must be positive")
    if full_size_edge_bps <= 0.0:
        raise ValueError("full_size_edge_bps must be positive")
    scale = max(0.0, min(1.0, abs(edge_bps) / full_size_edge_bps))
    return min(max_notional, base_notional * scale)


def fractional_kelly_notional(
    *,
    mean_edge: float,
    variance: float,
    capital: float,
    fraction: float = 0.25,
    cap_fraction: float = 0.02,
) -> float:
    if not all(math.isfinite(value) for value in (mean_edge, variance, capital, fraction, cap_fraction)):
        raise ValueError("Kelly inputs must be finite decimal-return moments and capital")
    if variance <= 0.0 or capital <= 0.0:
        return 0.0
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")
    if cap_fraction < 0.0:
        raise ValueError("cap_fraction must be non-negative")
    kelly_fraction = max(0.0, mean_edge / variance) * fraction
    return min(capital * cap_fraction, capital * kelly_fraction)


def gated_fractional_kelly_notional(
    *,
    mean_edge: float,
    capital: float,
    variance_report: VarianceStabilityReport,
    fraction: float = 0.25,
    cap_fraction: float = 0.02,
    mean_horizon_steps: int | None = None,
) -> float:
    if (
        not variance_report.passed
        or variance_report.value_unit != "decimal_return"
        or (mean_horizon_steps is None or variance_report.horizon_steps != mean_horizon_steps)
    ):
        return 0.0
    return fractional_kelly_notional(
        mean_edge=mean_edge,
        variance=variance_report.variance_mean,
        capital=capital,
        fraction=fraction,
        cap_fraction=cap_fraction,
    )


def evaluate_oos_variance_stability(
    path: Path | str,
    *,
    column: str = "validation_net_pnl",
    min_observations: int = 20,
    window_size: int = 5,
    max_variance_cv: float = 0.5,
    value_unit: str = "pnl",
    normalization_notional: float | None = None,
    horizon_steps: int | None = None,
) -> VarianceStabilityReport:
    if min_observations <= 1:
        raise ValueError("min_observations must be greater than 1")
    if window_size <= 1:
        raise ValueError("window_size must be greater than 1")
    if max_variance_cv < 0.0:
        raise ValueError("max_variance_cv must be non-negative")
    path = Path(path)
    values = _read_numeric_column(path, column)
    if value_unit not in {"pnl", "decimal_return"}:
        raise ValueError("value_unit must be pnl or decimal_return")
    if horizon_steps is not None and horizon_steps <= 0:
        raise ValueError("horizon_steps must be positive")
    if normalization_notional is not None:
        if value_unit != "pnl" or not math.isfinite(normalization_notional) or normalization_notional <= 0:
            raise ValueError("normalization_notional must be positive and applies only to pnl values")
        values = [value / normalization_notional for value in values]
        value_unit = "decimal_return"
    windows = [
        values[index : index + window_size]
        for index in range(0, len(values), window_size)
        if len(values[index : index + window_size]) == window_size
    ]
    window_variances = tuple(_sample_variance(window) for window in windows)
    variance_mean = sum(window_variances) / len(window_variances) if window_variances else 0.0
    variance_std = _sample_std(window_variances)
    variance_cv = variance_std / variance_mean if variance_mean > 0.0 else math.inf
    return VarianceStabilityReport(
        path=path,
        column=column,
        observations=len(values),
        window_size=window_size,
        window_variances=window_variances,
        variance_mean=variance_mean,
        variance_std=variance_std,
        variance_cv=variance_cv,
        min_observations=min_observations,
        max_variance_cv=max_variance_cv,
        value_unit=value_unit,
        horizon_steps=horizon_steps,
    )


def format_variance_stability_report(report: VarianceStabilityReport, *, output_format: str = "text") -> str:
    if output_format == "csv":
        fields = [
            "path",
            "column",
            "observations",
            "window_size",
            "window_count",
            "variance_mean",
            "variance_std",
            "variance_cv",
            "min_observations",
            "max_variance_cv",
            "value_unit",
            "horizon_steps",
            "passed",
        ]
        values = [
            str(report.path),
            report.column,
            str(report.observations),
            str(report.window_size),
            str(len(report.window_variances)),
            f"{report.variance_mean:.12g}",
            f"{report.variance_std:.12g}",
            f"{report.variance_cv:.12g}",
            str(report.min_observations),
            f"{report.max_variance_cv:.12g}",
            report.value_unit,
            str(report.horizon_steps) if report.horizon_steps is not None else "",
            str(int(report.passed)),
        ]
        return ",".join(fields) + "\n" + ",".join(values)
    if output_format != "text":
        raise ValueError("output_format must be text or csv")
    return "\n".join(
        [
            f"path={report.path}",
            f"column={report.column}",
            f"observations={report.observations}",
            f"window_size={report.window_size}",
            f"window_count={len(report.window_variances)}",
            f"variance_mean={report.variance_mean:.12g}",
            f"variance_std={report.variance_std:.12g}",
            f"variance_cv={report.variance_cv:.12g}",
            f"min_observations={report.min_observations}",
            f"max_variance_cv={report.max_variance_cv:.12g}",
            f"value_unit={report.value_unit}",
            f"horizon_steps={report.horizon_steps}",
            f"passed={int(report.passed)}",
        ]
    )


def _validate_trade(trade: Trade) -> None:
    if trade.side not in {-1, 1}:
        raise ValueError("trade side must be -1 or 1")
    if trade.exit_time_ms <= trade.entry_time_ms:
        raise ValueError("trade exit_time_ms must be greater than entry_time_ms")
    if (
        not math.isfinite(trade.entry_price)
        or not math.isfinite(trade.exit_price)
        or trade.entry_price <= 0.0
        or trade.exit_price <= 0.0
    ):
        raise ValueError("trade prices must be positive and finite")
    if not math.isfinite(trade.predicted_edge_bps):
        raise ValueError("trade predicted_edge_bps must be finite")
    if trade.notional is not None and (not math.isfinite(trade.notional) or trade.notional < 0.0):
        raise ValueError("trade notional must be non-negative and finite")


def _day(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc).date().isoformat()


def _max_concurrency(trades: list[Trade]) -> int:
    events: list[tuple[int, int]] = []
    for trade in trades:
        events.append((trade.entry_time_ms, 1))
        events.append((trade.exit_time_ms, -1))
    active = 0
    maximum = 0
    for _, delta in sorted(events):
        active += delta
        maximum = max(maximum, active)
    return maximum


def _sharpe(values: list[float], *, periods_per_year: float = 365.0) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    std = math.sqrt(max(0.0, variance))
    return mean / std * math.sqrt(periods_per_year) if std else 0.0


def _autocorrelation(values: list[float], *, lag: int = 1) -> float:
    if lag <= 0 or len(values) <= lag:
        return 0.0
    mean = sum(values) / len(values)
    denominator = sum((value - mean) ** 2 for value in values)
    if denominator == 0.0:
        return 0.0
    numerator = sum((values[index] - mean) * (values[index - lag] - mean) for index in range(lag, len(values)))
    return numerator / denominator


def _max_drawdown(values: list[float]) -> float:
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for value in values:
        equity += value
        peak = max(peak, equity)
        max_dd = min(max_dd, equity - peak)
    return max_dd


def _read_numeric_column(path: Path, column: str) -> list[float]:
    values: list[float] = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or column not in reader.fieldnames:
            raise ValueError(f"column {column!r} not found in {path}")
        for row in reader:
            if "fold" in row and not _is_numeric(row.get("fold", "")):
                continue
            raw = row.get(column, "")
            if raw in {"", None}:
                continue
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError("variance observations must be finite")
            values.append(value)
    if not values:
        raise ValueError(f"column {column!r} has no numeric values in {path}")
    return values


def _is_numeric(value: str | None) -> bool:
    if value is None or value == "":
        return False
    try:
        float(value)
    except ValueError:
        return False
    return True


def _sample_variance(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / (len(values) - 1)


def _sample_std(values: tuple[float, ...]) -> float:
    if len(values) < 2:
        return 0.0
    return math.sqrt(max(0.0, _sample_variance(list(values))))
