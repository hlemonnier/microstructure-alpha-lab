"""Study G: buy the SOLUSDT perpetual after a sharp fall and sell 15 minutes later.

The rule needs only one-minute bars, which Binance Vision still publishes. Study F's bookTicker archives end on
2024-03-30.

Plan, fixed on 2026-12-24 before any later archive was downloaded for this study:
  - Development, 2020-10-01..2024-03-31, on bars: the main rule is the trigger with the highest daily t among 35.
  - Test, 2024-04-01..2026-12-23, once: the entry starts 1 s after the bar closes and buys 10,000 USD along the
    taker-buy trades that follow. The exit sells along taker-sell trades 15 minutes later. Fees are 5 bps per side.
  - Pass: a positive mean net return and a one-sided daily t above 1.645 over all calendar days.
  - Information only: a second trigger, longer delays, a larger size, lower fees, BTC and ETH on bars.
Added after the test: ten more coins, the first trade of each day alone, the bootstrap interval and the HAC t.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import itertools
import json
import os
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_market_study as study  # noqa: E402

from lob_forge.binance_vision import archive_key, download_key_with_status, sha256_file  # noqa: E402
from lob_forge.data_pipeline import concat_trade_streams, normalize_epoch_ms, read_agg_trades  # noqa: E402
from lob_forge.econometrics import newey_west_hac  # noqa: E402

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

MARKET = "futures/um"
SYMBOL = "SOLUSDT"
PLANNED_COINS = ("BTCUSDT", "ETHUSDT")
ADDED_COINS = tuple(f"{c}USDT" for c in ("XRP", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BNB", "DOT", "BCH", "TRX"))
DEV = ("2020-10-01", "2024-03-31")
TEST = ("2024-04-01", "2026-12-23")

MINUTE_MS, DAY_MS = 60_000, 86_400_000
HOLD_MINUTES = 15
FEE_BPS, LOW_FEE_BPS = 5.0, 1.7
DELAYS_MS = (1_000, 5_000, 60_000)
NOTIONALS_USD = (10_000.0, 100_000.0)
REACH_MS = max(DELAYS_MS) + (HOLD_MINUTES + 5) * MINUTE_MS  # From a signal to the last trade its exit may need.


@dataclass(frozen=True)
class Trigger:
    """A fall over `lookback` minutes, in bps or in multiples of the volatility of the day before it."""

    lookback: int
    fall: float
    scaled: bool = False

    @property
    def name(self) -> str:
        return f"{self.lookback}m_{self.fall:g}{'sigma' if self.scaled else 'bps'}"


TRIGGERS = [
    Trigger(lookback, fall, scaled)
    for lookback in (3, 5, 15, 30, 60)
    for fall, scaled in ((100, False), (150, False), (200, False), (300, False), (4, True), (6, True), (8, True))
]
SECOND_RULE = Trigger(5, 150)  # The closest match to the entries of the earlier quote-based model.


@dataclass(frozen=True)
class Bars:
    """One-minute bars without gaps. A missing minute repeats the last close and is not `present`."""

    ts_ms: IntArray
    open: FloatArray
    low: FloatArray
    close: FloatArray
    present: NDArray[np.bool_]


def epoch_ms(day: str) -> int:
    return int(np.datetime64(day, "ms").astype(np.int64))


def utc_day(ts_ms: int) -> str:
    return str(np.datetime64(int(ts_ms), "ms"))[:10]


def key(frequency: str, dataset: str, symbol: str, date_value: str, interval: str | None = None) -> str:
    return archive_key(
        market=MARKET, frequency=frequency, dataset=dataset, symbol=symbol, date_value=date_value, interval=interval
    )


def period_keys(dataset: str, symbol: str, first: str, last: str, interval: str | None = None) -> list[str]:
    """Monthly archives for whole months, then daily ones for bars of an unfinished last month."""
    keys = []
    day, end = date.fromisoformat(first), date.fromisoformat(last)
    while day <= end:
        following = (day.replace(day=1) + timedelta(days=32)).replace(day=1)
        if following - timedelta(days=1) <= end:
            keys.append(key("monthly", dataset, symbol, f"{day:%Y-%m}", interval))
        elif interval is not None:
            days = [day + timedelta(days=i) for i in range((end - day).days + 1)]
            keys += [key("daily", dataset, symbol, d.isoformat(), interval) for d in days]
        day = following
    return keys


class Archives:
    """Downloads archives in parallel, requires a published checksum for each and records what was read."""

    def __init__(self, raw: Path, threads: int = 16) -> None:
        self.raw, self.threads = raw, threads
        self.sha256: dict[str, str] = {}

    def fetch(self, keys: Sequence[str]) -> list[Path]:
        with concurrent.futures.ThreadPoolExecutor(self.threads) as pool:
            return list(pool.map(self._fetch_one, keys))

    def _fetch_one(self, name: str) -> Path:
        path, verified = download_key_with_status(name, self.raw)
        if not verified:
            raise ValueError(f"No published checksum for {name}")
        self.sha256[name] = sha256_file(path)
        return path

    def summary(self) -> dict[str, Any]:
        listing = "".join(f"{digest}  {name}\n" for name, digest in sorted(self.sha256.items()))
        return {"archives": len(self.sha256), "manifest_sha256": hashlib.sha256(listing.encode()).hexdigest()}


def _read_table(path: Path, columns: Sequence[int]) -> FloatArray:
    with zipfile.ZipFile(path) as archive:
        raw = archive.read(archive.namelist()[0])
    # Older archives have no header row.
    frame = pl.read_csv(io.BytesIO(raw), has_header=not raw[:1].isdigit(), infer_schema_length=None)
    return frame[:, list(columns)].cast(pl.Float64).to_numpy()


def read_bars(paths: Sequence[Path]) -> Bars:
    rows = np.concatenate([_read_table(path, (0, 1, 3, 4)) for path in paths])
    times = normalize_epoch_ms(rows[:, 0].astype(np.int64))
    times, first = np.unique(times, return_index=True)
    rows = rows[first]
    grid = np.arange(times[0], times[-1] + 1, MINUTE_MS)
    source = np.searchsorted(times, grid, side="right") - 1
    present = times[source] == grid
    close = rows[source, 3]
    return Bars(
        grid, np.where(present, rows[source, 1], close), np.where(present, rows[source, 2], close), close, present
    )


def signal_bars(bars: Bars, trigger: Trigger, hold: int = HOLD_MINUTES) -> IntArray:
    """Bars whose close fires the trigger while no position is open. The position opens on the next bar."""
    price = np.log(bars.close) * 1e4
    n, lookback = price.size, trigger.lookback
    change = np.full(n, np.nan)
    change[lookback:] = price[lookback:] - price[:-lookback]
    limit: Any = trigger.fall
    if trigger.scaled:
        window = 1_440
        total = np.concatenate([[0.0], np.cumsum(np.diff(price, prepend=price[0]) ** 2)])
        limit = np.full(n, np.nan)
        end = np.arange(window + lookback, n) - lookback + 1  # The day of returns that ends before the fall starts.
        sigma = np.sqrt((total[end] - total[end - window]) / window * lookback)
        limit[window + lookback :] = trigger.fall * np.maximum(sigma, 1.0)
    chosen: list[int] = []
    free = 0
    for i in np.flatnonzero((change <= -limit) & bars.present):
        if i >= free and i + 1 + hold < n:
            chosen.append(int(i))
            free = i + 1 + hold
    return np.asarray(chosen, dtype=np.int64)


def bar_returns(bars: Bars, signals: IntArray, hold: int = HOLD_MINUTES) -> FloatArray:
    """Gross bps from the open after the signal to the open `hold` minutes later."""
    return np.asarray((bars.open[signals + 1 + hold] / bars.open[signals + 1] - 1.0) * 1e4)


def walk_price(ts_ms: IntArray, price: FloatArray, qty: FloatArray, start_ms: IntArray, notional: float) -> FloatArray:
    """Average price of an order that takes every trade from `start_ms` on until `notional` USD is filled."""
    value = np.concatenate([[0.0], np.cumsum(price * qty)])
    base = np.concatenate([[0.0], np.cumsum(qty)])
    first = np.searchsorted(ts_ms, start_ms)
    target = value[first] + notional
    last = np.searchsorted(value, target) - 1  # The trade that completes the order.
    filled = last < price.size
    last = np.minimum(last, price.size - 1)
    bought = base[last] - base[first] + (target - value[last]) / price[last]
    return np.where(filled, notional / bought, np.nan)


def trade_days(decisions: IntArray) -> dict[str, list[str]]:
    """The archive days that each decision day needs. A late position also needs the next day."""
    needed: dict[str, set[str]] = {}
    for decision in decisions:
        needed.setdefault(utc_day(decision), set()).update((utc_day(decision), utc_day(decision + REACH_MS)))
    return {day: sorted(files) for day, files in needed.items()}


def execute(paths: Sequence[Path], decisions: IntArray) -> dict[tuple[int, float], FloatArray]:
    """Gross bps of each long trade per (delay, order size), filled along real trades."""
    trades = concat_trade_streams([read_agg_trades(path) for path in paths])
    buys, sells = ((trades.ts_ms[m], trades.price[m], trades.qty[m]) for m in (~trades.is_sell, trades.is_sell))
    result = {}
    for delay, notional in itertools.product(DELAYS_MS, NOTIONALS_USD):
        entry = walk_price(*buys, decisions + delay, notional)
        exit_ = walk_price(*sells, decisions + delay + HOLD_MINUTES * MINUTE_MS, notional)
        result[delay, notional] = (exit_ / entry - 1.0) * 1e4
    return result


def read_funding(paths: Sequence[Path]) -> tuple[IntArray, FloatArray]:
    rows = np.concatenate([_read_table(path, (0, 2)) for path in paths])
    return rows[:, 0].astype(np.int64), rows[:, 1] * 1e4


def funding_paid(times: IntArray, rate_bps: FloatArray, entry_ms: IntArray) -> FloatArray:
    total = np.concatenate([[0.0], np.cumsum(rate_bps)])
    exit_ms = entry_ms + HOLD_MINUTES * MINUTE_MS
    return np.asarray(
        total[np.searchsorted(times, exit_ms, side="right")] - total[np.searchsorted(times, entry_ms, side="right")]
    )


def daily_pnl(decisions: IntArray, net: FloatArray, period: tuple[str, str]) -> FloatArray:
    start = epoch_ms(period[0])
    days = (epoch_ms(period[1]) - start) // DAY_MS + 1
    return np.bincount((decisions - start) // DAY_MS, net, minlength=days)


def score(decisions: IntArray, net: FloatArray, period: tuple[str, str]) -> dict[str, Any]:
    """Mean net bps per trade, with inference on daily sums over every calendar day of the period."""
    if not net.size:
        return {"trades": 0}
    daily = daily_pnl(decisions, net, period)
    spread = daily.std(ddof=1)
    return {
        "trades": int(net.size),
        "net_bps_per_trade": float(net.mean()),
        "daily_t": float(daily.mean() / spread * np.sqrt(daily.size)) if spread > 0.0 else 0.0,
    }


def score_on_bars(bars: Bars, trigger: Trigger, period: tuple[str, str]) -> dict[str, Any]:
    signals = signal_bars(bars, trigger)
    decisions = bars.ts_ms[signals] + MINUTE_MS
    inside = (decisions >= epoch_ms(period[0])) & (decisions < epoch_ms(period[1]) + DAY_MS)
    return score(decisions[inside], bar_returns(bars, signals)[inside] - 2.0 * FEE_BPS, period)


def concentration(bars: Bars, decisions: IntArray, net: FloatArray) -> dict[str, Any]:
    """How the main result depends on single days, on the year and on moves inside a trade."""
    days = decisions // DAY_MS
    unique, first, group = np.unique(days, return_index=True, return_inverse=True)
    by_day, count = np.bincount(group, net), np.bincount(group)
    best = int(np.argmax(by_day))
    rng = np.random.default_rng(0)
    draws = rng.integers(0, unique.size, (5_000, unique.size))
    means = by_day[draws].sum(axis=1) / count[draws].sum(axis=1)
    opening = np.searchsorted(bars.ts_ms, decisions)
    lowest = np.asarray([np.min(bars.low[i : i + HOLD_MINUTES]) for i in opening])
    path = np.concatenate([[0.0], np.cumsum(net)])
    years = np.asarray([utc_day(d)[:4] for d in decisions])
    opened = net[first]
    return {
        "days_with_trades": int(unique.size),
        "best_day": {"day": utc_day(unique[best] * DAY_MS), "trades": int(count[best]), "net_bps": float(by_day[best])},
        "net_bps_without_best_5_days": float(np.sort(by_day)[:-5].sum()),
        "first_trade_of_each_day": {
            "net_bps_per_trade": float(opened.mean()),
            "t": float(opened.mean() / opened.std(ddof=1) * np.sqrt(opened.size)),
        },
        "net_bps_per_trade_by_year": {
            str(y): {"trades": int((years == y).sum()), "net_bps_per_trade": float(net[years == y].mean())}
            for y in np.unique(years)
        },
        "day_bootstrap_95": [float(v) for v in np.percentile(means, [2.5, 97.5])],
        "win_rate": float((net > 0.0).mean()),
        "worst_trade_bps": float(np.min(net)),
        "max_drawdown_bps": float((np.maximum.accumulate(path) - path).max()),
        "lowest_price_during_trade_bps": {
            "median": float(np.median(lowest / bars.open[opening] - 1.0) * 1e4),
            "worst": float(np.min(lowest / bars.open[opening] - 1.0) * 1e4),
        },
    }


def run_test(bars: Bars, trigger: Trigger, archives: Archives, workers: int) -> dict[str, Any]:
    """Run one trigger over the test period on real trades."""
    decisions = bars.ts_ms[signal_bars(bars, trigger)] + MINUTE_MS
    decisions = decisions[(decisions >= epoch_ms(TEST[0])) & (decisions + REACH_MS < epoch_ms(TEST[1]) + DAY_MS)]
    needed = trade_days(decisions)
    days = sorted({day for files in needed.values() for day in files})
    paths = dict(zip(days, archives.fetch([key("daily", "aggTrades", SYMBOL, d) for d in days]), strict=True))
    decision_days = np.asarray([utc_day(d) for d in decisions])
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(execute, [paths[f] for f in files], decisions[decision_days == day])
            for day, files in needed.items()
        ]
        parts = [job.result() for job in jobs]
    times, rates = read_funding(archives.fetch(period_keys("fundingRate", SYMBOL, *TEST)))

    cells, main = {}, np.empty(0)
    for (delay, notional), fee in [
        *((cell, FEE_BPS) for cell in itertools.product(DELAYS_MS, NOTIONALS_USD)),
        ((DELAYS_MS[0], NOTIONALS_USD[0]), LOW_FEE_BPS),
    ]:
        gross = np.concatenate([part[delay, notional] for part in parts])
        if np.isnan(gross).any():
            raise ValueError(f"{np.isnan(gross).sum()} orders of {notional:,.0f} USD were not filled")
        net = gross - funding_paid(times, rates, decisions + delay) - 2.0 * fee
        cells[f"delay_{delay // 1000}s_size_{notional / 1000:g}k_fee_{fee}"] = score(decisions, net, TEST)
        if not main.size:
            main = net
    return {
        "rule": trigger.name,
        "cells": cells,
        "hac_t": float(newey_west_hac(daily_pnl(decisions, main, TEST)).t_stat),
        "funding_known_until": utc_day(times[-1]),
        **concentration(bars, decisions, main),
        "net_bps_by_trade": {
            str(np.datetime64(int(minute), "m")): round(float(value), 2)
            for minute, value in zip(decisions // MINUTE_MS, main, strict=True)
        },
    }


def build_report(raw: Path, workers: int) -> dict[str, Any]:
    archives = Archives(raw)

    def load(symbol: str, period: tuple[str, str]) -> Bars:
        return read_bars(archives.fetch(period_keys("klines", symbol, *period, interval="1m")))

    def compare(symbol: str, period: tuple[str, str]) -> dict[str, Any]:
        return score_on_bars(load(symbol, period), main_rule, period)

    dev_bars = load(SYMBOL, DEV)
    dev_grid = {trigger.name: score_on_bars(dev_bars, trigger, DEV) for trigger in TRIGGERS}
    main_rule = max(TRIGGERS, key=lambda trigger: dev_grid[trigger.name].get("daily_t", -np.inf))
    # The last day before the test only supplies the volatility and the fall that a first signal needs.
    test_bars = load(SYMBOL, ((date.fromisoformat(TEST[0]) - timedelta(days=1)).replace(day=1).isoformat(), TEST[1]))
    last_months = {TEST[1]: PLANNED_COINS, _last_whole_month(TEST[1]): ADDED_COINS}
    report = {
        "symbol": SYMBOL,
        "development": {"period": list(DEV), "selected_rule": main_rule.name, "grid": dev_grid},
        "test": {
            "period": list(TEST),
            "main": run_test(test_bars, main_rule, archives, workers),
            "second": run_test(test_bars, SECOND_RULE, archives, workers),
            "grid_on_bars": {trigger.name: score_on_bars(test_bars, trigger, TEST) for trigger in TRIGGERS},
        },
        "main_rule_on_bars_by_coin": {
            coin: {"development": compare(coin, DEV), "test": compare(coin, (TEST[0], last)), "test_until": last}
            for last, coins in last_months.items()
            for coin in coins
        },
    }
    return report | {"input": archives.summary()}


def _last_whole_month(day: str) -> str:
    end = date.fromisoformat(day)
    if (end + timedelta(days=1)).day == 1:
        return day
    return (end.replace(day=1) - timedelta(days=1)).isoformat()


def plot_report(report: dict[str, Any], path: Path) -> None:
    study._configure_matplotlib()
    main = report["test"]["main"]
    times = [np.datetime64(minute) for minute in main["net_bps_by_trade"]]
    total = np.cumsum(list(main["net_bps_by_trade"].values()))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6), width_ratios=(1.5, 1.0))
    left.step(
        [np.datetime64(TEST[0]), *times, np.datetime64(TEST[1])],
        [0.0, *total, total[-1]],
        where="post",
        color=study.PALETTE["navy"],
        linewidth=1.8,
    )
    left.axhline(0.0, color="#334155", linewidth=0.9)
    end = (np.datetime64(TEST[1]), total[-1])
    left.annotate(f"{total[-1]:+,.0f} bps", end, (0, 6), textcoords="offset points", ha="right")
    best = main["best_day"]
    left.annotate(
        f"{best['day']}: {best['trades']} trades, {best['net_bps']:+,.0f} bps",
        (np.datetime64(best["day"]), best["net_bps"] * 0.6),
        (10, 0),
        textcoords="offset points",
        fontsize=8.5,
        color="#334155",
    )
    left.margins(y=0.09)
    left.set_ylabel("Cumulative net PnL (bps)")
    left.set_title(f"SOLUSDT, {total.size} positions filled along real trades", loc="left")

    cell = main["cells"][next(iter(main["cells"]))]
    coins = {SYMBOL: cell} | {c: r["test"] for c, r in report["main_rule_on_bars_by_coin"].items()}
    order = sorted((c for c in coins if coins[c]["trades"]), key=lambda c: coins[c]["net_bps_per_trade"])
    values = [coins[c]["net_bps_per_trade"] for c in order]
    colors = [study.PALETTE["navy"] if c == SYMBOL else "#94A3B8" for c in order]
    right.barh([c.removesuffix("USDT") for c in order], values, color=colors, height=0.64)
    for row, (coin, value) in enumerate(zip(order, values, strict=True)):
        label = f"{value:.0f} ({coins[coin]['trades']})"
        right.annotate(label, (max(value, 0.0), row), (4, 0), textcoords="offset points", va="center", fontsize=8.5)
    right.margins(x=0.18)
    right.grid(axis="y", visible=False)
    right.set_title("Net bps per trade (trade count)", loc="left")
    fig.suptitle("Study G: buy after a 15-minute fall of 300 bps, sell 15 minutes later (5 bps per side)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=study.REPO_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=study.REPO_ROOT / "docs" / "rebound_study.json")
    parser.add_argument("--figure", type=Path, default=study.REPO_ROOT / "docs" / "figures" / "rebound_study.png")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args(argv)

    report = build_report(args.raw_dir, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    plot_report(report, args.figure)
    print(json.dumps({k: v for k, v in report["test"]["main"].items() if k != "net_bps_by_trade"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
