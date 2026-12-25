"""Study H: why prices come back after a sharp move, and which moves come back.

Study G buys SOLUSDT after a 15-minute fall of 300 bps. This study takes every such fall and every rise of the same
size on the 100 most traded crypto perpetuals of the month before, delisted ones included, and asks what the reversal
depends on. The plan was written on 2026-12-25 before any outcome was split by the variables tested here:
  - Samples: development 2020-10..2024-03, later 2024-04..2026-11, and two older ones that chose nothing:
    perpetuals of 2020-02..2020-09 and Binance Spot of 2017-08..2019-06, before Binance offered margin or perpetuals.
  - Outcome: open after the signal bar to the open 15 minutes later, in bps before fees, positive when the move
    reverses. Spot enters one minute later, which reduces the bid-ask bounce.
  - Forced selling predicts a larger reversal when open interest falls more (falls and rises) and when the perpetual
    moves further than the spot index. Fading is a trend in calendar time inside each coin.
  - Two rules for which moves come back were frozen on development falls. The ridge rule is the best of 21 candidates in
    cross-validation. The path rule has no fitted number: keep a move if the 45 minutes before it did not go the other way.
  - Errors are clustered by calendar day, because coins crash together.
Added after the tests: the path rule with BTC's 60-minute move held fixed, open interest clipped, and the change of the
mean between the two periods for the same coins.

Raw archives are deleted once a coin is reduced to its events, which stay in the work directory.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import sys
import tempfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_market_study as study  # noqa: E402
from run_rebound_study import ADDED_COINS, DAY_MS, MINUTE_MS, PLANNED_COINS, Archives, epoch_ms, utc_day  # noqa: E402

from lob_forge.binance_vision import S3_LIST_URL, list_objects  # noqa: E402
from lob_forge.data_pipeline import normalize_epoch_ms  # noqa: E402

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

PERP, SPOT = "data/futures/um", "data/spot"
SAMPLES = {
    "early": ("2020-02", "2020-09"),
    "development": ("2020-10", "2024-03"),
    "later": ("2024-04", "2026-11"),
}
SPOT_MONTHS = ("2017-08", "2019-06")
TOP, MIN_RANKED_DAYS = 100, 20
ONE_MONTH = np.timedelta64(1, "M")
LOOKBACK, DAY, MOVE_BPS, HOLD, SPACING = 15, 1_440, 300.0, 15, 16
METRICS_START = {"BTCUSDT": "2020-09-01"}
SNAPSHOT_AGE_MS = 6 * MINUTE_MS
NOT_COINS = {
    *("USDC", "BUSD", "USDE", "FRAX", "TUSD", "PAX", "USDS", "USDSB", "SUSD", "EUR", "GBP", "AUD"),
    *("PAXG", "XAUT", "XAU", "XAG", "BTCDOM", "DEFI", "FOOTBALL", "BLUEBIRD"),
}
WEEKEND_RANGE, STOCKS_FROM = 0.7, "2025-10"  # Stock-like contracts listed since then go quiet at weekends.
RIDGE_FEATURES = ("fall", "btc", "before45", "before24h", "log_vol")
BTC_BINS = 20


# --- Events ---------------------------------------------------------------------------------------------------------


def read_klines(paths: Sequence[Path]) -> dict[str, Any]:
    """One-minute bars on a grid without gaps. A missing minute repeats the last close and is not `ok`."""
    parts = []
    for path in paths:
        raw = pl.read_csv(
            path.read_bytes() if path.suffix == ".csv" else _unzip(path), has_header=False, infer_schema_length=0
        )
        rows = raw.filter(raw[:, 0].str.contains(r"^\d+$"))  # Newer archives have a header row.
        parts.append(rows[:, [0, 1, 4, 7, 10]].cast(pl.Float64).to_numpy())
    rows_ = np.concatenate(parts)
    times = normalize_epoch_ms(rows_[:, 0].astype(np.int64))
    times, first = np.unique(times, return_index=True)
    rows_ = rows_[first]
    grid = np.arange(times[0], times[-1] + 1, MINUTE_MS)
    source = np.searchsorted(times, grid, side="right") - 1
    ok = times[source] == grid
    close = rows_[source, 2]
    return {
        "t0": int(times[0]),
        "open": np.where(ok, rows_[source, 1], close),
        "close": close,
        "volume": np.where(ok, rows_[source, 3], 0.0),
        "taker_buy": np.where(ok, rows_[source, 4], 0.0),
        "ok": ok,
    }


def _unzip(path: Path) -> bytes:
    with zipfile.ZipFile(path) as archive:
        return archive.read(archive.namelist()[0])


def find_events(bars: dict[str, Any], sign: int, months: set[str] | None = None) -> pl.DataFrame:
    """Every 15-minute move of 300 bps in the direction of `sign`. A new one waits until the previous trade is closed.

    `t` is the decision time, the close of the signal bar. Features use bars up to it, outcomes start at the next open.
    Moves are positive in the direction of the event and reversals are positive against it.
    """
    log_price, ok = np.log(bars["close"]) * 1e4, bars["ok"]
    n = log_price.size
    if n < DAY + LOOKBACK + HOLD + 5:
        return pl.DataFrame()
    index = np.arange(n)
    move = np.full(n, np.nan)
    move[LOOKBACK:] = sign * (log_price[LOOKBACK:] - log_price[:-LOOKBACK])
    start = np.maximum(index - LOOKBACK + 1, DAY)  # First bar of the move, whose day before gives the volatility.
    squares = np.concatenate([[0.0], np.cumsum(np.diff(log_price, prepend=log_price[0]) ** 2)])
    alive = np.concatenate([[0], np.cumsum(ok)])
    volatility = np.sqrt((squares[start] - squares[start - DAY]) / DAY * LOOKBACK)
    usable = (
        ok
        & np.concatenate([np.zeros(LOOKBACK, bool), ok[:-LOOKBACK]])
        & np.concatenate([ok[1:], [False]])
        & (index >= DAY + LOOKBACK)
        & (index + HOLD + 2 < n)
        & (alive[start] - alive[start - DAY] >= 0.95 * DAY)
    )
    candidates = np.flatnonzero(usable & (move >= MOVE_BPS))
    if months is not None and candidates.size:
        stamps = np.datetime_as_string((bars["t0"] + candidates * MINUTE_MS).astype("datetime64[ms]"), unit="M")
        candidates = candidates[np.isin(stamps, sorted(months))]
    chosen, free = [], 0
    for i in candidates.tolist():
        if i >= free:
            chosen.append(i)
            free = i + SPACING
    i = np.asarray(chosen, dtype=np.int64)
    if not i.size:
        return pl.DataFrame()
    volume, taker = (np.concatenate([[0.0], np.cumsum(bars[k])]) for k in ("volume", "taker_buy"))
    first = i - LOOKBACK + 1
    traded = volume[i + 1] - volume[first]
    buy_share = (taker[i + 1] - taker[first]) / np.maximum(traded, 1e-9)
    usual = (volume[first] - volume[first - DAY]) / DAY * LOOKBACK
    opening = bars["open"]

    def reversal(wait: int) -> FloatArray:
        begin, end = i + 1 + wait, np.minimum(i + 1 + wait + HOLD, n - 1)
        return np.asarray(-sign * (opening[end] / opening[begin] - 1.0) * 1e4)

    return pl.DataFrame(
        {
            "t": bars["t0"] + (i + 1) * MINUTE_MS,
            "fall": move[i],
            "log_vol": np.log(volatility[i]),
            "before45": sign * (log_price[i - LOOKBACK] - log_price[np.maximum(i - 60, 0)]),
            "before24h": sign * (log_price[i - LOOKBACK] - log_price[np.maximum(i - DAY, 0)]),
            "push": buy_share if sign > 0 else 1.0 - buy_share,
            "surge": np.log(np.maximum(traded, 1.0) / np.maximum(usual, 1.0)),
            "entry": opening[i + 1],
            "reversal": reversal(0),
            "reversal_wait1": reversal(1),
        }
    )


def bar_value(bars: dict[str, Any], field: str, start_ms: IntArray) -> FloatArray:
    """Field of the bar that starts at each time, NaN where that bar is missing."""
    position = (start_ms - bars["t0"]) // MINUTE_MS
    inside = (position >= 0) & (position < bars["ok"].size)
    position = np.clip(position, 0, bars["ok"].size - 1)
    return np.where(inside & bars["ok"][position], bars[field][position], np.nan)


def market_move(bars: dict[str, Any], t: IntArray, minutes: int, sign: int) -> FloatArray:
    """BTC's move over the minutes up to the decision, positive in the direction of the event."""
    now, before = (np.log(bar_value(bars, "close", t - k * MINUTE_MS)) for k in (1, minutes + 1))
    return np.asarray(sign * (now - before) * 1e4)


def index_columns(perp: dict[str, Any], spot_index: dict[str, Any], t: IntArray, sign: int) -> dict[str, FloatArray]:
    """How much further the perpetual moved than the index of Spot exchanges, and the reversal of the index itself."""
    now, before = t - MINUTE_MS, t - (LOOKBACK + 1) * MINUTE_MS
    basis = [np.log(bar_value(perp, "close", at) / bar_value(spot_index, "close", at)) for at in (now, before)]
    change = bar_value(spot_index, "open", t + HOLD * MINUTE_MS) / bar_value(spot_index, "open", t) - 1.0
    return {"dislocation": sign * (basis[0] - basis[1]) * 1e4, "index_reversal": -sign * change * 1e4}


def open_interest_cut(times: IntArray, contracts: FloatArray, t: IntArray) -> FloatArray:
    """Percent of open interest closed over the move, from the last snapshots at or before its end and its start."""
    if not times.size:
        return np.full(t.size, np.nan)
    values = []
    for at in (t, t - LOOKBACK * MINUTE_MS):
        last = np.searchsorted(times, at, side="right") - 1
        fresh = (last >= 0) & (at - times[np.maximum(last, 0)] <= SNAPSHOT_AGE_MS)
        values.append(np.where(fresh, contracts[np.maximum(last, 0)], np.nan))
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = -np.log(values[0] / values[1]) * 100.0
    return np.where(np.isfinite(cut), cut, np.nan)


def read_open_interest(paths: Sequence[Path]) -> tuple[IntArray, FloatArray]:
    parts = []
    for path in paths:
        raw = pl.read_csv(_unzip(path), has_header=False, infer_schema_length=0)
        parts.append(
            pl.DataFrame(
                {
                    "t": raw[:, 0].str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False).dt.epoch("ms"),
                    "contracts": raw[:, 2].cast(pl.Float64, strict=False),
                }
            ).drop_nulls()
        )
    if not parts:
        return np.empty(0, np.int64), np.empty(0)
    table = pl.concat(parts).unique("t").sort("t")
    return table["t"].to_numpy(), table["contracts"].to_numpy()


# --- Archives -------------------------------------------------------------------------------------------------------


def list_folders(prefix: str) -> list[str]:
    """Names of the folders directly under a prefix of the archive."""
    names: list[str] = []
    marker = ""
    space = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        query = urllib.parse.urlencode({"prefix": prefix, "delimiter": "/", "marker": marker})
        with urllib.request.urlopen(f"{S3_LIST_URL}?{query}", timeout=30) as response:
            root = ET.fromstring(response.read())
        found = [str(e.text) for e in root.findall("s3:CommonPrefixes/s3:Prefix", space)]
        names += [name.removeprefix(prefix).strip("/") for name in found]
        if root.findtext("s3:IsTruncated", "false", space) != "true":
            return names
        marker = root.findtext("s3:NextMarker", "", space) or found[-1]


def monthly_keys(market: str, dataset: str, symbol: str, interval: str) -> dict[str, str]:
    objects = list_objects(f"{market}/monthly/{dataset}/{symbol}/{interval}/")
    return {o.key.removesuffix(".zip")[-7:]: o.key for o in objects if o.key.endswith(".zip")}


def month_range(first: str, last: str) -> list[str]:
    return [str(m) for m in np.arange(np.datetime64(first, "M"), np.datetime64(last, "M") + ONE_MONTH)]


def rank_perps(raw: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Months in which each crypto perpetual is among the 100 with the largest quote volume of the month before."""
    symbols = [s for s in list_folders(f"{PERP}/monthly/klines/") if s.endswith("USDT") and s.isascii()]
    archives = Archives(raw, threads=64)
    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        listed = list(pool.map(lambda s: monthly_keys(PERP, "klines", s, "1d"), symbols))
    jobs = [(s, month, name) for s, keys in zip(symbols, listed, strict=True) for month, name in keys.items()]
    paths = archives.fetch([name for _, _, name in jobs])
    volume: dict[str, dict[str, float]] = defaultdict(dict)
    ranges: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    first: dict[str, str] = {}
    for (symbol, month, _), path in zip(jobs, paths, strict=True):
        rows = np.array(
            [
                [float(v) for v in line.split(",")[:8]]
                for line in _unzip(path).decode().splitlines()
                if line[:1].isdigit()
            ]
        )
        first[symbol] = min(first.get(symbol, month), month)
        if rows.shape[0] >= MIN_RANKED_DAYS:
            volume[month][symbol] = float(rows[:, 7].sum())
        for row in rows:
            weekend = np.datetime64(int(normalize_epoch_ms(np.array([int(row[0])]))[0]), "ms").astype("datetime64[D]")
            if row[3] > 0:
                ranges[symbol][int((weekend.astype(int) + 3) % 7 >= 5)].append(float(np.log(row[2] / row[3])))

    def is_coin(symbol: str) -> bool:
        weekdays, weekends = ranges[symbol]
        stock = first[symbol] >= STOCKS_FROM and bool(weekends) and bool(weekdays)
        stock = stock and float(np.median(weekends)) < WEEKEND_RANGE * float(np.median(weekdays))
        return symbol.removesuffix("USDT") not in NOT_COINS and not stock

    coins = {s for s in first if is_coin(s)}
    months: dict[str, list[str]] = defaultdict(list)
    for month in month_range(SAMPLES["early"][0], SAMPLES["later"][1]):
        before = volume.get(str(np.datetime64(month, "M") - ONE_MONTH), {})
        for symbol in sorted((s for s in before if s in coins), key=lambda s: -before[s])[:TOP]:
            months[symbol].append(month)
    return dict(months), archives.sha256


def reduce_perp(symbol: str, months: list[str], btc_path: Path, folder: Path) -> dict[str, str]:
    """Download one coin, write its events with their features and delete the archives."""
    with np.load(btc_path) as saved:
        btc = {k: saved[k] for k in saved.files} | {"t0": int(saved["t0"])}
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        archives = Archives(Path(scratch), threads=24)
        bars_keys, index_keys = (monthly_keys(PERP, d, symbol, "1m") for d in ("klines", "indexPriceKlines"))
        held = [m for m in months if m in bars_keys]
        if not held:
            return {}
        bars = read_klines(archives.fetch([bars_keys[m] for m in held]))
        spot_index = read_klines(archives.fetch([index_keys[m] for m in held]))
        parts = [(sign, find_events(bars, sign, set(held))) for sign in (-1, 1)]
        times = np.concatenate([np.empty(0, np.int64), *(e["t"].to_numpy() for _, e in parts if e.height)])
        begin = epoch_ms(METRICS_START.get(symbol, "2021-12-01"))
        days = sorted({utc_day(t - k) for t in times.tolist() for k in (0, 3_600_000) if t - k >= begin})
        known = {o.key[-14:-4]: o.key for o in list_objects(f"{PERP}/daily/metrics/{symbol}/")} if days else {}
        snapshots = read_open_interest(archives.fetch([known[d] for d in days if d in known]))
        for sign, events in parts:
            if not events.height:
                continue
            t = events["t"].to_numpy()
            columns = {
                "btc": market_move(btc, t, LOOKBACK, sign),
                "btc60": market_move(btc, t, 60, sign),
                "cut": open_interest_cut(*snapshots, t),
                **index_columns(bars, spot_index, t, sign),
            }
            events = events.with_columns(
                pl.lit(symbol).alias("symbol"), **{k: pl.Series(v) for k, v in columns.items()}
            )
            events.write_parquet(folder / f"perp_{symbol}_{'rise' if sign > 0 else 'drop'}.parquet")
        return archives.sha256


def reduce_spot(symbol: str, btc_path: Path, folder: Path) -> dict[str, str]:
    """The same events on Binance Spot, before margin and perpetuals. The day before a month needs the month before."""
    with np.load(btc_path) as saved:
        btc = {k: saved[k] for k in saved.files} | {"t0": int(saved["t0"])}
    wanted = set(month_range(*SPOT_MONTHS))
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        archives = Archives(Path(scratch))
        keys = [name for month, name in sorted(monthly_keys(SPOT, "klines", symbol, "1m").items()) if month in wanted]
        bars = read_klines(archives.fetch(keys))
        for sign in (-1, 1):
            events = find_events(bars, sign)
            if events.height:
                t = events["t"].to_numpy()
                events = events.with_columns(
                    pl.lit(symbol).alias("symbol"),
                    pl.Series("btc", market_move(btc, t, LOOKBACK, sign)),
                    pl.Series("btc60", market_move(btc, t, 60, sign)),
                )
                events.write_parquet(folder / f"spot_{symbol}_{'rise' if sign > 0 else 'drop'}.parquet")
        return archives.sha256


def save_btc(market: str, months: list[str], path: Path, raw: Path) -> dict[str, str]:
    archives = Archives(raw)
    keys = monthly_keys(market, "klines", "BTCUSDT", "1m")
    np.savez(path, **read_klines(archives.fetch([keys[m] for m in months if m in keys])))
    return archives.sha256


def finish(
    jobs: dict[concurrent.futures.Future[dict[str, str]], str], record: Callable[[str, dict[str, str]], None]
) -> None:
    """Record every part that succeeds, then report the ones that failed."""
    failed: dict[str, str] = {}
    for job in concurrent.futures.as_completed(jobs):
        try:
            record(jobs[job], job.result())
        except Exception as error:
            failed[jobs[job]] = repr(error)
    if failed:
        raise RuntimeError(f"{len(failed)} parts failed, run again to retry them: {failed}")


def collect(folder: Path, workers: int) -> dict[str, str]:
    """Build all event tables. Coins already reduced in this folder are skipped, so a stopped run can resume."""
    folder.mkdir(parents=True, exist_ok=True)
    state = folder / "sha256.json"
    done: dict[str, dict[str, str]] = json.loads(state.read_text()) if state.exists() else {}

    def record(name: str, digests: dict[str, str]) -> None:
        done[name] = digests
        partial = state.with_suffix(".partial")
        partial.write_text(json.dumps(done))
        os.replace(partial, state)  # A stop during the write leaves the previous state.
        print(f"{len(done)} parts done, last {name}", flush=True)

    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        if "ranking" not in done:
            months, digests = rank_perps(Path(scratch))
            (folder / "months.json").write_text(json.dumps(months))
            record("ranking", digests)
        months = json.loads((folder / "months.json").read_text())
        for name, market, span in (
            ("btc_perp", PERP, month_range("2020-01", SAMPLES["later"][1])),
            ("btc_spot", SPOT, month_range(*SPOT_MONTHS)),
        ):
            if name not in done:
                record(name, save_btc(market, span, folder / f"{name}.npz", Path(scratch)))
    if "spot_pairs" not in done:
        pairs = [s for s in list_folders(f"{SPOT}/monthly/klines/") if s.endswith("USDT") and s.isascii()]
        pairs = [s for s in pairs if s.removesuffix("USDT") not in NOT_COINS]
        with concurrent.futures.ThreadPoolExecutor(32) as pool:
            oldest = list(pool.map(lambda s: list_objects(f"{SPOT}/monthly/klines/{s}/1m/", limit=1), pairs))
        kept = [
            s for s, o in zip(pairs, oldest, strict=True) if o and o[0].key.removesuffix(".zip")[-7:] <= SPOT_MONTHS[1]
        ]
        (folder / "spot_pairs.json").write_text(json.dumps(kept))
        record("spot_pairs", {})
    pairs = json.loads((folder / "spot_pairs.json").read_text())
    # Polars threads do not survive a fork.
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {}
        for symbol in sorted(months, key=lambda s: -len(months[s])):
            if f"perp {symbol}" not in done:
                jobs[pool.submit(reduce_perp, symbol, months[symbol], folder / "btc_perp.npz", folder)] = (
                    f"perp {symbol}"
                )
        for symbol in pairs:
            if f"spot {symbol}" not in done:
                jobs[pool.submit(reduce_spot, symbol, folder / "btc_spot.npz", folder)] = f"spot {symbol}"
        finish(jobs, record)
    return {name: digest for digests in done.values() for name, digest in digests.items()}


# --- Inference ------------------------------------------------------------------------------------------------------


def _within(values: FloatArray, groups: IntArray) -> FloatArray:
    _, group = np.unique(groups, return_inverse=True)
    count = np.bincount(group)
    return values - np.column_stack([np.bincount(group, column) / count for column in values.T])[group]


def clustered_ols(y: FloatArray, x: FloatArray, day: IntArray, effects: IntArray | None = None) -> dict[str, Any]:
    """Slope of the first column of x, with the others held fixed and errors clustered by day.

    With `effects`, the comparison is only made inside each of those groups. `wild_p` is the one-sided p-value for a
    positive slope from a wild cluster bootstrap with the null imposed.
    """
    x = x.reshape(y.size, -1)
    keep = np.isfinite(y) & np.isfinite(x).all(axis=1)
    y, x, day = y[keep], x[keep], day[keep]
    if effects is None:
        design = np.column_stack([x, np.ones(y.size)])
    else:
        both = _within(np.column_stack([y, x]), effects[keep])
        y, design = both[:, 0], both[:, 1:]
    _, cluster = np.unique(day, return_inverse=True)
    clusters = int(cluster.max()) + 1
    inverse = np.linalg.pinv(design.T @ design)
    weight = design @ inverse[:, 0]  # How much each observation moves the first slope.
    scale = np.sqrt(clusters / (clusters - 1))

    def t_value(target: FloatArray) -> tuple[float, float]:
        beta = inverse @ (design.T @ target)
        error = scale * np.sqrt(
            (np.bincount(cluster, weight * (target - design @ beta), minlength=clusters) ** 2).sum()
        )
        return float(beta[0]), float(error)

    slope, error = t_value(y)
    others = np.delete(design, 0, axis=1)
    null = others @ np.linalg.lstsq(others, y, rcond=None)[0] if others.shape[1] else np.zeros(y.size)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(499):
        b, e = t_value(null + (y - null) * rng.choice([-1.0, 1.0], clusters)[cluster])
        draws.append(b / e)
    return {
        "slope": slope,
        "error": error,
        "t": slope / error,
        "wild_p": (1 + sum(d >= slope / error for d in draws)) / (len(draws) + 1),
        "events": int(y.size),
        "days": clusters,
    }


def clustered_mean(y: FloatArray, day: IntArray) -> dict[str, Any]:
    keep = np.isfinite(y)
    y, (_, cluster) = y[keep], np.unique(day[keep], return_inverse=True)
    clusters = int(cluster.max()) + 1
    error = np.sqrt((np.bincount(cluster, y - y.mean()) ** 2).sum() * clusters / (clusters - 1)) / y.size
    return {
        "mean": float(y.mean()),
        "error": float(error),
        "t": float(y.mean() / error),
        "events": int(y.size),
        "days": clusters,
    }


def clip(values: FloatArray, tail: float) -> FloatArray:
    return np.clip(values, *np.nanpercentile(values, [tail, 100.0 - tail]))


# --- Tests ----------------------------------------------------------------------------------------------------------


def controls(events: pl.DataFrame) -> FloatArray:
    return np.column_stack(
        [events["fall"] / 100.0, np.exp(events["log_vol"].to_numpy()) / 100.0, events["btc"] / 100.0]
    )


def forced_flow_tests(events: pl.DataFrame) -> dict[str, Any]:
    """Does the move reverse more when more open interest was closed, or when the perpetual left the index behind?"""
    y, day, fixed = events["reversal"].to_numpy(), events["t"].to_numpy() // DAY_MS, controls(events)
    flow = np.column_stack([events["push"] * 10.0, events["surge"]])
    cut = events["cut"].to_numpy()
    out = {"index_reversal": clustered_mean(events["index_reversal"].to_numpy(), day)}
    if np.isfinite(cut).sum() > 1_000:
        out |= {
            "open_interest": clustered_ols(y, np.column_stack([cut, fixed]), day),
            "open_interest_same_day": clustered_ols(y, np.column_stack([cut, fixed]), day, effects=day),
            "open_interest_flow_fixed": clustered_ols(y, np.column_stack([cut, fixed, flow]), day),
            "open_interest_clipped": clustered_ols(clip(y, 0.5), np.column_stack([clip(cut, 1.0), fixed]), day),
            "closing": clustered_mean(y[cut > 0], day[cut > 0]),
            "opening": clustered_mean(y[cut <= 0], day[cut <= 0]),
        }
        cuts = np.nanpercentile(cut, [20, 40, 60, 80])
        fifth = np.where(np.isfinite(cut), np.digitize(cut, cuts), -1)
        out["by_fifth_of_open_interest_cut"] = [clustered_mean(y[fifth == k], day[fifth == k]) for k in range(5)]
    out["dislocation_10bps"] = clustered_ols(y, np.column_stack([events["dislocation"] / 10.0, fixed]), day)
    return out


def fit_ridge(events: pl.DataFrame) -> dict[str, Any]:
    from sklearn.linear_model import Ridge

    events = events.filter(pl.col("btc").is_finite())
    x = events.select(RIDGE_FEATURES).to_numpy()
    low, high = np.percentile(x, [1, 99], axis=0)
    x = np.clip(x, low, high)
    center, spread = x.mean(axis=0), x.std(axis=0)
    model = Ridge(alpha=100.0).fit((x - center) / spread, clip(events["reversal"].to_numpy(), 0.5))
    fitted = {"low": low, "high": high, "center": center, "spread": spread, "slopes": model.coef_}
    predicted = model.predict((x - center) / spread) - model.intercept_
    return {k: v.tolist() for k, v in fitted.items()} | {"cut": float(np.median(predicted))}


def ridge_rule(events: pl.DataFrame, model: dict[str, Any]) -> NDArray[np.bool_]:
    x = np.clip(events.select(RIDGE_FEATURES).to_numpy(), model["low"], model["high"])
    x = np.nan_to_num((x - model["center"]) / np.asarray(model["spread"]))
    return np.asarray(x @ np.asarray(model["slopes"]) >= model["cut"])


def path_rule(events: pl.DataFrame) -> NDArray[np.bool_]:
    """The 45 minutes before the move did not go the other way: it extends a move instead of giving one back."""
    return events["before45"].to_numpy() >= 0.0


def rule_test(events: pl.DataFrame, keep: NDArray[np.bool_], outcome: str) -> dict[str, Any]:
    y, day = events[outcome].to_numpy(), events["t"].to_numpy() // DAY_MS
    out = {
        "kept": clustered_mean(y[keep], day[keep]),
        "dropped": clustered_mean(y[~keep], day[~keep]),
        "kept_minus_dropped": clustered_ols(y, keep.astype(np.float64), day),
    }
    btc = events["btc60"].to_numpy()
    if np.isfinite(btc).mean() > 0.9:
        bins = np.digitize(btc, np.nanpercentile(btc, np.linspace(0, 100, BTC_BINS + 1)[1:-1]))
        known = np.isfinite(btc)
        out["with_btc_move_fixed"] = clustered_ols(
            y[known], keep[known].astype(np.float64), day[known], effects=bins[known].astype(np.int64)
        )
    return out


def fading(events: pl.DataFrame) -> dict[str, Any]:
    """Change per calendar year inside each coin at equal size, volatility and BTC move, and the plain yearly means."""
    coin = np.unique(events["symbol"].to_numpy(), return_inverse=True)[1]
    y, t = events["reversal"].to_numpy(), events["t"].to_numpy()
    year = np.array([utc_day(v)[:4] for v in t])
    trend = (t - t.min()) / (365.25 * DAY_MS)
    return {
        "per_year": clustered_ols(y, np.column_stack([trend, controls(events)]), t // DAY_MS, effects=coin),
        "by_year": {str(v): clustered_mean(y[year == v], t[year == v] // DAY_MS) for v in np.unique(year)},
    }


def period_change(drops: pl.DataFrame) -> dict[str, Any]:
    """Mean reversal of falls before and after April 2024: all coins, coins with 30 falls in both, coins of Study G."""
    split = epoch_ms(f"{SAMPLES['later'][0]}-01")
    counts = drops.group_by("symbol").agg(
        (pl.col("t") < split).sum().alias("old"), (pl.col("t") >= split).sum().alias("new")
    )
    both = counts.filter((pl.col("old") >= 30) & (pl.col("new") >= 30))["symbol"].to_list()
    out = {}
    for name, coins in (
        ("all_coins", None),
        ("coins_in_both", both),
        ("study_g_coins", ["SOLUSDT", *PLANNED_COINS, *ADDED_COINS]),
    ):
        chosen = drops if coins is None else drops.filter(pl.col("symbol").is_in(coins))
        y, t = chosen["reversal"].to_numpy(), chosen["t"].to_numpy()
        new = t >= split
        out[name] = {
            "coins": chosen["symbol"].n_unique(),
            "before": clustered_mean(y[~new], t[~new] // DAY_MS),
            "after": clustered_mean(y[new], t[new] // DAY_MS),
            "change": clustered_ols(y, new.astype(np.float64), t // DAY_MS),
        }
    return out


def load_events(folder: Path, market: str, direction: str) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(p) for p in sorted(folder.glob(f"{market}_*_{direction}.parquet"))]).sort(
        "t", "symbol"
    )


def build_report(folder: Path) -> dict[str, Any]:
    perp = {d: load_events(folder, "perp", d) for d in ("drop", "rise")}
    parts: dict[str, dict[str, pl.DataFrame]] = {}
    for name, (first, last) in SAMPLES.items():
        begin, end = epoch_ms(f"{first}-01"), epoch_ms(f"{np.datetime64(last, 'M') + ONE_MONTH}-01")
        parts[f"perp_{name}"] = {
            d: e.filter(pl.col("t").is_between(begin, end, closed="left")) for d, e in perp.items()
        }
    parts["spot_2017_2019"] = {d: load_events(folder, "spot", d) for d in ("drop", "rise")}
    model = fit_ridge(parts["perp_development"]["drop"])
    report: dict[str, Any] = {"ridge_rule": model, "samples": {}, "forced_flow": {}, "fading": {}}
    for name, sides in parts.items():
        outcome = "reversal_wait1" if name.startswith("spot") else "reversal"
        for direction, events in sides.items():
            y, day = events[outcome].to_numpy(), events["t"].to_numpy() // DAY_MS
            report["samples"].setdefault(name, {})[direction] = {
                "all": clustered_mean(y, day),
                "coins": events["symbol"].n_unique(),
                "ridge_rule": rule_test(events, ridge_rule(events, model), outcome),
                "path_rule": rule_test(events, path_rule(events), outcome),
            }
            if name in ("perp_development", "perp_later"):
                report["forced_flow"].setdefault(name, {})[direction] = forced_flow_tests(events)
    sol = parts["perp_later"]["drop"].filter(pl.col("symbol") == "SOLUSDT")
    report["samples"]["perp_later"]["drop"]["sol_only"] = {
        "all": clustered_mean(sol["reversal"].to_numpy(), sol["t"].to_numpy() // DAY_MS)
    } | {
        name: rule_test(sol, keep, "reversal")
        for name, keep in (("ridge_rule", ridge_rule(sol, model)), ("path_rule", path_rule(sol)))
    }
    drops = perp["drop"].filter(pl.col("t") >= epoch_ms("2020-10-01"))
    report["fading"] = {"all_coins": fading(drops), "sol": fading(drops.filter(pl.col("symbol") == "SOLUSDT"))}
    report["period_change"] = period_change(drops)
    return report


def plot_report(report: dict[str, Any], path: Path) -> None:
    study._configure_matplotlib()
    navy, gray, ink = study.PALETTE["navy"], "#94A3B8", "#334155"
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), width_ratios=(1.15, 1.0, 1.0))

    names = {
        "spot_2017_2019": "Spot 2017-19,\nno Binance leverage",
        "perp_early": "Perps to\nSep 2020",
        "perp_development": "Perps to\nMar 2024",
        "perp_later": "Perps to\nNov 2026",
    }
    for offset, direction, color, label in ((-0.13, "drop", navy, "Falls"), (0.13, "rise", gray, "Rises")):
        cells = [report["samples"][n][direction]["all"] for n in names]
        at = np.arange(len(names)) + offset
        axes[0].errorbar(
            at,
            [c["mean"] for c in cells],
            [1.96 * c["error"] for c in cells],
            fmt="o",
            color=color,
            capsize=3,
            label=label,
        )
    axes[0].set_xticks(range(len(names)), list(names.values()), fontsize=8.5)
    axes[0].set_ylabel("Mean reversal in 15 min (bps, before fees)")
    axes[0].set_title("Falls came back before Binance leverage", loc="left")
    axes[0].legend(loc="upper right")

    fifths = {
        n: report["forced_flow"][n]["drop"]["by_fifth_of_open_interest_cut"] for n in ("perp_development", "perp_later")
    }
    for offset, (name, color, label) in zip(
        (-0.13, 0.13),
        (("perp_development", gray, "Dec 2021-Mar 2024"), ("perp_later", navy, "Apr 2024-Nov 2026")),
        strict=True,
    ):
        cells = fifths[name]
        axes[1].errorbar(
            np.arange(5) + offset,
            [c["mean"] for c in cells],
            [1.96 * c["error"] for c in cells],
            fmt="o",
            color=color,
            capsize=3,
            label=label,
        )
    axes[1].set_xticks(range(5), ["opened\nmost", "", "", "", "closed\nmost"], fontsize=8.5)
    axes[1].set_xlabel("Falls by fifth of open interest closed")
    axes[1].set_title("Closing positions does not decide it", loc="left")
    axes[1].set_ylim(bottom=-32.0)  # Room for the legend.
    axes[1].legend(loc="lower right")

    years = report["fading"]["sol"]["by_year"]
    axes[2].errorbar(
        range(len(years)),
        [c["mean"] for c in years.values()],
        [1.96 * c["error"] for c in years.values()],
        fmt="o",
        color=navy,
        capsize=3,
    )
    axes[2].set_xticks(range(len(years)), [f"{y}\n({c['events']})" for y, c in years.items()], fontsize=8.5)
    axes[2].set_xlabel("Year (number of falls)")
    axes[2].set_title("SOL falls by year: no clear trend", loc="left")
    for axis in axes:
        axis.axhline(0.0, color=ink, linewidth=0.9)
        axis.grid(axis="x", visible=False)
    fig.suptitle(
        "Study H: what happens in the 15 minutes after a 3% move in 15 minutes (95% intervals, days as clusters)"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, default=study.REPO_ROOT / "artifacts" / "rebound_mechanism")
    parser.add_argument("--output", type=Path, default=study.REPO_ROOT / "docs" / "rebound_mechanism.json")
    parser.add_argument("--figure", type=Path, default=study.REPO_ROOT / "docs" / "figures" / "rebound_mechanism.png")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args(argv)

    digests = collect(args.work_dir, args.workers)
    archives = Archives(args.work_dir)
    archives.sha256 = digests
    report = build_report(args.work_dir) | {"input": archives.summary()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    plot_report(report, args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
