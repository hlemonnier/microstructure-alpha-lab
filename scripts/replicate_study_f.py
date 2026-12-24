"""Out-of-sample replication of Study F on every archived day the study never used.

Binance Vision publishes USD-M `bookTicker` archives for 2023-05-16..2024-03-30. The published study uses 20 of
those days. This script rolls the published protocol (7 development days, then 3 holdout days) through the whole
archive in steps of 3 days, so each later day is a holdout exactly once. Every window runs the unchanged Study F
code and `configs/study.yaml` values: models, purging, threshold selection, latency, queue and fees.

Test plan, fixed before any new day was evaluated:
  - Replication sample: holdout days outside the 20 published study days (development and holdout alike).
  - Primary test: `timed_hybrid`, 1.0 bps taker and 0.0 bps maker fee, equal-weight 3-asset hourly net PnL,
    one-sided Newey-West HAC p-value below 0.05.
  - Secondary: the same 16 fee and mode cells as the study, Benjamini-Hochberg at q = 0.05.
  - The two windows that match the published regimes are reported apart, as a check on this script.

Each window needs 10 days of raw ticks. Archives are deleted once parsed and tick arrays once no later window needs
them, so the run needs about 40 GB of disk instead of 135 GB. A worker holds one symbol-day in memory: 3 to 4 GB in
2023 and up to 6 GB on the busiest days of 2024. An interrupted run resumes from the windows already written.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_market_study as study  # noqa: E402

from lob_forge.binance_vision import archive_key, download_key_with_status  # noqa: E402
from lob_forge.data_pipeline import (  # noqa: E402
    QuoteTickStream,
    TradeTickStream,
    add_cross_asset_features,
    build_microstructure_features,
    compute_forward_target,
    read_agg_trades,
    read_book_ticker,
)
from lob_forge.dislocation_strategy import FAST_TIMING_FEATURE_COLS, SLOW_BASE_FEATURE_COLS  # noqa: E402
from lob_forge.econometrics import benjamini_hochberg, newey_west_hac, stationary_bootstrap_ci  # noqa: E402

FIRST_WINDOW = "2023-05-17"  # Aligns the 3-day steps with both published windows.
LAST_DAY = "2024-03-30"
DEV_DAYS, HOLDOUT_DAYS = 7, 3
PRIMARY_CELL = ("timed_hybrid", "taker_1.0_maker_+0.0")
QUOTE_FIELDS = ("ts_ms", "bid", "ask", "bid_qty", "ask_qty")
TRADE_FIELDS = ("ts_ms", "price", "qty", "is_sell")


def make_windows(first: str = FIRST_WINDOW, last: str = LAST_DAY) -> list[list[str]]:
    """10-day windows in 3-day steps; the last 3 days of each are its holdout."""
    start, end = date.fromisoformat(first), date.fromisoformat(last)
    span = DEV_DAYS + HOLDOUT_DAYS
    windows = []
    while start + timedelta(days=span - 1) <= end:
        windows.append([(start + timedelta(days=i)).isoformat() for i in range(span)])
        start += timedelta(days=HOLDOUT_DAYS)
    return windows


def _tick_dir(work: Path, symbol: str, day: str) -> Path:
    return work / "ticks" / f"{symbol}_{day}"


class PackedColumn:
    """Times or decimals stored as 4-byte counts, mapped from disk and decoded only where they are read.

    Study F keeps ten days of ticks for three symbols, which does not fit in memory as plain arrays.
    """

    def __init__(self, counts: NDArray[np.uint32], base: int, decimals: int | None) -> None:
        self.counts, self.base, self.decimals = counts, base, decimals

    @classmethod
    def pack(cls, values: NDArray[Any]) -> PackedColumn | None:
        """Return None unless every value survives the round trip unchanged."""
        if values.dtype == np.bool_ or not values.size:
            return None
        is_time = values.dtype == np.int64
        for decimals in [None] if is_time else range(9):
            base = int(values[0]) if is_time else 0
            scaled = values - base if decimals is None else np.rint(values * 10.0**decimals)
            if scaled.min() < 0 or scaled.max() >= 2**32:
                return None
            column = cls(scaled.astype(np.uint32), base, decimals)
            if np.array_equal(column[:], values):
                return column
        return None

    def __len__(self) -> int:
        return len(self.counts)

    def __getitem__(self, index: Any) -> Any:
        if self.decimals is None:
            return self.counts[index].astype(np.int64) + self.base
        return self.counts[index] / np.float64(10.0**self.decimals)  # Rounds to the same float as the decimal text.

    def searchsorted(self, times: Any, side: Any = "left", sorter: None = None) -> Any:
        offset = np.asarray(times, dtype=np.int64) - self.base
        found = self.counts.searchsorted(np.clip(offset, 0, 2**32 - 1).astype(np.uint32), side=side)
        return np.where(offset < 0, 0, found)[()]


def prepare_symbol_day(cfg: Mapping[str, Any], symbol: str, day: str, work: Path) -> str:
    """Download one symbol-day, cache the Study F inputs and memory-mappable ticks, then drop the archives."""
    done = _tick_dir(work, symbol, day) / "done"
    if done.is_file():
        return f"{symbol} {day} cached"
    t0 = time.perf_counter()
    universe, sampling, f_cfg = cfg["universe"], cfg["sampling"], cfg["study_f_dislocation_alpha"]
    datasets = universe["datasets"]
    raw = work / "raw" / f"{symbol}_{day}"
    paths = []
    for market, dataset in (
        (universe["perp_market"], datasets["perp_quotes"]),
        (universe["perp_market"], datasets["perp_trades"]),
        (universe["spot_market"], datasets["spot_trades"]),
    ):
        key = archive_key(market=market, frequency="daily", dataset=dataset, symbol=symbol, date_value=day)
        path, verified = download_key_with_status(key, raw)
        if not verified:
            raise ValueError(f"No published checksum for {key}")
        paths.append(path)
    quotes, trades, spot = read_book_ticker(paths[0]), read_agg_trades(paths[1]), read_agg_trades(paths[2])

    max_age = int(sampling["max_quote_age_ms"])
    features = build_microstructure_features(
        quotes,
        trades,
        grid_ms=int(sampling["decision_grid_ms"]),
        max_quote_age_ms=max_age,
        ofi_normalization="rolling_mean_depth",
    ).with_columns(pl.lit(day).alias("source_date"))
    features = add_cross_asset_features(
        features,
        spot_trades=spot,
        delay_ms=int(cfg["study_c_cross_asset"]["primary_delay_ms"]),
        max_quote_age_ms=max_age,
    )
    decision_ts = features["decision_time_ms"].to_numpy().astype(np.int64)
    latency = int(f_cfg["latency_ms"])
    targets: dict[str, Any] = {"decision_time_ms": decision_ts, "source_date": features["source_date"]}
    for horizon in (1_000, 60_000):
        target = compute_forward_target(
            decision_ts,
            quotes,
            latency_ms=latency,
            horizon_ms=horizon,
            min_tick=float(universe["instruments"][symbol]["tick_size"]),
            label_mode="half_spread",
            compute_labels=False,
        )
        targets[f"mid_ret_L{latency}_H{horizon}"] = target.mid_ret_bps.astype(np.float32)

    frames = work / "processed"
    frames.mkdir(parents=True, exist_ok=True)
    features.write_parquet(frames / f"{symbol}_{day}_features.parquet")
    pl.DataFrame(targets).write_parquet(frames / f"{symbol}_{day}_targets.parquet")
    ticks = done.parent
    ticks.mkdir(parents=True, exist_ok=True)
    for prefix, stream, fields in (("q", quotes, QUOTE_FIELDS), ("t", trades, TRADE_FIELDS)):
        _save_ticks(ticks, prefix, {name: getattr(stream, name) for name in fields})
    shutil.rmtree(raw)
    done.touch()
    return f"{symbol} {day} {len(quotes) / 1e6:.1f}M quotes {time.perf_counter() - t0:.0f}s"


def _save_ticks(folder: Path, prefix: str, columns: Mapping[str, NDArray[Any]]) -> None:
    packing: dict[str, list[int | None]] = {}
    for name, values in columns.items():
        packed = PackedColumn.pack(values)
        np.save(folder / f"{prefix}_{name}.npy", values if packed is None else packed.counts)
        if packed is not None:
            packing[name] = [packed.base, packed.decimals]
    (folder / f"{prefix}_packing.json").write_text(json.dumps(packing), encoding="utf-8")


def _load_ticks(work: Path, path: Path, prefix: str, fields: Sequence[str]) -> dict[str, Any]:
    symbol, _, day = path.stem.split("-", 2)
    folder = _tick_dir(work, symbol, day)
    packing = json.loads((folder / f"{prefix}_packing.json").read_text(encoding="utf-8"))
    # A plain array over the mapping: single elements read much faster than through np.memmap.
    stored = {name: np.asarray(np.load(folder / f"{prefix}_{name}.npy", mmap_mode="r")) for name in fields}
    return {name: PackedColumn(v, *packing[name]) if name in packing else v for name, v in stored.items()}


def evaluate_window(cfg: Mapping[str, Any], window: Sequence[str], work: Path) -> dict[str, Any]:
    """Run the published Study F on one window, reading ticks from the memory-mapped cache."""

    def load_quotes(path: Path) -> QuoteTickStream:
        return QuoteTickStream(**_load_ticks(work, path, "q", QUOTE_FIELDS))

    def load_trades(path: Path) -> TradeTickStream:
        return TradeTickStream(**_load_ticks(work, path, "t", TRADE_FIELDS))

    def load_frames(processed_root: Path, symbol: str, dates: Sequence[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
        columns = ["decision_time_ms", "source_date", *dict.fromkeys(FAST_TIMING_FEATURE_COLS + SLOW_BASE_FEATURE_COLS)]
        features = [pl.read_parquet(processed_root / f"{symbol}_{d}_features.parquet", columns=columns) for d in dates]
        targets = [pl.read_parquet(processed_root / f"{symbol}_{d}_targets.parquet") for d in dates]
        return pl.concat(features), pl.concat(targets)

    study.read_book_ticker = load_quotes  # type: ignore[assignment]
    study.read_agg_trades = load_trades  # type: ignore[assignment]
    study._load_symbol_frames = load_frames  # type: ignore[assignment]
    # Inference uses the pooled hourly PnL of all windows, so each window needs no bootstrap of its own.
    cfg = {**cfg, "inference": {**cfg["inference"], "bootstrap_samples": 10}}
    dev, holdout = list(window[:DEV_DAYS]), list(window[DEV_DAYS:])
    result = study.run_study_f_dislocation_alpha(
        cfg,
        raw_root=work / "raw",
        processed_root=work / "processed",
        regimes={"window": {"label": dev[0], "dev_dates": dev, "holdout_dates": holdout}},
    )
    assert result is not None
    return dict(result["regimes"]["window"])


def summarize(cells: Mapping[tuple[str, str], Mapping[str, Any]], *, samples: int, seed: int) -> dict[str, Any]:
    """Pooled hourly inference per (mode, fee) cell, with BH across the cells."""
    rows: dict[str, Any] = {}
    for (mode, fee), cell in sorted(cells.items()):
        hourly = np.asarray(cell["hourly"], dtype=np.float64)
        daily = np.asarray(list(cell["daily"].values()), dtype=np.float64)
        hac = newey_west_hac(hourly)
        boot = stationary_bootstrap_ci(hourly, expected_block_size=6.0, samples=samples, seed=seed)
        trades = int(sum(cell["trades"].values()))
        rows[f"{mode}:{fee}"] = {
            "days": int(daily.size),
            "positive_days": int(np.sum(daily > 0.0)),
            "trades": trades,
            "trades_by_symbol": dict(cell["trades"]),
            "net_bps": float(hourly.sum()),
            "net_bps_by_symbol": dict(cell["net"]),
            "net_bps_per_trade": float(sum(cell["net"].values()) / trades) if trades else 0.0,
            "hac_t": float(hac.t_stat),
            "hac_p_one_sided": float(hac.p_one_sided),
            "bootstrap_p_one_sided": float(boot.p_one_sided),
            "annualized_sharpe": float(np.mean(hourly) / np.std(hourly, ddof=1) * np.sqrt(8_760.0))
            if np.std(hourly) > 0.0
            else 0.0,
        }
    if rows:
        bh = benjamini_hochberg([row["hac_p_one_sided"] for row in rows.values()], q=0.05)
        for row, q_value, rejected in zip(rows.values(), bh.adjusted_p_values, bh.rejected, strict=True):
            row["bh_q"], row["bh_rejected"] = float(q_value), bool(rejected)
    return rows


def pool_windows(results: Sequence[Mapping[str, Any]], *, days: set[str]) -> dict[tuple[str, str], dict[str, Any]]:
    """Join the holdout days that are in `days`, in time order."""
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    for result in sorted(results, key=lambda r: str(r["holdout_dates"][0])):
        last_day = str(result["holdout_dates"][-1])
        kept = [day for day in result["holdout_dates"] if day in days]
        if not kept:
            continue
        for mode, fees in result["holdout_modes"].items():
            for fee, port in fees.items():
                cell = cells.setdefault((mode, fee), {"hourly": [], "daily": {}, "trades": {}, "net": {}})
                for epoch, pnl in zip(port["hourly_epochs"], port["hourly_pnl_bps"], strict=True):
                    # Fills that land just after the last midnight belong to the last day.
                    if min(str(np.datetime64(int(epoch), "h").astype("datetime64[D]")), last_day) in kept:
                        cell["hourly"].append(pnl)
                cell["daily"].update({day: port["daily_pnl_bps"].get(day, 0.0) for day in kept})
                for symbol, res in port["per_symbol"].items():
                    for name, field in (("trades", "daily_trade_counts"), ("net", "daily_pnl_bps")):
                        total = sum(res[field].get(day, 0) for day in kept)
                        cell[name][symbol] = cell[name].get(symbol, 0) + total
    return cells


def _published_days(cfg: Mapping[str, Any]) -> set[str]:
    return {
        str(day)
        for regime in cfg["regimes"].values()
        for key in ("dev_dates", "holdout_dates")
        for day in regime["full"][key]
    }


def build_report(cfg: Mapping[str, Any], results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    published = _published_days(cfg)
    holdout_days = {day for r in results for day in r["holdout_dates"]}
    inference = {"samples": int(cfg["inference"]["bootstrap_samples"]), "seed": int(cfg["inference"]["random_seed"])}
    published_holdouts = {str(day) for regime in cfg["regimes"].values() for day in regime["full"]["holdout_dates"]}
    mode, fee = PRIMARY_CELL
    primary = pool_windows(results, days=holdout_days - published).get(PRIMARY_CELL, {"daily": {}})
    daily = {day: float(value) for day, value in sorted(primary["daily"].items())}
    monthly: dict[str, float] = {}
    for day, value in daily.items():
        monthly[day[:7]] = monthly.get(day[:7], 0.0) + value
    return {
        "primary_cell": f"{mode}:{fee}",
        "windows": len(results),
        "replication": summarize(pool_windows(results, days=holdout_days - published), **inference),
        "published_holdout_check": summarize(pool_windows(results, days=published_holdouts), **inference),
        "primary_net_bps_by_month": monthly,
        "primary_net_bps_by_day": daily,
        "selected_thresholds_bps": {str(r["holdout_dates"][0]): r["selected_threshold_bps"] for r in results},
    }


def plot_report(report: Mapping[str, Any], published_windows: Sequence[Sequence[str]], path: Path) -> None:
    """Cumulative net PnL of the primary cell over the unused days, with the published windows marked."""
    study._configure_matplotlib()
    days = [np.datetime64(day) for day in report["primary_net_bps_by_day"]]
    total = np.cumsum(list(report["primary_net_bps_by_day"].values()))
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.plot(days, total, color=study.PALETTE["navy"], linewidth=2.0)
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    for window in published_windows:
        ax.axvspan(np.datetime64(window[0]), np.datetime64(window[-1]), color=study.PALETTE["light_gray"], zorder=0)
        ax.text(
            np.datetime64(window[0]) + np.timedelta64(5, "D"),
            0.86,
            "Published\nwindow",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=8,
            color="#334155",
        )
    ax.annotate(f"{total[-1]:+,.0f} bps", (days[-1], total[-1]), xytext=(6, 0), textcoords="offset points", va="center")
    ax.set_xlim(days[0], days[-1] + np.timedelta64(36, "D"))
    ax.set_ylabel("Cumulative net PnL (bps)")
    ax.set_title(f"Study F timed_hybrid on {len(days)} unused days (1.0 bps taker, 0.0 bps maker)", loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _evaluate_to_file(cfg: Mapping[str, Any], window: Sequence[str], work: Path, target: Path) -> str:
    t0 = time.perf_counter()
    result = evaluate_window(cfg, window, work)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    partial.write_text(json.dumps(result), encoding="utf-8")
    partial.replace(target)
    return f"window {window[0]} {time.perf_counter() - t0:.0f}s"


def run(cfg: Mapping[str, Any], windows: Sequence[Sequence[str]], work: Path, results_dir: Path, workers: int) -> None:
    """Prepare days and evaluate windows in time order, dropping ticks that no later window needs."""
    symbols = [str(s) for s in cfg["study_f_dislocation_alpha"]["symbols"]]
    todo = [w for w in windows if not (results_dir / f"{w[0]}.json").is_file()]
    days = sorted({day for window in todo for day in window})
    for leftover in (work / "ticks").glob("*_*"):  # ticks of an interrupted run that no open window needs
        if leftover.name.rsplit("_", 1)[1] not in days:
            shutil.rmtree(leftover)
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context, max_tasks_per_child=8) as pool:
        prepared: dict[str, list[concurrent.futures.Future[str]]] = {}
        running: dict[concurrent.futures.Future[str], Sequence[str]] = {}
        waiting = list(todo)
        while waiting or running:
            first_needed = min(w[0] for w in [*waiting, *running.values()])
            for day in days:
                if day in prepared or day < first_needed:
                    continue
                if sum(1 for d in prepared if d >= first_needed) >= DEV_DAYS + HOLDOUT_DAYS + 3:
                    break
                prepared[day] = [pool.submit(prepare_symbol_day, cfg, s, day, work) for s in symbols]
            for window in list(waiting):
                if all(d in prepared and all(f.done() for f in prepared[d]) for d in window):
                    for day in window:
                        for future in prepared[day]:
                            future.result()
                    target = results_dir / f"{window[0]}.json"
                    running[pool.submit(_evaluate_to_file, cfg, list(window), work, target)] = window
                    waiting.remove(window)
            done = [f for f in running if f.done()]
            for future in done:
                print(future.result(), flush=True)
                del running[future]
            if done:
                keep_from = min((w[0] for w in [*waiting, *running.values()]), default="9999")
                for day in [d for d in prepared if d < keep_from]:
                    for symbol in symbols:
                        shutil.rmtree(_tick_dir(work, symbol, day), ignore_errors=True)
            time.sleep(0.5)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=study.REPO_ROOT / "configs" / "study.yaml")
    parser.add_argument("--work-dir", type=Path, default=study.REPO_ROOT / "data" / "processed" / "study_f_replication")
    parser.add_argument("--output", type=Path, default=study.REPO_ROOT / "docs" / "study_f_replication.json")
    parser.add_argument("--figure", type=Path, default=study.REPO_ROOT / "docs" / "figures" / "study_f_replication.png")
    parser.add_argument("--first-window", default=FIRST_WINDOW)
    parser.add_argument("--last-day", default=LAST_DAY)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    windows = make_windows(args.first_window, args.last_day)
    results_dir = args.work_dir / "windows"
    run(copy.deepcopy(cfg), windows, args.work_dir, results_dir, args.workers)
    results = [json.loads((results_dir / f"{w[0]}.json").read_text(encoding="utf-8")) for w in windows]
    report = build_report(cfg, results)
    report["config_sha256"] = hashlib.sha256(args.config.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    published = [[*r["full"]["dev_dates"], *r["full"]["holdout_dates"]] for r in cfg["regimes"].values()]
    if report["primary_net_bps_by_day"]:
        plot_report(report, published, args.figure)
    print(json.dumps(report["replication"].get(report["primary_cell"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
