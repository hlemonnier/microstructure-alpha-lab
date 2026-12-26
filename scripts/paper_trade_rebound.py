"""Paper trading of Study G on live Binance USD-M prices. It never sends an order and needs no account or API key.

Every minute, for each coin: read the last one-minute bars. When the 15-minute log return is -300 bps or lower and no
position is open, buy 10,000 USD on paper by walking the live order book, then sell 15 minutes later the same way.
Fees are 5 bps per side and funding is charged. The study measures its fills on trades that others made. This program
measures the real delay and the real book at the moment of the signal.

Commands:
  run       trade on paper for --hours, then stop once every position is closed
  report    summarize the closed trades and compare them with the archived bars of the same days

Only the standard library is needed to run. `report` also needs the packages of this repository.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

BASE_URL = "https://fapi.binance.com"
MAIN_COIN = "SOLUSDT"
OTHER_COINS = ("BTC", "ETH", "XRP", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BNB", "DOT", "BCH", "TRX")
COINS = (MAIN_COIN, *(f"{coin}USDT" for coin in OTHER_COINS))
LOOKBACK_MINUTES, FALL_BPS, HOLD_MINUTES = 15, 300.0, 15
NOTIONAL_USD, FEE_BPS = 10_000.0, 5.0
MINUTE_MS = 60_000

Levels = Sequence[tuple[float, float]]


class Market(Protocol):
    def closes(self, coin: str, count: int) -> list[tuple[int, float]]:
        """Open time and last price of the latest bars, oldest first. The last bar can be unfinished."""

    def book(self, coin: str) -> tuple[Levels, Levels]:
        """Bids and asks as (price, quantity), best first."""

    def funding_bps(self, coin: str, start_ms: int, end_ms: int) -> float:
        """Funding that a long position pays after `start_ms` and up to `end_ms`."""


class BinanceFutures:
    def __init__(self, base_url: str = BASE_URL) -> None:
        self.base_url = base_url

    def _get(self, path: str, **params: Any) -> Any:
        url = f"{self.base_url}{path}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=10) as response:
            return json.load(response)

    def closes(self, coin: str, count: int) -> list[tuple[int, float]]:
        rows = self._get("/fapi/v1/klines", symbol=coin, interval="1m", limit=count)
        return [(int(row[0]), float(row[4])) for row in rows]

    def book(self, coin: str) -> tuple[Levels, Levels]:
        answer = self._get("/fapi/v1/depth", symbol=coin, limit=500)
        bids, asks = ([(float(price), float(qty)) for price, qty in answer[side]] for side in ("bids", "asks"))
        return bids, asks

    def funding_bps(self, coin: str, start_ms: int, end_ms: int) -> float:
        rows = self._get("/fapi/v1/fundingRate", symbol=coin, startTime=start_ms + 1, endTime=end_ms)
        return sum(float(row["fundingRate"]) for row in rows) * 1e4


def buy(asks: Levels, usd: float) -> tuple[float, float] | None:
    """Average price and quantity bought for `usd`, or None when the book is too thin."""
    left, bought = usd, 0.0
    for price, qty in asks:
        taken = min(left, price * qty)
        bought += taken / price
        left -= taken
        if left <= 0.0:
            return usd / bought, bought
    return None


def sell(bids: Levels, qty: float) -> float | None:
    """Average price received for `qty`, or None when the book is too thin."""
    left, received = qty, 0.0
    for price, available in bids:
        taken = min(left, available)
        received += taken * price
        left -= taken
        if left <= 0.0:
            return received / qty
    return None


class PaperTrader:
    """One call to `tick` per minute. Everything needed to restart is in `state.json`."""

    def __init__(
        self, market: Market, folder: Path, clock: Callable[[], float] = time.time, fall_bps: float = FALL_BPS
    ) -> None:
        self.market, self.folder, self.clock = market, folder, clock
        folder.mkdir(parents=True, exist_ok=True)
        self.state: dict[str, Any] = {
            "fall_bps": fall_bps,
            "open": {},
            "last_signal_ms": {},
            "minutes_run": {},
            "errors_by_coin": {},
            "last_error": None,
        }
        if self._state_path.is_file():
            self.state = json.loads(self._state_path.read_text(encoding="utf-8"))

    @property
    def _state_path(self) -> Path:
        return self.folder / "state.json"

    def _now_ms(self) -> int:
        return int(self.clock() * 1000)

    def tick(self, *, accept_new: bool = True) -> None:
        with concurrent.futures.ThreadPoolExecutor(len(COINS)) as pool:
            jobs = {coin: pool.submit(self._visit, coin, accept_new) for coin in COINS}
        failed = 0
        for coin, job in jobs.items():
            if (error := job.exception()) is not None:
                failed += 1
                self.state["errors_by_coin"][coin] = self.state["errors_by_coin"].get(coin, 0) + 1
                self.state["last_error"] = {"at_ms": self._now_ms(), "coin": coin, "error": repr(error)}
        if failed < len(COINS):
            day = _utc(self._now_ms())[:10]
            self.state["minutes_run"][day] = self.state["minutes_run"].get(day, 0) + 1
        partial = self._state_path.with_suffix(".partial")
        partial.write_text(json.dumps(self.state, indent=1, sort_keys=True), encoding="utf-8")
        partial.replace(self._state_path)
        if failed == len(COINS):
            raise ConnectionError(f"No coin could be read: {self.state['last_error']['error']}")

    def _visit(self, coin: str, accept_new: bool) -> None:
        position = self.state["open"].get(coin)
        if position is not None:
            # Counted from the signal: counted from the entry, the delay would push the sale to the next tick.
            if self._now_ms() >= position["signal_ms"] + HOLD_MINUTES * MINUTE_MS:
                self._close(coin, position)
            return
        signal = self._signal(coin) if accept_new else None
        if signal is not None:
            self._open(coin, *signal)

    def _signal(self, coin: str) -> tuple[int, float] | None:
        """Close time and return of the bar that has just ended, if it fires the rule."""
        now = self._now_ms()
        closed_at = now - now % MINUTE_MS
        bars = [bar for bar in self.market.closes(coin, LOOKBACK_MINUTES + 3) if bar[0] + MINUTE_MS <= closed_at]
        wanted = [closed_at - MINUTE_MS * (LOOKBACK_MINUTES + 1 - i) for i in range(LOOKBACK_MINUTES + 1)]
        if [time_ms for time_ms, _ in bars[-len(wanted) :]] != wanted:
            raise ValueError(f"{coin}: the bar that closed at {_utc(closed_at)} is not available yet")
        change = math.log(bars[-1][1] / bars[-len(wanted)][1]) * 1e4
        last = self.state["last_signal_ms"].get(coin, 0)
        # The study allows a new signal only from the bar after the exit on.
        if change > -self.state["fall_bps"] or closed_at < last + (HOLD_MINUTES + 1) * MINUTE_MS:
            return None
        return closed_at, change

    def _open(self, coin: str, signal_ms: int, change_bps: float) -> None:
        bids, asks = self.market.book(coin)
        entry_ms = self._now_ms()
        filled = buy(asks, NOTIONAL_USD)
        self.state["last_signal_ms"][coin] = signal_ms
        record = {
            "coin": coin,
            "signal_ms": signal_ms,
            "fall_bps": round(change_bps, 2),
            "entry_ms": entry_ms,
            "entry_spread_bps": round((asks[0][0] / bids[0][0] - 1.0) * 1e4, 3),
        }
        if filled is None:
            self._write(record | {"status": "not filled"})
            return
        price, qty = filled
        self.state["open"][coin] = record | {"entry_price": price, "qty": qty}

    def _close(self, coin: str, position: dict[str, Any]) -> None:
        # A funding outage delays accounting, not the sale. tick() persists this
        # fill even on failure, so the next process uses the same book and cutoff.
        if "exit_ms" not in position:
            bids, _ = self.market.book(coin)
            exit_ms = self._now_ms()
            price = sell(bids, position["qty"])
            if price is None:
                raise ValueError(f"{coin}: the book is too thin to sell, retrying next minute")
            position.update(exit_ms=exit_ms, exit_price=price)
        exit_ms = position["exit_ms"]
        gross = (position["exit_price"] / position["entry_price"] - 1.0) * 1e4
        funding = self.market.funding_bps(coin, position["entry_ms"], exit_ms)
        self._write(
            position
            | {
                "status": "closed",
                "gross_bps": round(gross, 3),
                "funding_bps": round(funding, 3),
                "net_bps": round(gross - funding - 2.0 * FEE_BPS, 3),
            }
        )
        del self.state["open"][coin]

    def _write(self, record: dict[str, Any]) -> None:
        with (self.folder / "trades.jsonl").open("a", encoding="utf-8") as ledger:
            ledger.write(json.dumps(record, sort_keys=True) + "\n")


def read_trades(folder: Path) -> list[dict[str, Any]]:
    """Trades in signal order. A crash between the two files can repeat a trade, so the first record wins."""
    path = folder / "trades.jsonl"
    trades: dict[tuple[str, int], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        record = json.loads(line)
        trades.setdefault((record["coin"], record["signal_ms"]), record)
    return sorted(trades.values(), key=lambda t: (t["signal_ms"], t["coin"]))


def summarize(trades: Sequence[dict[str, Any]]) -> dict[str, Any]:
    closed = [t for t in trades if t["status"] == "closed"]
    if not closed:
        return {"trades": 0}
    count = len(closed)
    return {
        "trades": count,
        "days": len({t["signal_ms"] // (1_440 * MINUTE_MS) for t in closed}),
        "net_bps_per_trade": round(sum(t["net_bps"] for t in closed) / count, 2),
        "net_bps_total": round(sum(t["net_bps"] for t in closed), 1),
        "winners": sum(t["net_bps"] > 0.0 for t in closed),
        "median_entry_delay_s": statistics.median(t["entry_ms"] - t["signal_ms"] for t in closed) / 1000,
        "median_entry_spread_bps": statistics.median(t["entry_spread_bps"] for t in closed),
    }


def compare_with_archives(
    trades: Sequence[dict[str, Any]], state: dict[str, Any], raw: Path, last_day: str
) -> dict[str, Any]:
    """Signals in the archived bars that the live run caught or missed, and the return that bars give for each."""
    import run_rebound_study as study

    first_day = min(state["minutes_run"])
    before = study.utc_day(study.epoch_ms(first_day) - study.DAY_MS)
    rule = study.Trigger(LOOKBACK_MINUTES, state["fall_bps"])
    archives = study.Archives(raw)
    live = {(t["coin"], t["signal_ms"]): t for t in trades if t["status"] == "closed"}
    missed, gaps = [], []
    for coin in COINS:
        bars = study.read_bars(archives.fetch(study.period_keys("klines", coin, before, last_day, interval="1m")))
        signals = study.signal_bars(bars, rule)
        for closed_at, gross in zip(bars.ts_ms[signals] + MINUTE_MS, study.bar_returns(bars, signals), strict=True):
            if closed_at < study.epoch_ms(first_day):
                continue
            trade = live.get((coin, int(closed_at)))
            if trade is None:
                missed.append([coin, _utc(int(closed_at)), round(float(gross) - 2.0 * FEE_BPS, 1)])
            else:
                gaps.append(trade["gross_bps"] - float(gross))
    return {
        "period": [first_day, last_day],
        "caught": len(gaps),
        "missed_coin_time_net_bps": missed,
        "live_minus_bars_bps_per_trade": round(sum(gaps) / len(gaps), 2) if gaps else None,
    }


def report(folder: Path, raw: Path, last_day: str | None) -> dict[str, Any]:
    trades = read_trades(folder)
    state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    result: dict[str, Any] = {
        "main_coin": summarize([t for t in trades if t["coin"] == MAIN_COIN]),
        "all_coins": summarize(trades),
        "open": sorted(coin for coin, position in state["open"].items() if "exit_ms" not in position),
        "pending_funding": sorted(coin for coin, position in state["open"].items() if "exit_ms" in position),
        "minutes_run_by_day": state["minutes_run"],
        "errors_by_coin": state["errors_by_coin"],
        "last_error": state["last_error"],
    }
    if last_day is not None:
        result["against_archives"] = compare_with_archives(trades, state, raw, last_day)
    return result


def _utc(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ms / 1000))


def run(
    trader: PaperTrader,
    until_ms: int,
    pause_ms: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Tick just after every minute. True when the run is over, False when it stops at `pause_ms` to be resumed.

    New positions stop early enough for the last one to close by `until_ms`. A pause leaves positions open.
    """
    last_entry_ms = until_ms - (HOLD_MINUTES + 2) * MINUTE_MS
    while True:
        now_ms = trader.clock() * 1000
        accept_new = now_ms < last_entry_ms
        if now_ms >= until_ms or not (accept_new or trader.state["open"]):
            return True
        if pause_ms is not None and now_ms >= pause_ms:
            return False
        try:
            trader.tick(accept_new=accept_new)
        except ConnectionError as error:
            print(_utc(int(now_ms)), error, flush=True)
        sleep(60.0 - trader.clock() % 60.0 + 0.5)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="trade on paper")
    runner.add_argument("--hours", type=float, default=24.0)
    reader = commands.add_parser("report", help="summarize the trades")
    reader.add_argument("--last-day", help="last archived day (YYYY-MM-DD) to compare with")
    reader.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    for command in (runner, reader):
        command.add_argument("--folder", type=Path, default=Path("artifacts/paper_rebound"))
    args = parser.parse_args(argv)
    if args.command == "run":
        if not math.isfinite(args.hours * 3_600_000) or args.hours <= 0:
            runner.error("--hours must be finite and positive")
        run(PaperTrader(BinanceFutures(), args.folder), int((time.time() + args.hours * 3_600) * 1000))
    else:
        if not (args.folder / "state.json").is_file():
            reader.error(f"No state.json in {args.folder}. Use --folder to select an existing paper run.")
        print(json.dumps(report(args.folder, args.raw_dir, args.last_day), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
