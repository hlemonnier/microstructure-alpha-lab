from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
START_MS = 1_700_000_040_000  # A whole minute.
MINUTE_MS = 60_000


@pytest.fixture
def paper(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    for name in ("paper_trade_rebound", "run_rebound_study", "run_market_study"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import paper_trade_rebound

    monkeypatch.setattr(paper_trade_rebound, "COINS", ("SOLUSDT",))
    return paper_trade_rebound


class FakeMarket:
    """Bars from a list of closes, with a clock that the test moves and a book 1 bps wide on each side."""

    def __init__(self, closes: np.ndarray, *, depth: float = 1e6, latency_ms: int = 0) -> None:
        self.values, self.depth, self.latency_ms = closes, depth, latency_ms
        self.now_ms, self.down = START_MS, False

    def clock(self) -> float:
        return self.now_ms / 1000

    def sleep(self, seconds: float) -> None:
        self.now_ms += round(seconds * 1000)

    def closes(self, coin: str, count: int) -> list[tuple[int, float]]:
        self.now_ms += self.latency_ms
        if self.down:
            raise ConnectionError("down")
        current = (self.now_ms - START_MS) // MINUTE_MS
        return [
            (START_MS + i * MINUTE_MS, float(self.values[i])) for i in range(max(0, current - count + 1), current + 1)
        ]

    def book(self, coin: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        self.now_ms += self.latency_ms
        price = float(self.values[(self.now_ms - START_MS) // MINUTE_MS - 1])
        return [(price * 0.9999, self.depth)], [(price * 1.0001, self.depth)]

    def funding_bps(self, coin: str, start_ms: int, end_ms: int) -> float:
        return 0.5


def _run(paper: ModuleType, market: FakeMarket, folder: Path, minutes: int, **options: float) -> list[dict]:
    trader = paper.PaperTrader(market, folder, market.clock, **options)
    assert paper.run(trader, market.now_ms + minutes * MINUTE_MS, sleep=market.sleep)
    return paper.read_trades(folder)


def test_live_loop_takes_the_signals_of_the_study(paper: ModuleType, tmp_path: Path) -> None:
    import run_rebound_study as study

    assert (paper.LOOKBACK_MINUTES, paper.FALL_BPS) == (15, 300.0)
    assert (paper.HOLD_MINUTES, paper.FEE_BPS) == (study.HOLD_MINUTES, study.FEE_BPS)
    closes = 100.0 * np.exp(np.cumsum(np.random.default_rng(3).normal(0.0, 0.006, 1_500)))
    market = FakeMarket(closes)
    market.now_ms += 20 * MINUTE_MS + 500
    trades = _run(paper, market, tmp_path, 1_400)

    times = START_MS + np.arange(closes.size) * MINUTE_MS
    bars = study.Bars(times, closes, closes, closes, np.ones(closes.size, dtype=bool))
    expected = times[study.signal_bars(bars, study.Trigger(15, 300))] + MINUTE_MS
    expected = expected[(expected >= START_MS + 20 * MINUTE_MS) & (expected < START_MS + 1_403 * MINUTE_MS)]
    assert len(trades) > 20
    assert [t["signal_ms"] for t in trades] == expected.tolist()
    assert {t["exit_ms"] - t["entry_ms"] for t in trades} == {15 * MINUTE_MS}


def test_trade_pays_spread_fees_and_funding(paper: ModuleType, tmp_path: Path) -> None:
    closes = np.full(80, 100.0)
    closes[30:40], closes[40:] = 96.0, 98.0
    market = FakeMarket(closes, latency_ms=700)
    market.now_ms += 20 * MINUTE_MS + 500
    (trade,) = _run(paper, market, tmp_path, 50)
    gross = (98.0 * 0.9999 / (96.0 * 1.0001) - 1.0) * 1e4
    assert trade["signal_ms"] == START_MS + 31 * MINUTE_MS
    assert trade["entry_ms"] - trade["signal_ms"] == 500 + 2 * 700
    assert trade["exit_ms"] - trade["signal_ms"] == 15 * MINUTE_MS + 500 + 700  # Not one minute later.
    assert trade["net_bps"] == pytest.approx(gross - 10.0 - 0.5, abs=0.01)
    assert paper.summarize([trade])["net_bps_per_trade"] == pytest.approx(trade["net_bps"], abs=0.01)


def test_restart_keeps_the_open_position_and_outages_are_counted(paper: ModuleType, tmp_path: Path) -> None:
    closes = np.full(80, 100.0)
    closes[30:] = 96.0
    market = FakeMarket(closes)
    market.now_ms += 31 * MINUTE_MS + 500
    paper.PaperTrader(market, tmp_path, market.clock).tick()
    market.now_ms += 5 * MINUTE_MS
    market.down = True
    restarted = paper.PaperTrader(market, tmp_path, market.clock)
    restarted.tick()  # An open position waits for its exit and needs no bars.
    assert list(restarted.state["open"]) == ["SOLUSDT"]
    market.now_ms += 10 * MINUTE_MS
    restarted.tick()
    assert restarted.state["open"] == {} and len(paper.read_trades(tmp_path)) == 1
    with pytest.raises(ConnectionError, match="No coin"):
        restarted.tick()
    assert restarted.state["errors_by_coin"] == {"SOLUSDT": 1}
    assert sum(restarted.state["minutes_run"].values()) == 3


def test_run_stops_in_time_and_opens_nothing_it_cannot_close(paper: ModuleType, tmp_path: Path) -> None:
    closes = 100.0 * np.exp(-0.004 * np.arange(200))
    market = FakeMarket(closes)
    market.now_ms += 20 * MINUTE_MS + 500
    end = market.now_ms + 60 * MINUTE_MS
    trades = _run(paper, market, tmp_path, 60)
    assert trades and all(t["status"] == "closed" and t["exit_ms"] <= end for t in trades)
    assert market.now_ms <= end + MINUTE_MS


def test_paused_run_resumes_with_its_open_position(paper: ModuleType, tmp_path: Path) -> None:
    closes = np.full(80, 100.0)
    closes[30:] = 96.0
    market = FakeMarket(closes)
    market.now_ms += 20 * MINUTE_MS + 500
    end, pause = market.now_ms + 50 * MINUTE_MS, market.now_ms + 15 * MINUTE_MS
    assert not paper.run(paper.PaperTrader(market, tmp_path, market.clock), end, pause, market.sleep)
    assert paper.read_trades(tmp_path) == []
    assert paper.run(paper.PaperTrader(market, tmp_path, market.clock), end, sleep=market.sleep)
    (trade,) = paper.read_trades(tmp_path)
    assert trade["exit_ms"] - trade["signal_ms"] == 15 * MINUTE_MS + 500


def test_book_walk_uses_each_level_and_reports_a_thin_book(paper: ModuleType, tmp_path: Path) -> None:
    price, qty = paper.buy([(10.0, 1.0), (20.0, 5.0)], 30.0)
    assert (price, qty) == (15.0, 2.0)
    assert paper.sell([(9.0, 1.0), (8.0, 5.0)], 2.0) == 8.5
    assert paper.buy([(10.0, 1.0)], 30.0) is None
    closes = np.full(80, 100.0)
    closes[30:] = 96.0
    market = FakeMarket(closes, depth=1.0)
    market.now_ms += 20 * MINUTE_MS + 500
    (trade,) = _run(paper, market, tmp_path, 50)
    assert trade["status"] == "not filled"
    assert paper.summarize([trade]) == {"trades": 0}
