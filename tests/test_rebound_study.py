from __future__ import annotations

import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rebound(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    for name in ("run_rebound_study", "run_market_study"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import run_rebound_study

    return run_rebound_study


def _bars(module: ModuleType, close: np.ndarray, missing: tuple[int, ...] = ()) -> object:
    present = np.ones(close.size, dtype=bool)
    present[list(missing)] = False
    opening = np.concatenate([close[:1], close[:-1]])
    return module.Bars(np.arange(close.size) * 60_000, opening, np.minimum(opening, close), close, present)


def test_signals_fire_on_past_closes_and_never_overlap(rebound: ModuleType) -> None:
    close = np.full(200, 100.0)
    close[50:] = 96.0  # The 15-minute fall stays below -300 bps from bar 50 to bar 64.
    close[120:] = 92.0
    rule = rebound.Trigger(15, 300)
    signals = rebound.signal_bars(_bars(rebound, close), rule)
    assert signals.tolist() == [50, 120]

    changed = close.copy()
    changed[121:] = 200.0
    assert rebound.signal_bars(_bars(rebound, changed), rule).tolist() == [50, 120]
    assert rebound.signal_bars(_bars(rebound, close, missing=(50,)), rule).tolist() == [51, 120]
    # Long falls allow a new position only once the previous one is closed.
    steady = 100.0 * np.exp(-0.003 * np.arange(200))
    assert set(np.diff(rebound.signal_bars(_bars(rebound, steady), rule))) == {16}


def test_scaled_trigger_uses_the_volatility_before_the_fall(rebound: ModuleType) -> None:
    steps = np.where(np.arange(2_000) % 2, 1.0, -1.0) * 10.0
    steps[1_800] = -200.0
    close = 100.0 * np.exp(np.cumsum(steps) / 1e4)
    # Ten bps a minute is a 5-minute sigma of 22.4 bps, so the fall of about 200 bps is close to 9 sigma.
    assert rebound.signal_bars(_bars(rebound, close), rebound.Trigger(5, 8, scaled=True)).tolist() == [1_800]
    assert rebound.signal_bars(_bars(rebound, close), rebound.Trigger(5, 10, scaled=True)).size == 0


def test_walk_price_fills_along_later_trades_only(rebound: ModuleType) -> None:
    ts = np.array([1_000, 2_000, 2_000, 3_000])
    price, qty = np.array([1.0, 10.0, 20.0, 40.0]), np.array([1e9, 1.0, 1.0, 1.0])
    filled = rebound.walk_price(ts, price, qty, np.array([1_001, 2_000, 2_001, 3_001]), 40.0)
    # 10 USD at 10, 20 USD at 20 and the last 10 USD at 40.
    np.testing.assert_allclose(filled[:3], [40.0 / 2.25, 40.0 / 2.25, 40.0])
    assert np.isnan(filled[3])


def test_funding_counts_times_inside_the_position(rebound: ModuleType) -> None:
    hold = rebound.HOLD_MINUTES * 60_000
    times, rates = np.array([100, 100 + hold, 10 * hold]), np.array([1.0, 2.0, 4.0])
    assert rebound.funding_paid(times, rates, np.array([99, 100, 9 * hold - 1])).tolist() == [1.0, 2.0, 0.0]


def test_period_keys_use_daily_archives_for_an_unfinished_month(rebound: ModuleType) -> None:
    names = [Path(k).stem for k in rebound.period_keys("klines", "SOLUSDT", "2026-11-01", "2026-12-02", "1m")]
    assert names == ["SOLUSDT-1m-2026-11", "SOLUSDT-1m-2026-12-01", "SOLUSDT-1m-2026-12-02"]
    assert len(rebound.period_keys("fundingRate", "SOLUSDT", "2026-11-01", "2026-12-02")) == 1


def _write_zip(path: Path, rows: list[str], header: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(path.with_suffix(".csv").name, "\n".join([header, *rows] if header else rows) + "\n")


def test_study_runs_end_to_end_and_charges_costs(
    rebound: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each day has one fall of 4% that is recovered ten minutes later, with a spread of 2 bps."""
    monkeypatch.setattr(rebound, "PLANNED_COINS", ("BTCUSDT",))
    monkeypatch.setattr(rebound, "ADDED_COINS", ())
    monkeypatch.setattr(rebound, "DEV", ("2024-01-01", "2024-01-31"))
    monkeypatch.setattr(rebound, "TEST", ("2024-02-01", "2024-03-04"))

    def level(day: date, minute: int) -> float:
        if minute < 600:
            return 100.0
        return 96.0 if minute < 610 else 99.8 + 0.1 * (day.day % 2)

    def fake_download(key: str, root: Path) -> tuple[Path, bool]:
        path = root / key
        if path.exists():
            return path, True
        stamp = path.stem.split("-", 2)[2]
        first = date.fromisoformat(stamp if len(stamp) == 10 else f"{stamp}-01")
        month_end = (first + timedelta(days=32)).replace(day=1)
        days = [first] if len(stamp) == 10 else [first + timedelta(days=i) for i in range((month_end - first).days)]
        rows = []
        for day in days:
            start = rebound.epoch_ms(day.isoformat())
            if "klines" in key:
                closes = [level(day, m) for m in range(1_440)]
                opens = [closes[0], *closes[:-1]]
                rows += [
                    f"{start + m * 60_000},{o},{max(o, c)},{min(o, c)},{c},1,0,1,1,1,1,0"
                    for m, (o, c) in enumerate(zip(opens, closes, strict=True))
                ]
            elif "fundingRate" in key:
                rows.append(f"{start},8,0.0001")
            else:
                for m in range(1_440):
                    at, price = start + m * 60_000 + 1_500, level(day, m)
                    rows.append(f"{m},{price * 1.0001:.6f},5000,1,1,{at},false")
                    rows.append(f"{m},{price * 0.9999:.6f},5000,1,1,{at},true")
        _write_zip(path, rows, "calc_time,funding_interval_hours,last_funding_rate" if "fundingRate" in key else "")
        return path, True

    monkeypatch.setattr(rebound, "download_key_with_status", fake_download)
    output, figure = tmp_path / "out.json", tmp_path / "out.png"
    assert rebound.main(["--raw-dir", str(tmp_path / "raw"), "--output", str(output), "--figure", str(figure)]) == 0

    report = rebound.json.loads(output.read_text())
    test = report["test"]["main"]
    assert figure.stat().st_size > 0
    assert len(report["development"]["grid"]) == 35
    odd_days = sum((date(2024, 2, 1) + timedelta(days=i)).day % 2 for i in range(33))
    mean_exit = 99.8 + 0.1 * odd_days / 33
    expected = ((0.9999 * mean_exit) / (1.0001 * 96.0) - 1.0) * 1e4 - 10.0
    cell = test["cells"]["delay_1s_size_10k_fee_5.0"]
    assert cell["trades"] == test["days_with_trades"] == 33
    assert cell["net_bps_per_trade"] == pytest.approx(expected, abs=0.01)
    assert test["cells"]["delay_1s_size_10k_fee_1.7"]["net_bps_per_trade"] == pytest.approx(expected + 6.6, abs=0.01)
    assert test["funding_known_until"] == "2024-02-29"
    assert report["input"]["archives"] == len(list((tmp_path / "raw").rglob("*.zip")))
