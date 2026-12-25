from __future__ import annotations

import sys
import zipfile
from concurrent.futures import Future
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mechanism(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    for name in ("run_rebound_mechanism", "run_rebound_study", "run_market_study"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import run_rebound_mechanism

    return run_rebound_mechanism


def _bars(log_price_bps: np.ndarray) -> dict[str, object]:
    close = 100.0 * np.exp(log_price_bps / 1e4)
    opening = np.concatenate([close[:1], close[:-1]])
    flat = np.full(close.size, 1_000.0)
    return {
        "t0": 0,
        "open": opening,
        "close": close,
        "volume": flat,
        "taker_buy": 0.25 * flat,
        "ok": np.ones(close.size, bool),
    }


def _quiet_path(size: int = 2_000) -> np.ndarray:
    return np.where(np.arange(size) % 2, 5.0, 0.0)


def _archive(folder: Path, name: str, text: str) -> Path:
    path = folder / f"{name}.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}.csv", text)
    return path


def test_archives_are_read_with_and_without_a_header(mechanism: ModuleType, tmp_path: Path) -> None:
    def bar(minute: int, price: float) -> str:
        return f"{minute * 60_000},{price},{price},{price},{price + 0.5},1.0,0,900.5,3,0.4,300.25,0"

    old = _archive(tmp_path, "old", "\n".join([bar(0, 100.25), bar(1, 101.25)]))
    header = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote,ignore"
    )
    new = _archive(tmp_path, "new", "\n".join([header, bar(3, 103.25)]))
    bars = mechanism.read_klines([old, new])
    assert bars["ok"].tolist() == [True, True, False, True]  # The missing minute repeats the last close.
    assert bars["open"].tolist() == [100.25, 101.25, 101.75, 103.25]
    assert bars["volume"].tolist() == [900.5, 900.5, 0.0, 900.5]
    assert bars["taker_buy"].tolist() == [300.25, 300.25, 0.0, 300.25]

    rows = "create_time,symbol,sum_open_interest,sum_open_interest_value\n1970-01-01 00:05:00,XUSDT,1250.5,9.0"
    times, contracts = mechanism.read_open_interest([_archive(tmp_path, "metrics", rows)])
    assert times.tolist() == [300_000]
    assert contracts.tolist() == [1_250.5]


def test_events_ignore_the_future_and_wait_for_the_open_trade(mechanism: ModuleType) -> None:
    path = _quiet_path()
    path[1_600:] -= 400.0
    events = mechanism.find_events(_bars(path), -1)
    # The fall stays inside the 15-minute window for 15 bars, but the first trade is still open then.
    assert events["t"].to_list() == [1_601 * 60_000]

    changed = path.copy()
    changed[1_602:] += 900.0
    same = mechanism.find_events(_bars(changed), -1).head(1)
    features = [c for c in events.columns if not c.startswith("reversal")]
    assert same.select(features).equals(events.select(features))
    assert same["reversal"][0] > 800.0 > events["reversal"][0]


def test_rises_mirror_falls(mechanism: ModuleType) -> None:
    path = _quiet_path()
    path[1_550:] -= 50.0
    path[1_600:] -= 400.0
    path[1_610:] += 100.0
    fall = mechanism.find_events(_bars(path), -1)
    rise = mechanism.find_events(_bars(-path), 1)
    for column in ("t", "fall", "log_vol", "before45", "before24h"):
        np.testing.assert_allclose(fall[column].to_numpy(), rise[column].to_numpy())
    assert fall["before45"][0] == pytest.approx(50.0, abs=6.0)
    assert fall["push"][0] == pytest.approx(0.75)
    assert rise["push"][0] == pytest.approx(0.25)
    assert fall["reversal"][0] == pytest.approx(rise["reversal"][0], abs=5.0)


def test_open_interest_uses_no_snapshot_after_the_signal(mechanism: ModuleType) -> None:
    minute = 60_000
    times = np.arange(0, 60, 5) * minute
    contracts = np.where(times >= 30 * minute, 90.0, 100.0)
    contracts[times > 40 * minute] = 10.0
    cut = mechanism.open_interest_cut(times, contracts, np.array([40 * minute, 44 * minute, 20 * minute, 300 * minute]))
    assert cut[:2] == pytest.approx([-100.0 * np.log(0.9)] * 2)
    assert cut[2] == pytest.approx(0.0)
    assert np.isnan(cut[3])


def test_clustered_slope_matches_a_direct_computation(mechanism: ModuleType) -> None:
    rng = np.random.default_rng(1)
    day = rng.integers(0, 40, 800)
    x = np.column_stack([rng.normal(size=800), rng.normal(size=800)]) + rng.normal(size=40)[day][:, None]
    y = 0.5 * x[:, 0] - x[:, 1] + rng.normal(size=40)[day] + rng.normal(size=800)
    result = mechanism.clustered_ols(y, x, day)

    design = np.column_stack([x, np.ones(800)])
    beta = np.linalg.solve(design.T @ design, design.T @ y)
    scores = np.zeros((40, 3))
    np.add.at(scores, day, design * (y - design @ beta)[:, None])
    bread = np.linalg.inv(design.T @ design)
    error = np.sqrt((bread @ (scores.T @ scores) @ bread)[0, 0] * 40 / 39)
    assert result["slope"] == pytest.approx(beta[0])
    assert result["error"] == pytest.approx(error)
    assert result["days"] == 40
    assert result["wild_p"] < 0.01

    shifted = mechanism.clustered_ols(y + 100.0 * day, x, day, effects=day)
    assert shifted["slope"] == pytest.approx(mechanism.clustered_ols(y, x, day, effects=day)["slope"])


def test_path_rule_drops_moves_that_give_back_an_earlier_one(mechanism: ModuleType) -> None:
    events = pl.DataFrame({"before45": [120.0, 0.0, -80.0]})
    assert mechanism.path_rule(events).tolist() == [True, True, False]


def test_period_change_compares_the_same_coins(mechanism: ModuleType) -> None:
    day = mechanism.DAY_MS
    old, new = mechanism.epoch_ms("2023-01-01"), mechanism.epoch_ms("2025-01-01")
    rows = [("SOLUSDT", old + i * day, 20.0 + i % 2) for i in range(40)]
    rows += [("SOLUSDT", new + i * day, 20.0 + i % 2) for i in range(40)]
    rows += [("NEWUSDT", new + i * day, -10.0) for i in range(40)]  # A coin that only exists later.
    drops = pl.DataFrame(rows, schema=["symbol", "t", "reversal"], orient="row")
    change = mechanism.period_change(drops)
    assert change["all_coins"]["change"]["slope"] == pytest.approx(-15.25)
    assert change["coins_in_both"]["coins"] == 1
    assert change["coins_in_both"]["change"]["slope"] == pytest.approx(0.0, abs=1e-9)
    assert change["study_g_coins"]["after"]["events"] == 40


def test_a_failed_part_does_not_lose_the_others(mechanism: ModuleType) -> None:
    jobs: dict[Future[dict[str, str]], str] = {Future(): name for name in ("perp A", "perp B", "perp C")}
    for job, name in jobs.items():
        if name == "perp B":
            job.set_exception(OSError("connection lost"))
        else:
            job.set_result({name: "digest"})
    recorded: dict[str, dict[str, str]] = {}
    with pytest.raises(RuntimeError, match="1 parts failed.*perp B.*connection lost"):
        mechanism.finish(jobs, recorded.__setitem__)
    assert sorted(recorded) == ["perp A", "perp C"]


def test_fading_is_measured_inside_each_coin(mechanism: ModuleType) -> None:
    rng = np.random.default_rng(1)
    size, t0 = 400, mechanism.epoch_ms("2021-01-01")
    half = np.arange(size) // (size // 2)  # The second coin appears later and reverses less, without any trend.
    events = pl.DataFrame(
        {
            "symbol": np.where(half == 0, "OLDUSDT", "NEWUSDT"),
            "t": t0 + np.arange(size) * mechanism.DAY_MS,
            "fall": rng.uniform(300, 500, size),
            "log_vol": rng.normal(4.0, 0.3, size),
            "btc": rng.normal(100.0, 50.0, size),
            "reversal": np.where(half == 0, 30.0, 0.0) + rng.normal(0.0, 1.0, size),
        }
    )
    assert abs(mechanism.fading(events)["per_year"]["slope"]) < 1.5
