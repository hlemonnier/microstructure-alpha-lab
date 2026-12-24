from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml
from test_market_study import _populate_synthetic_binance_vision_cache

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def replication(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    for name in ("replicate_study_f", "run_market_study"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import replicate_study_f

    return replicate_study_f


def test_windows_hold_out_each_day_once_and_contain_the_published_ones(replication: ModuleType) -> None:
    windows = replication.make_windows()
    holdouts = [day for window in windows for day in window[replication.DEV_DAYS :]]
    assert len(windows) == 104
    assert len(holdouts) == len(set(holdouts)) == 312
    cfg = yaml.safe_load((REPO_ROOT / "configs/study.yaml").read_text())
    for regime in cfg["regimes"].values():
        assert regime["full"]["dev_dates"] + regime["full"]["holdout_dates"] in windows


def test_cached_window_matches_the_study_on_the_same_archives(
    replication: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = replication.make_windows()[0]
    source, processed, work = tmp_path / "source", tmp_path / "processed", tmp_path / "work"
    cfg = yaml.safe_load((REPO_ROOT / "configs/study.yaml").read_text())
    cfg["study_f_dislocation_alpha"]["candidate_thresholds_bps"] = [0.05, 0.1]
    symbols = cfg["universe"]["symbols"]
    _populate_synthetic_binance_vision_cache(source, window, symbols)

    def _fetch(key: str, root: Path) -> tuple[Path, bool]:
        (root / key).parent.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(source / key, root / key)), True

    monkeypatch.setattr(replication, "download_key_with_status", _fetch)
    replication.study.build_or_load_daily_caches(cfg, dates=window, raw_root=source, processed_root=processed)
    regimes = {"window": {"label": "", "dev_dates": window[:7], "holdout_dates": window[7:]}}
    expected = replication.study.run_study_f_dislocation_alpha(
        cfg, raw_root=source, processed_root=processed, regimes=regimes
    )["regimes"]["window"]

    for day in window:
        for symbol in symbols:
            replication.prepare_symbol_day(cfg, symbol, day, work)
    assert not any((work / "raw").iterdir())  # archives are dropped once parsed
    result = replication.evaluate_window(cfg, window, work)

    assert result["selected_threshold_bps"] == expected["selected_threshold_bps"]
    port, reference = (r["holdout_modes"]["timed_hybrid"]["taker_1.0_maker_+0.0"] for r in (result, expected))
    assert port["total_trades"] > 0
    assert port["hourly_pnl_bps"] == reference["hourly_pnl_bps"]
    assert port["hourly_hac"] == reference["hourly_hac"]


def test_packed_columns_return_the_original_values(replication: ModuleType) -> None:
    pack = replication.PackedColumn.pack
    prices = np.asarray([float(text) for text in ("39567.1", "0.0001", "102.35", "7", "39567.1")])
    packed = pack(prices)
    assert packed.counts.dtype == np.uint32
    np.testing.assert_array_equal(packed[:], prices)
    assert packed[2] == 102.35

    times = np.asarray([1_706_000_000_044, 1_706_000_000_044, 1_706_000_000_050], dtype=np.int64)
    packed = pack(times)
    assert int(packed[2]) == times[2]
    wanted = np.asarray([0, *times, times[-1] + 1, 2**62], dtype=np.int64)
    for side in ("left", "right"):
        np.testing.assert_array_equal(
            np.searchsorted(packed, wanted, side=side), np.searchsorted(times, wanted, side=side)
        )
        assert int(np.searchsorted(packed, times[1], side=side)) == np.searchsorted(times, times[1], side=side)

    for unpackable in (np.asarray([1.0 / 3.0]), np.asarray([-1.0]), np.asarray([1e10]), np.asarray([True])):
        assert pack(unpackable) is None


def test_report_keeps_published_days_out_of_the_replication(replication: ModuleType, tmp_path: Path) -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/study.yaml").read_text())

    def _window(first: str, pnl: float) -> dict[str, object]:
        """One trade a day, booked in the first hour, and one last fill just after the final midnight."""
        days = next(w for w in replication.make_windows() if w[0] == first)[replication.DEV_DAYS :]
        start = int(np.datetime64(days[0], "h").astype(int))
        daily = dict(zip(days, (pnl, 2.0 * pnl, 5.0 * pnl), strict=True))
        port = {
            "hourly_epochs": [start, start + 24, start + 48, start + 72],
            "hourly_pnl_bps": [pnl, 2.0 * pnl, 4.0 * pnl, pnl],
            "daily_pnl_bps": daily,
            "per_symbol": {"BTCUSDT": {"daily_trade_counts": dict.fromkeys(days, 1), "daily_pnl_bps": daily}},
        }
        return {
            "holdout_dates": days,
            "selected_threshold_bps": 3.0,
            "holdout_modes": {"timed_hybrid": {"taker_1.0_maker_+0.0": port}},
        }

    # The window of 2023-07-25 holds out 2023-08-01, 02 and 03. The study already used 2023-08-03.
    results = [_window("2023-08-03", 100.0), _window("2023-07-25", -10.0), _window("2023-06-01", -1.0)]
    report = json.loads(json.dumps(replication.build_report(cfg, results)))
    primary = report["replication"][report["primary_cell"]]
    assert primary["days"] == primary["trades"] == 5
    assert primary["net_bps"] == primary["net_bps_by_symbol"]["BTCUSDT"] == -8.0 - 30.0
    assert report["primary_net_bps_by_month"] == {"2023-06": -8.0, "2023-08": -30.0}
    assert list(report["primary_net_bps_by_day"]) == [
        "2023-06-08",
        "2023-06-09",
        "2023-06-10",
        "2023-08-01",
        "2023-08-02",
    ]
    assert report["published_holdout_check"][report["primary_cell"]]["net_bps"] == 800.0

    figure = tmp_path / "figures" / "replication.png"
    replication.plot_report(report, [replication.make_windows()[26]], figure)
    assert figure.stat().st_size > 0
