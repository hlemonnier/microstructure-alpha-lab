from __future__ import annotations

import csv
import gzip
import time
from pathlib import Path

import pytest

from lob_forge.data_sources import (
    iter_tardis_incremental_book_l2_csv,
    normalize_l2_row,
    validate_l2_columns,
    validate_l2_csv,
    validate_l2_row,
)


def test_l2_schema_validation_accepts_aliases_and_requires_core_fields() -> None:
    columns = ["type", "timestamp", "side", "price", "amount", "seq"]

    assert validate_l2_columns(columns, source_id="tardis") == ()
    assert "size" in validate_l2_columns(["type", "timestamp", "side", "price"], source_id="okx")


def test_l2_row_validation_normalizes_snapshot_delta_and_side() -> None:
    row = {
        "type": "snapshot",
        "timestamp": "1700000000000",
        "local_timestamp": "1700000000001",
        "side": "buy",
        "price": "100.5",
        "amount": "2.25",
        "seq": "42",
        "exchange": "tardis",
        "symbol": "BTC-USDT",
    }

    validation = validate_l2_row(row, source_id="tardis")
    normalized = normalize_l2_row(row, source_id="tardis")

    assert validation.ok
    assert normalized.event_type == "snapshot"
    assert normalized.side == "bid"
    assert normalized.price == 100.5
    assert normalized.sequence == 42
    assert normalized.venue == "tardis"


def test_bybit_replay_grade_requires_sequence_or_update_id() -> None:
    row = {
        "type": "delta",
        "timestamp": "1700000000000",
        "side": "ask",
        "price": "101",
        "qty": "1",
    }

    validation = validate_l2_row(row, source_id="bybit")

    assert not validation.ok
    assert validation.errors[-1].field == "sequence"


def test_validate_l2_csv_and_iter_tardis_handle_gzip(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv.gz"
    rows = [
        {
            "exchange": "binance-futures",
            "symbol": "BTCUSDT",
            "timestamp": "1709251200407000",
            "local_timestamp": "1709251201321737",
            "is_snapshot": "true",
            "side": "bid",
            "price": "61200.0",
            "amount": "1.25",
        },
        {
            "exchange": "binance-futures",
            "symbol": "BTCUSDT",
            "timestamp": "1709251201414000",
            "local_timestamp": "1709251201428990",
            "is_snapshot": "false",
            "side": "ask",
            "price": "61201.5",
            "amount": "0.5",
        },
    ]
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result = validate_l2_csv(path, source_id="tardis", require_sequence=False)
    parsed = list(iter_tardis_incremental_book_l2_csv(path))

    assert result.ok
    assert result.rows_checked == 2
    assert len(parsed) == 2
    assert parsed[0].event_type == "snapshot"
    assert parsed[0].side == "bid"
    assert parsed[0].venue == "binance-futures"
    assert parsed[1].event_type == "delta"
    assert parsed[1].side == "ask"
    assert parsed[1].size == 0.5


def test_timestamps_without_a_zone_are_utc(monkeypatch: pytest.MonkeyPatch) -> None:
    row = {"type": "delta", "side": "buy", "price": "100", "size": "1"}
    try:
        monkeypatch.setenv("TZ", "America/New_York")
        time.tzset()
        naive = normalize_l2_row({**row, "timestamp": "2024-03-25 00:00:00.123"})
        zoned = normalize_l2_row({**row, "timestamp": "2024-03-25T00:00:00.123Z"})
    finally:
        monkeypatch.undo()
        time.tzset()
    assert naive.exchange_timestamp == zoned.exchange_timestamp == 1_711_324_800_123
