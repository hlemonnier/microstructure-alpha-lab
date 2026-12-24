from __future__ import annotations

import csv
import gzip
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pytest

from lob_forge.data_sources import (
    iter_bybit_orderbook_data_zip,
    validate_bybit_orderbook_data_zip,
    validate_l2_csv,
)
from lob_forge.l2_ingest import (
    HistoricalL2ManifestEntry,
    build_historical_l2_manifest,
    bybit_orderbook_archive_path,
    bybit_orderbook_archive_url,
    download_historical_l2_manifest,
    download_tardis_incremental_book_archive,
    import_historical_l2_file,
    import_historical_l2_manifest,
    read_historical_l2_manifest,
    tardis_incremental_book_path,
    tardis_incremental_book_url,
    write_historical_l2_manifest,
)


def test_deterministic_bybit_and_tardis_urls_and_paths(tmp_path: Path) -> None:
    bybit_url = bybit_orderbook_archive_url("BTCUSDT", "2024-03-25")
    assert bybit_url == "https://quote-saver.bycsi.com/orderbook/linear/BTCUSDT/2024-03-25_BTCUSDT_ob500.data.zip"
    bybit_path = bybit_orderbook_archive_path(tmp_path, "BTCUSDT", "2024-03-25")
    assert bybit_path == tmp_path / "l2" / "bybit" / "BTCUSDT" / "2024-03-25_BTCUSDT_ob500.data.zip"

    tardis_url = tardis_incremental_book_url("binance-futures", "ETHUSDT", "2024-03-01")
    assert tardis_url == "https://datasets.tardis.dev/v1/binance-futures/incremental_book_L2/2024/03/01/ETHUSDT.csv.gz"
    tardis_path = tardis_incremental_book_path(tmp_path, "binance-futures", "ETHUSDT", "2024-03-01")
    assert tardis_path == tmp_path / "l2" / "tardis" / "binance-futures" / "ETHUSDT" / "2024-03-01_ETHUSDT.csv.gz"


def test_validate_l2_csv_handles_zip_archives(tmp_path: Path) -> None:
    archive_path = tmp_path / "bybit_orderbook.zip"
    payload = io.StringIO()
    writer = csv.DictWriter(
        payload,
        fieldnames=["type", "timestamp", "side", "price", "qty", "seq", "symbol"],
    )
    writer.writeheader()
    writer.writerow(
        {
            "type": "delta",
            "timestamp": "1700000000000",
            "side": "sell",
            "price": "101.25",
            "qty": "0.75",
            "seq": "42",
            "symbol": "BTCUSDT",
        }
    )
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("orderbook.csv", payload.getvalue())

    result = validate_l2_csv(
        archive_path,
        source_id="bybit",
        require_sequence=True,
    )

    assert result.ok
    assert result.rows_checked == 1


def test_build_historical_l2_manifest_resolves_bybit_and_tardis_urls() -> None:
    bybit_entries = build_historical_l2_manifest(
        source_id="bybit",
        symbols=["BTCUSDT", " ETHUSDT "],
        start="2024-03-25",
        end="2024-03-26",
    )
    assert len(bybit_entries) == 4
    assert bybit_entries[0].status == "url_resolved"
    assert bybit_entries[0].direct_url.endswith("2024-03-25_BTCUSDT_ob500.data.zip")
    assert bybit_entries[-1].symbol == "ETHUSDT"
    assert bybit_entries[-1].session_date == "2024-03-26"

    tardis_entries = build_historical_l2_manifest(
        source_id="tardis",
        symbols=["BTCUSDT"],
        start="2024-03-01",
        end="2024-03-01",
    )
    assert len(tardis_entries) == 1
    assert tardis_entries[0].status == "url_resolved"
    assert "binance-futures/incremental_book_L2/2024/03/01/BTCUSDT.csv.gz" in tardis_entries[0].direct_url

    okx_entries = build_historical_l2_manifest(
        source_id="okx",
        symbols=["BTC-USDT-SWAP"],
        start="2024-03-25",
        end="2024-03-25",
    )
    assert len(okx_entries) == 1
    assert okx_entries[0].status == "url_required"


def test_historical_l2_manifest_download_and_import(tmp_path: Path) -> None:
    source_file = tmp_path / "okx_l2.csv"
    _write_csv(
        source_file,
        [
            {
                "type": "snapshot",
                "timestamp": "1700000000000",
                "side": "buy",
                "price": "100.00",
                "amount": "1.5",
                "seq": "1",
            },
            {
                "type": "delta",
                "timestamp": "1700000000001",
                "side": "sell",
                "price": "100.25",
                "amount": "0.4",
                "seq": "2",
            },
        ],
    )
    manifest_path = tmp_path / "manifests" / "okx_manifest.csv"
    write_historical_l2_manifest(
        [
            HistoricalL2ManifestEntry(
                source_id="okx",
                symbol="BTC-USDT-SWAP",
                session_date="2023-05-16",
                dataset="order_book_l2",
                market="swap",
                source_page_url="https://www.okx.com/en-gb/historical-data",
                direct_url=str(source_file),
            )
        ],
        manifest_path,
    )

    downloaded = download_historical_l2_manifest(
        manifest_path,
        raw_root=tmp_path / "raw",
    )
    imported = import_historical_l2_manifest(
        manifest_path,
        output_root=tmp_path / "store",
    )
    manifest_entries = read_historical_l2_manifest(manifest_path)

    assert downloaded[0].status == "downloaded"
    assert Path(downloaded[0].local_path).exists()
    assert downloaded[0].bytes > 0
    assert downloaded[0].sha256
    assert len(imported) == 1
    assert imported[0].rows_written == 2
    assert imported[0].validation.ok
    assert imported[0].output_path == tmp_path / "store" / "normalized_l2" / "okx" / "BTC-USDT-SWAP" / "2023-05-16.csv"
    assert manifest_entries[0].status == "normalized"
    assert manifest_entries[0].normalized_path == str(imported[0].output_path)

    with imported[0].output_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["symbol"] == "BTC-USDT-SWAP"
    assert rows[0]["side"] == "bid"
    assert rows[1]["side"] == "ask"


def test_bybit_orderbook_data_zip_imports_to_normalized_rows(tmp_path: Path) -> None:
    archive_path = tmp_path / "2024-03-25_BTCUSDT_ob500.data.zip"
    payloads = [
        {
            "topic": "orderbook.500.BTCUSDT",
            "type": "snapshot",
            "ts": 1711324803891,
            "cts": 1711324803889,
            "data": {
                "s": "BTCUSDT",
                "b": [["67262.00", "0.697"]],
                "a": [["67262.10", "2.997"]],
                "seq": 10,
                "u": 1,
            },
        },
        {
            "topic": "orderbook.500.BTCUSDT",
            "type": "delta",
            "ts": 1711324803991,
            "cts": 1711324803988,
            "data": {
                "s": "BTCUSDT",
                "b": [["67262.00", "0"]],
                "a": [],
                "seq": 11,
                "u": 2,
            },
        },
    ]
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("2024-03-25_BTCUSDT_ob500.data", "\n".join(json.dumps(item) for item in payloads) + "\n")

    rows = list(iter_bybit_orderbook_data_zip(archive_path, default_symbol="BTCUSDT"))
    validation = validate_bybit_orderbook_data_zip(archive_path)
    imported = import_historical_l2_file(
        archive_path,
        source_id="bybit",
        symbol="BTCUSDT",
        session_date="2024-03-25",
        output_root=tmp_path / "store",
    )

    assert len(rows) == 3
    assert rows[0].event_type == "snapshot"
    assert rows[0].exchange_timestamp == 1711324803889
    assert rows[0].sequence == 10
    assert rows[0].update_id == 1
    assert rows[1].side == "ask"
    assert rows[2].event_type == "delta"
    assert rows[2].size == 0.0
    assert validation.ok
    assert validation.rows_checked == 3
    assert imported.rows_written == 3

    with imported.output_path.open(encoding="utf-8", newline="") as handle:
        output_rows = list(csv.DictReader(handle))
    assert output_rows[0]["venue"] == "bybit"
    assert output_rows[0]["symbol"] == "BTCUSDT"


def test_bybit_orderbook_import_can_be_row_capped(tmp_path: Path) -> None:
    archive_path = tmp_path / "2024-03-25_BTCUSDT_ob500.data.zip"
    payloads = [
        {
            "type": "snapshot",
            "ts": 1711324803891,
            "cts": 1711324803889,
            "data": {
                "s": "BTCUSDT",
                "b": [["67262.00", "1.223"], ["67261.90", "0.300"]],
                "a": [["67262.10", "0.500"]],
                "seq": 10,
                "u": 1,
            },
        },
        {
            "type": "delta",
            "ts": 1711324803991,
            "cts": 1711324803988,
            "data": {
                "s": "BTCUSDT",
                "b": [["67262.00", "0"]],
                "a": [["67262.20", "0.100"]],
                "seq": 11,
                "u": 2,
            },
        },
    ]
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("2024-03-25_BTCUSDT_ob500.data", "\n".join(json.dumps(item) for item in payloads) + "\n")

    imported = import_historical_l2_file(
        archive_path,
        source_id="bybit",
        symbol="BTCUSDT",
        session_date="2024-03-25",
        output_root=tmp_path / "store",
        max_import_rows=4,
    )

    assert imported.rows_written == 3
    with imported.output_path.open(encoding="utf-8", newline="") as handle:
        output_rows = list(csv.DictReader(handle))
    assert len(output_rows) == 3
    assert {row["event_type"] for row in output_rows} == {"snapshot"}


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_cut_l2_download_is_not_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A truncated `.csv.gz` still has a readable header, so only the announced length reveals the cut."""
    body = gzip.compress(b"exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount\n" * 50)

    class CutResponse(io.BytesIO):
        headers = {"Content-Length": str(len(body) + 1)}

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: CutResponse(body))
    with pytest.raises(ConnectionError, match="Incomplete download"):
        download_tardis_incremental_book_archive("binance-futures", "BTCUSDT", "2024-03-01", raw_root=tmp_path)

    manifest = write_historical_l2_manifest(
        build_historical_l2_manifest(source_id="tardis", symbols=["BTCUSDT"], start="2024-03-01", end="2024-03-01"),
        tmp_path / "manifest.csv",
    )
    with pytest.raises(ConnectionError, match="Incomplete download"):
        download_historical_l2_manifest(manifest, raw_root=tmp_path)
    assert [path.name for path in tmp_path.rglob("*") if path.is_file()] == ["manifest.csv"]
