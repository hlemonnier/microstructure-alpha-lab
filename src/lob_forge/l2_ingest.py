"""Deterministic historical L2 order-book acquisition, SHA-256 verification, and normalization."""

from __future__ import annotations

import csv
import gzip
import hashlib
import shutil
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

from lob_forge.binance_vision import iter_dates, sha256_file
from lob_forge.data_sources import (
    L2FileValidation,
    NormalizedL2Row,
    SourceDescriptor,
    get_source,
    iter_bybit_l2_csv,
    iter_bybit_orderbook_data_zip,
    iter_okx_l2_csv,
    iter_tardis_incremental_book_l2_csv,
    validate_bybit_orderbook_data_zip,
    validate_l2_csv,
)
from lob_forge.l2_replay import AtomicOrderBookReplayer, iter_l2_events
from lob_forge.l2_storage import (
    normalized_l2_csv_path,
    normalized_l2_parquet_path,
    write_normalized_l2_csv,
    write_normalized_l2_parquet,
)

SUPPORTED_HISTORICAL_L2_SOURCES: frozenset[str] = frozenset({"bybit", "tardis", "okx"})
BYBIT_ORDERBOOK_BASE_URL = "https://quote-saver.bycsi.com/orderbook"
TARDIS_DATASETS_BASE_URL = "https://datasets.tardis.dev/v1"


@dataclass(frozen=True)
class L2ArchiveRecord:
    """Provenance record for a downloaded historical L2 archive (workstation-path-free)."""

    source_id: str
    venue: str
    symbol: str
    session_date: str
    url: str
    relative_path: str
    sha256: str
    bytes: int
    archive_format: str


@dataclass(frozen=True)
class HistoricalL2ManifestEntry:
    source_id: str
    symbol: str
    session_date: str
    dataset: str
    market: str
    source_page_url: str
    direct_url: str = ""
    local_path: str = ""
    status: str = "url_required"
    sha256: str = ""
    bytes: int = 0
    rows_checked: int = 0
    normalized_path: str = ""
    notes: str = ""


@dataclass(frozen=True)
class HistoricalL2ImportResult:
    source_id: str
    symbol: str
    session_date: str
    input_path: Path
    output_path: Path
    storage_format: str
    rows_written: int
    validation: L2FileValidation


def _normalize_session_date(session_date: str | date) -> str:
    if isinstance(session_date, date):
        return session_date.isoformat()
    parsed = date.fromisoformat(str(session_date).strip())
    return parsed.isoformat()


def bybit_orderbook_archive_url(
    symbol: str,
    session_date: str | date,
    *,
    market: str = "linear",
    depth: int = 500,
) -> str:
    """Deterministic zero-auth Bybit historical multi-level L2 order-book archive URL."""
    clean_symbol = symbol.strip().upper().replace("-", "")
    if not clean_symbol:
        raise ValueError("symbol must be non-empty")
    clean_market = market.strip().lower()
    if clean_market not in {"linear", "spot", "inverse"}:
        raise ValueError(f"unsupported Bybit orderbook market: {market!r}")
    if depth <= 0:
        raise ValueError("depth must be positive")
    day = _normalize_session_date(session_date)
    return f"{BYBIT_ORDERBOOK_BASE_URL}/{clean_market}/{clean_symbol}/{day}_{clean_symbol}_ob{depth}.data.zip"


def bybit_orderbook_archive_path(
    raw_root: Path | str,
    symbol: str,
    session_date: str | date,
    *,
    depth: int = 500,
) -> Path:
    """Canonical local path under gitignored `data/raw/l2/bybit/`."""
    clean_symbol = symbol.strip().upper().replace("-", "")
    day = _normalize_session_date(session_date)
    return Path(raw_root) / "l2" / "bybit" / clean_symbol / f"{day}_{clean_symbol}_ob{depth}.data.zip"


def download_bybit_orderbook_archive(
    symbol: str,
    session_date: str | date,
    *,
    raw_root: Path | str,
    market: str = "linear",
    depth: int = 500,
    overwrite: bool = False,
    timeout_seconds: float = 180.0,
) -> L2ArchiveRecord:
    """Download and SHA-256 hash a Bybit multi-level `ob{depth}.data.zip` archive."""
    clean_symbol = symbol.strip().upper().replace("-", "")
    day = _normalize_session_date(session_date)
    url = bybit_orderbook_archive_url(clean_symbol, day, market=market, depth=depth)
    root = Path(raw_root)
    dest = bybit_orderbook_archive_path(root, clean_symbol, day, depth=depth)
    if overwrite or not dest.is_file():
        digest, size_bytes = _stream_download_with_sha256(url, dest, timeout_seconds=timeout_seconds)
    else:
        digest = sha256_file(dest)
        size_bytes = int(dest.stat().st_size)
    if not zipfile.is_zipfile(dest):
        raise ValueError(f"Downloaded Bybit archive is not a valid ZIP file: {dest.name}")
    rel_path = dest.relative_to(root).as_posix()
    return L2ArchiveRecord(
        source_id="bybit",
        venue=f"bybit-{market}",
        symbol=clean_symbol,
        session_date=day,
        url=url,
        relative_path=rel_path,
        sha256=digest,
        bytes=size_bytes,
        archive_format=f"bybit_ob{depth}_data_zip",
    )


def tardis_incremental_book_url(
    exchange: str,
    symbol: str,
    session_date: str | date,
) -> str:
    """Deterministic Tardis.dev `incremental_book_L2` URL (1st of each month is free)."""
    clean_exchange = exchange.strip().lower()
    clean_symbol = symbol.strip().upper()
    if not clean_exchange or not clean_symbol:
        raise ValueError("exchange and symbol must be non-empty")
    day = _normalize_session_date(session_date)
    yyyy, mm, dd = day.split("-")
    return f"{TARDIS_DATASETS_BASE_URL}/{clean_exchange}/incremental_book_L2/{yyyy}/{mm}/{dd}/{clean_symbol}.csv.gz"


def tardis_incremental_book_path(
    raw_root: Path | str,
    exchange: str,
    symbol: str,
    session_date: str | date,
) -> Path:
    """Canonical local path under gitignored `data/raw/l2/tardis/`."""
    clean_exchange = exchange.strip().lower()
    clean_symbol = symbol.strip().upper()
    day = _normalize_session_date(session_date)
    return Path(raw_root) / "l2" / "tardis" / clean_exchange / clean_symbol / f"{day}_{clean_symbol}.csv.gz"


def download_tardis_incremental_book_archive(
    exchange: str,
    symbol: str,
    session_date: str | date,
    *,
    raw_root: Path | str,
    overwrite: bool = False,
    timeout_seconds: float = 300.0,
) -> L2ArchiveRecord:
    """Download and SHA-256 hash a Tardis.dev free 1st-of-month `incremental_book_L2` `.csv.gz`."""
    clean_exchange = exchange.strip().lower()
    clean_symbol = symbol.strip().upper()
    day = _normalize_session_date(session_date)
    url = tardis_incremental_book_url(clean_exchange, clean_symbol, day)
    root = Path(raw_root)
    dest = tardis_incremental_book_path(root, clean_exchange, clean_symbol, day)
    if overwrite or not dest.is_file():
        digest, size_bytes = _stream_download_with_sha256(url, dest, timeout_seconds=timeout_seconds)
    else:
        digest = sha256_file(dest)
        size_bytes = int(dest.stat().st_size)
    with gzip.open(dest, "rt", encoding="utf-8") as handle:
        header = handle.readline().strip()
    if "is_snapshot" not in header or "price" not in header:
        raise ValueError(f"Unexpected Tardis incremental_book_L2 header: {header!r}")
    rel_path = dest.relative_to(root).as_posix()
    return L2ArchiveRecord(
        source_id="tardis",
        venue=clean_exchange,
        symbol=clean_symbol,
        session_date=day,
        url=url,
        relative_path=rel_path,
        sha256=digest,
        bytes=size_bytes,
        archive_format="tardis_incremental_book_l2_csv_gz",
    )


def build_historical_l2_manifest(
    *,
    source_id: str,
    symbols: Iterable[str],
    start: str,
    end: str,
    dataset: str = "order_book_l2",
    market: str = "linear",
    depth: int = 500,
    tardis_exchange: str = "binance-futures",
) -> list[HistoricalL2ManifestEntry]:
    """Build a manifest of historical L2 files with direct deterministic URLs for Bybit and Tardis."""
    source = _require_supported_source(source_id)
    page_url = source.canonical_urls[0]
    entries: list[HistoricalL2ManifestEntry] = []
    for symbol in symbols:
        normalized_symbol = symbol.strip()
        if not normalized_symbol:
            continue
        for session_date in iter_dates(start, end):
            direct_url = ""
            status = "url_required"
            notes = "Provide direct_url for manual exchange archive download."
            if source.source_id == "bybit":
                direct_url = bybit_orderbook_archive_url(
                    normalized_symbol,
                    session_date,
                    market=market if market in {"linear", "spot", "inverse"} else "linear",
                    depth=depth,
                )
                status = "url_resolved"
                notes = f"Bybit deterministic ob{depth} archive URL."
            elif source.source_id == "tardis":
                direct_url = tardis_incremental_book_url(tardis_exchange, normalized_symbol, session_date)
                status = "url_resolved"
                notes = f"Tardis {tardis_exchange} incremental_book_L2 URL (1st-of-month free)."
            entries.append(
                HistoricalL2ManifestEntry(
                    source_id=source.source_id,
                    symbol=normalized_symbol,
                    session_date=session_date,
                    dataset=dataset,
                    market=market,
                    source_page_url=page_url,
                    direct_url=direct_url,
                    status=status,
                    notes=notes,
                )
            )
    if not entries:
        raise ValueError("manifest needs at least one symbol/date entry")
    return entries


def write_historical_l2_manifest(
    entries: Iterable[HistoricalL2ManifestEntry],
    path: Path | str,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(HistoricalL2ManifestEntry.__dataclass_fields__)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in entries:
            writer.writerow(asdict(entry))
    return output_path


def read_historical_l2_manifest(path: Path | str) -> list[HistoricalL2ManifestEntry]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return [_historical_l2_manifest_entry_from_row(row) for row in csv.DictReader(handle)]


def download_historical_l2_manifest(
    manifest_path: Path | str,
    *,
    raw_root: Path | str,
    overwrite: bool = False,
) -> list[HistoricalL2ManifestEntry]:
    entries = read_historical_l2_manifest(manifest_path)
    updated: list[HistoricalL2ManifestEntry] = []
    for entry in entries:
        _require_supported_source(entry.source_id)
        if not entry.direct_url:
            updated.append(entry)
            continue
        local_path = Path(entry.local_path) if entry.local_path else _raw_manifest_path(raw_root, entry)
        if overwrite or not local_path.exists():
            _download_or_copy(entry.direct_url, local_path)
        updated.append(
            replace(
                entry,
                local_path=str(local_path),
                status="downloaded",
                sha256=sha256_file(local_path),
                bytes=int(local_path.stat().st_size),
            )
        )
    write_historical_l2_manifest(updated, manifest_path)
    return updated


def import_historical_l2_file(
    path: Path | str,
    *,
    source_id: str,
    symbol: str,
    session_date: str,
    output_root: Path | str,
    storage_format: str = "csv",
    max_validation_rows: int = 1000,
    max_import_rows: int | None = None,
    require_sequence: bool | None = None,
) -> HistoricalL2ImportResult:
    _require_supported_source(source_id)
    if storage_format not in {"csv", "parquet"}:
        raise ValueError("storage_format must be csv or parquet")
    if max_import_rows is not None and max_import_rows <= 0:
        raise ValueError("max_import_rows must be positive when provided")

    input_path = Path(path)
    validation = _validate_source_file(
        source_id=source_id,
        path=input_path,
        max_rows=max_validation_rows,
        require_sequence=require_sequence,
    )
    if not validation.ok:
        missing = ", ".join(validation.missing_columns)
        row_errors = "; ".join(
            f"row {row.row_index}: " + ", ".join(f"{issue.field}={issue.message}" for issue in row.errors)
            for row in validation.row_errors[:5]
        )
        raise ValueError(f"historical L2 validation failed missing=[{missing}] errors=[{row_errors}]")

    rows = _iter_source_rows(source_id, input_path, symbol=symbol)
    if max_import_rows is not None:
        rows = _limit_rows(rows, max_import_rows)

    def validated_rows() -> Iterator[NormalizedL2Row]:
        replayer = AtomicOrderBookReplayer()
        for event in iter_l2_events(rows):
            if any(row.symbol != symbol or row.venue != source_id for row in event):
                raise ValueError("historical L2 instrument does not match requested venue/symbol")
            replayer.apply_event(event)
            yield from event

    counted_rows = _CountingRows(validated_rows())
    if storage_format == "csv":
        output_path = normalized_l2_csv_path(output_root, venue=source_id, symbol=symbol, session_date=session_date)
        temporary_path = output_path.with_suffix(output_path.suffix + ".partial")
        try:
            write_normalized_l2_csv(counted_rows, temporary_path)
            temporary_path.replace(output_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    else:
        output_path = normalized_l2_parquet_path(
            output_root, venue=source_id, symbol=symbol, session_date=session_date
        )
        temporary_path = output_path.with_suffix(output_path.suffix + ".partial")
        try:
            write_normalized_l2_parquet(counted_rows, temporary_path)
            temporary_path.replace(output_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    return HistoricalL2ImportResult(
        source_id=source_id,
        symbol=symbol,
        session_date=session_date,
        input_path=input_path,
        output_path=output_path,
        storage_format=storage_format,
        rows_written=counted_rows.count,
        validation=replace(validation, rows_checked=counted_rows.count),
    )


def import_historical_l2_manifest(
    manifest_path: Path | str,
    *,
    output_root: Path | str,
    storage_format: str = "csv",
    max_validation_rows: int = 1000,
    max_import_rows: int | None = None,
    require_sequence: bool | None = None,
) -> list[HistoricalL2ImportResult]:
    entries = read_historical_l2_manifest(manifest_path)
    results: list[HistoricalL2ImportResult] = []
    updated: list[HistoricalL2ManifestEntry] = []
    for entry in entries:
        if not entry.local_path:
            updated.append(entry)
            continue
        result = import_historical_l2_file(
            entry.local_path,
            source_id=entry.source_id,
            symbol=entry.symbol,
            session_date=entry.session_date,
            output_root=output_root,
            storage_format=storage_format,
            max_validation_rows=max_validation_rows,
            max_import_rows=max_import_rows,
            require_sequence=require_sequence,
        )
        results.append(result)
        updated.append(
            replace(
                entry,
                status="normalized",
                rows_checked=result.validation.rows_checked,
                normalized_path=str(result.output_path),
                notes=_append_note(entry.notes, _normalized_note(result, max_import_rows=max_import_rows)),
            )
        )
    write_historical_l2_manifest(updated, manifest_path)
    return results


class _CountingRows:
    def __init__(self, rows: Iterable[NormalizedL2Row]) -> None:
        self.rows = iter(rows)
        self.count = 0

    def __iter__(self) -> _CountingRows:
        return self

    def __next__(self) -> NormalizedL2Row:
        row = next(self.rows)
        self.count += 1
        return row


def _historical_l2_manifest_entry_from_row(row: Mapping[str, str]) -> HistoricalL2ManifestEntry:
    return HistoricalL2ManifestEntry(
        source_id=row.get("source_id", ""),
        symbol=row.get("symbol", ""),
        session_date=row.get("session_date", ""),
        dataset=row.get("dataset", ""),
        market=row.get("market", ""),
        source_page_url=row.get("source_page_url", ""),
        direct_url=row.get("direct_url", ""),
        local_path=row.get("local_path", ""),
        status=row.get("status", "url_required"),
        sha256=row.get("sha256", ""),
        bytes=int(row.get("bytes") or 0),
        rows_checked=int(row.get("rows_checked") or 0),
        normalized_path=row.get("normalized_path", ""),
        notes=row.get("notes", ""),
    )


def _limit_rows(rows: Iterable[NormalizedL2Row], max_rows: int) -> Iterator[NormalizedL2Row]:
    for event in iter_l2_events(rows, max_rows=max_rows):
        yield from event


def _iter_source_rows(source_id: str, path: Path, *, symbol: str) -> Iterable[NormalizedL2Row]:
    if source_id == "okx":
        return iter_okx_l2_csv(path, default_symbol=symbol)
    if source_id == "bybit":
        if _is_bybit_orderbook_data_zip(path):
            return iter_bybit_orderbook_data_zip(path, default_symbol=symbol)
        return iter_bybit_l2_csv(path, default_symbol=symbol)
    if source_id == "tardis":
        return iter_tardis_incremental_book_l2_csv(path, default_symbol=symbol)
    raise ValueError(f"unsupported historical L2 source: {source_id}")


def _validate_source_file(
    *,
    source_id: str,
    path: Path,
    max_rows: int,
    require_sequence: bool | None,
) -> L2FileValidation:
    if source_id == "bybit" and _is_bybit_orderbook_data_zip(path):
        return validate_bybit_orderbook_data_zip(
            path,
            max_rows=max_rows,
            require_sequence=True if require_sequence is None else require_sequence,
        )
    effective_require_seq = False if source_id == "tardis" and require_sequence is None else require_sequence
    return validate_l2_csv(
        path,
        source_id=source_id,
        max_rows=max_rows,
        require_sequence=effective_require_seq,
    )


def _require_supported_source(source_id: str) -> SourceDescriptor:
    source = get_source(source_id)
    if source.source_id not in SUPPORTED_HISTORICAL_L2_SOURCES:
        raise ValueError(f"historical L2 import supports {sorted(SUPPORTED_HISTORICAL_L2_SOURCES)}")
    return source


def _is_bybit_orderbook_data_zip(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".data.zip") or ("_ob" in name and name.endswith(".zip"))


def _normalized_note(result: HistoricalL2ImportResult, *, max_import_rows: int | None) -> str:
    if max_import_rows is None:
        return f"normalized rows_written={result.rows_written}"
    return f"normalized rows_written={result.rows_written} max_import_rows={max_import_rows}"


def _append_note(existing: str, note: str) -> str:
    if not existing:
        return note
    return f"{existing} | {note}"


def _raw_manifest_path(raw_root: Path | str, entry: HistoricalL2ManifestEntry) -> Path:
    parsed = urllib.parse.urlparse(entry.direct_url)
    filename = Path(parsed.path).name or f"{entry.source_id}-{entry.symbol}-{entry.session_date}.csv"
    safe_symbol = entry.symbol.replace("/", "-").replace(":", "-")
    return Path(raw_root) / "l2" / entry.source_id / safe_symbol / entry.session_date / filename


def _stream_download_with_sha256(
    url: str,
    output_path: Path,
    *,
    timeout_seconds: float = 180.0,
) -> tuple[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + ".part")
    digest = hashlib.sha256()
    total_bytes = 0
    request = urllib.request.Request(url, headers={"User-Agent": "microstructure-alpha-lab/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response, temp_path.open("wb") as handle:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                total_bytes += len(chunk)
        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return digest.hexdigest(), total_bytes


def _download_or_copy(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parsed = urllib.parse.urlparse(url)
    temp_path = output_path.with_name(output_path.name + ".part")
    try:
        if parsed.scheme in {"", "file"}:
            source_path = Path(urllib.request.url2pathname(parsed.path)) if parsed.scheme == "file" else Path(url)
            shutil.copyfile(source_path, temp_path)
        else:
            request = urllib.request.Request(url, headers={"User-Agent": "microstructure-alpha-lab/0.1"})
            with urllib.request.urlopen(request, timeout=180.0) as response, temp_path.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)
