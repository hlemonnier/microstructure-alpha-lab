"""Single-pass vectorized Binance Vision ingestion and causal microstructure features.

All feature computations at decision time ``d`` strictly use quotes and trades
with timestamp ``t < d`` (half-open lookback windows ``[d - W, d)``).
Cross-asset and Spot-Perp joins enforce ``peer_ts < d - delay_ms`` so mutating
any raw quote or trade at ``t >= d`` leaves every feature at ``d`` invariant.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from lob_forge.label_math import exact_label_array

CSV_BLOCK_BYTES = 1 << 27

BOOK_TICKER_COLUMNS: tuple[str, ...] = (
    "update_id",
    "best_bid_price",
    "best_bid_qty",
    "best_ask_price",
    "best_ask_qty",
    "transaction_time",
    "event_time",
)

FUTURES_AGG_TRADE_COLUMNS: tuple[str, ...] = (
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
)

SPOT_AGG_TRADE_COLUMNS: tuple[str, ...] = (
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
    "is_best_match",
)

FUTURES_TRADE_COLUMNS: tuple[str, ...] = (
    "id",
    "price",
    "qty",
    "quote_qty",
    "time",
    "is_buyer_maker",
)

SPOT_TRADE_COLUMNS: tuple[str, ...] = (
    "id",
    "price",
    "qty",
    "quote_qty",
    "time",
    "is_buyer_maker",
    "is_best_match",
)

OFI_WINDOWS_MS: tuple[tuple[str, int], ...] = (
    ("ofi_100ms", 100),
    ("ofi_200ms", 200),
    ("ofi_500ms", 500),
    ("ofi_1s", 1_000),
    ("ofi_5s", 5_000),
    ("ofi_15s", 15_000),
    ("ofi_60s", 60_000),
)

TFI_WINDOWS_MS: tuple[tuple[str, int], ...] = (
    ("tfi_200ms", 200),
    ("tfi_1s", 1_000),
    ("tfi_5s", 5_000),
    ("tfi_15s", 15_000),
)

RETURN_WINDOWS_MS: tuple[tuple[str, int], ...] = (
    ("ret_1s_bps", 1_000),
    ("ret_5s_bps", 5_000),
    ("ret_15s_bps", 15_000),
    ("ret_60s_bps", 60_000),
)

BASE_FEATURE_COLS: tuple[str, ...] = (
    "spread_bps",
    "top_imbalance",
    "microprice_dev_bps",
    "log_top_notional",
    "quote_age_ms",
    "quote_updates_1s",
    "bid_age_ms",
    "ask_age_ms",
    "ofi_100ms",
    "ofi_200ms",
    "ofi_500ms",
    "ofi_1s",
    "ofi_5s",
    "ofi_15s",
    "ofi_60s",
    "tfi_200ms",
    "tfi_1s",
    "tfi_5s",
    "tfi_15s",
    "trade_intensity_1s",
    "signed_trade_vol_ratio_1s",
    "vwap_dev_bps_1s",
    "ret_1s_bps",
    "ret_5s_bps",
    "ret_15s_bps",
    "ret_60s_bps",
    "rv_5s_bps",
    "rv_60s_bps",
    "ofi_x_imbalance",
    "ofi_x_spread_bps",
)

SPOT_FEATURE_COLS: tuple[str, ...] = (
    "spot_perp_basis_bps",
    "spot_ret_1s_bps",
    "spot_tfi_1s",
)

OFI_NORM_MODES = frozenset({"rolling_mean_depth", "signed_log", "signed_sqrt"})
OfiNormMode = Literal["rolling_mean_depth", "signed_log", "signed_sqrt"]

_MICROSECOND_THRESHOLD = 100_000_000_000_000  # 1e14 distinguishes us from ms epoch timestamps


@dataclass(frozen=True)
class QuoteTickStream:
    """Minimal raw top-of-book tick arrays sorted chronologically (ms UTC)."""

    ts_ms: NDArray[np.int64]
    bid: NDArray[np.float64]
    ask: NDArray[np.float64]
    bid_qty: NDArray[np.float64]
    ask_qty: NDArray[np.float64]
    update_id: NDArray[np.int64] | None = None

    @property
    def mid(self) -> NDArray[np.float64]:
        return 0.5 * (self.bid + self.ask)

    def __len__(self) -> int:
        return int(self.ts_ms.shape[0])


@dataclass(frozen=True)
class TradeTickStream:
    """Minimal raw aggressive trade arrays sorted chronologically (ms UTC)."""

    ts_ms: NDArray[np.int64]
    price: NDArray[np.float64]
    qty: NDArray[np.float64]
    is_sell: NDArray[np.bool_]

    def __len__(self) -> int:
        return int(self.ts_ms.shape[0])


@dataclass(frozen=True)
class ForwardTarget:
    """Exact forward execution targets aligned to a decision-time grid."""

    latency_ms: int
    horizon_ms: int
    valid: NDArray[np.bool_]
    entry_ts_ms: NDArray[np.int64]
    exit_ts_ms: NDArray[np.int64]
    entry_bid: NDArray[np.float64]
    entry_ask: NDArray[np.float64]
    exit_bid: NDArray[np.float64]
    exit_ask: NDArray[np.float64]
    mid_ret_bps: NDArray[np.float64]
    long_gross_bps: NDArray[np.float64]
    short_gross_bps: NDArray[np.float64]
    label: NDArray[np.int8] | None = None


def peer_feature_cols(prefix: str = "btc") -> tuple[str, ...]:
    return (f"{prefix}_ret_1s_bps", f"{prefix}_ofi_1s", f"{prefix}_tfi_1s")


def normalize_epoch_ms(timestamps: NDArray[np.int64]) -> NDArray[np.int64]:
    """Normalize Binance Vision epoch timestamps to milliseconds (handles Spot us timestamps)."""
    if timestamps.size == 0:
        return timestamps
    out = np.asarray(timestamps, dtype=np.int64)
    # Binance Spot switched daily archives from ms (13 digits) to us (16 digits) in 2025.
    if int(np.max(out)) >= _MICROSECOND_THRESHOLD:
        return np.where(out >= _MICROSECOND_THRESHOLD, out // 1000, out).astype(np.int64)
    return out


def _open_csv_bytes(path: Path) -> bytes:
    suffix = path.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            csv_names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV member found inside ZIP archive: {path}")
            return zf.read(csv_names[0])
    return path.read_bytes()


def _iter_csv_blocks(path: Path) -> Iterator[bytes]:
    """Yield a CSV in blocks that end on a line break. A busy bookTicker day is 3 GB of text."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            csv_names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV member found inside ZIP archive: {path}")
            with zf.open(csv_names[0]) as handle:
                yield from _split_on_lines(handle)
    else:
        with path.open("rb") as handle:
            yield from _split_on_lines(handle)


def _split_on_lines(handle: IO[bytes]) -> Iterator[bytes]:
    tail = b""
    while block := handle.read(CSV_BLOCK_BYTES):
        cut = block.rfind(b"\n") + 1
        if cut:
            yield tail + block[:cut]
            tail = block[cut:]
        else:
            tail += block
    if tail:
        yield tail


def _detect_header(raw_bytes: bytes) -> tuple[bool, list[str]]:
    first_nl = raw_bytes.find(b"\n")
    first_line = raw_bytes if first_nl == -1 else raw_bytes[:first_nl]
    decoded = first_line.decode("utf-8", errors="replace").strip()
    if not decoded:
        return False, []
    cells = [cell.strip() for cell in decoded.split(",")]
    has_header = any(not _looks_numeric_or_bool(cell) for cell in cells)
    return has_header, cells


def _looks_numeric_or_bool(token: str) -> bool:
    lowered = token.lower()
    if lowered in {"true", "false"}:
        return True
    try:
        float(lowered)
    except ValueError:
        return False
    return True


def _parse_bool_column(series: pl.Series) -> NDArray[np.bool_]:
    if series.dtype == pl.Boolean:
        return np.asarray(series.fill_null(False).to_numpy(), dtype=np.bool_)
    if series.dtype.is_numeric():
        return np.asarray(series.fill_null(0).to_numpy() != 0, dtype=np.bool_)
    lowered = series.cast(pl.Utf8).str.strip_chars().str.to_lowercase()
    return np.asarray((lowered == "true").fill_null(False).to_numpy(), dtype=np.bool_)


def read_book_ticker(
    path: Path | str,
    *,
    timestamp_col: str = "event_time",
) -> QuoteTickStream:
    """Read a Binance Vision bookTicker archive (.zip, .csv, or .parquet) in a single vectorized pass."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)

    if source.suffix.lower() == ".parquet":
        frame = pl.read_parquet(source)
    else:
        overrides = {
            "update_id": pl.Int64,
            "best_bid_price": pl.Float64,
            "best_bid_qty": pl.Float64,
            "best_ask_price": pl.Float64,
            "best_ask_qty": pl.Float64,
            "bid": pl.Float64,
            "ask": pl.Float64,
            "bid_qty": pl.Float64,
            "ask_qty": pl.Float64,
            "transaction_time": pl.Int64,
            "event_time": pl.Int64,
            "ts_ms": pl.Int64,
        }
        parts: list[pl.DataFrame] = []
        for block in _iter_csv_blocks(source):
            if block.isspace():
                continue
            if not parts:
                has_header, first_cells = _detect_header(block)
                if has_header:
                    parts.append(
                        pl.read_csv(block, has_header=True, schema_overrides=overrides, infer_schema_length=1000)
                    )
                    continue
                if len(first_cells) != len(BOOK_TICKER_COLUMNS):
                    raise ValueError(
                        f"Headerless bookTicker CSV expected {len(BOOK_TICKER_COLUMNS)} columns, got {len(first_cells)}"
                    )
            schema = parts[0].schema if parts else {name: overrides[name] for name in BOOK_TICKER_COLUMNS}
            parts.append(pl.read_csv(block, has_header=False, schema=schema))
        if not parts:
            empty_i = np.empty(0, dtype=np.int64)
            empty_f = np.empty(0, dtype=np.float64)
            return QuoteTickStream(empty_i, empty_f, empty_f, empty_f, empty_f, empty_i)
        frame = pl.concat(parts)
        del parts

    cols = set(frame.columns)
    ts_name = timestamp_col if timestamp_col in cols else (
        "event_time" if "event_time" in cols else ("transaction_time" if "transaction_time" in cols else "ts_ms")
    )
    bid_col = "best_bid_price" if "best_bid_price" in cols else "bid"
    ask_col = "best_ask_price" if "best_ask_price" in cols else "ask"
    bid_qty_col = "best_bid_qty" if "best_bid_qty" in cols else "bid_qty"
    ask_qty_col = "best_ask_qty" if "best_ask_qty" in cols else "ask_qty"
    for required in (ts_name, bid_col, ask_col, bid_qty_col, ask_qty_col):
        if required not in cols:
            raise ValueError(f"Missing required bookTicker column {required!r} in {source}")

    ts_ms = normalize_epoch_ms(np.asarray(frame[ts_name].cast(pl.Int64).to_numpy(), dtype=np.int64))
    bid = np.asarray(frame[bid_col].cast(pl.Float64).to_numpy(), dtype=np.float64)
    ask = np.asarray(frame[ask_col].cast(pl.Float64).to_numpy(), dtype=np.float64)
    bid_qty = np.asarray(frame[bid_qty_col].cast(pl.Float64).to_numpy(), dtype=np.float64)
    ask_qty = np.asarray(frame[ask_qty_col].cast(pl.Float64).to_numpy(), dtype=np.float64)
    update_id = (
        np.asarray(frame["update_id"].cast(pl.Int64).to_numpy(), dtype=np.int64)
        if "update_id" in cols
        else None
    )

    valid = (
        np.isfinite(bid)
        & np.isfinite(ask)
        & np.isfinite(bid_qty)
        & np.isfinite(ask_qty)
        & (bid > 0.0)
        & (ask >= bid)
        & (bid_qty >= 0.0)
        & (ask_qty >= 0.0)
    )
    if not bool(valid.all()):
        ts_ms = ts_ms[valid]
        bid = bid[valid]
        ask = ask[valid]
        bid_qty = bid_qty[valid]
        ask_qty = ask_qty[valid]
        if update_id is not None:
            update_id = update_id[valid]

    if ts_ms.size > 1 and bool(np.any(ts_ms[1:] < ts_ms[:-1])):
        order = np.argsort(ts_ms, kind="mergesort")
        ts_ms = ts_ms[order]
        bid = bid[order]
        ask = ask[order]
        bid_qty = bid_qty[order]
        ask_qty = ask_qty[order]
        if update_id is not None:
            update_id = update_id[order]

    return QuoteTickStream(
        ts_ms=np.ascontiguousarray(ts_ms, dtype=np.int64),
        bid=np.ascontiguousarray(bid, dtype=np.float64),
        ask=np.ascontiguousarray(ask, dtype=np.float64),
        bid_qty=np.ascontiguousarray(bid_qty, dtype=np.float64),
        ask_qty=np.ascontiguousarray(ask_qty, dtype=np.float64),
        update_id=np.ascontiguousarray(update_id, dtype=np.int64) if update_id is not None else None,
    )


def read_agg_trades(path: Path | str) -> TradeTickStream:
    """Read Binance Vision aggTrades/trades (.zip, .csv, or .parquet) for Futures or Spot."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)

    if source.suffix.lower() == ".parquet":
        frame = pl.read_parquet(source)
    else:
        raw_bytes = _open_csv_bytes(source)
        if not raw_bytes.strip():
            return TradeTickStream(
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.bool_),
            )
        has_header, first_cells = _detect_header(raw_bytes)
        if has_header:
            frame = pl.read_csv(
                io.BytesIO(raw_bytes),
                has_header=True,
                schema_overrides={
                    "agg_trade_id": pl.Int64,
                    "id": pl.Int64,
                    "price": pl.Float64,
                    "quantity": pl.Float64,
                    "qty": pl.Float64,
                    "quote_qty": pl.Float64,
                    "first_trade_id": pl.Int64,
                    "last_trade_id": pl.Int64,
                    "transact_time": pl.Int64,
                    "time": pl.Int64,
                    "ts_ms": pl.Int64,
                },
                infer_schema_length=1000,
            )
        else:
            width = len(first_cells)
            if width == len(SPOT_AGG_TRADE_COLUMNS):
                col_names = list(SPOT_AGG_TRADE_COLUMNS)
                overrides: dict[str, Any] = {
                    "agg_trade_id": pl.Int64,
                    "price": pl.Float64,
                    "quantity": pl.Float64,
                    "first_trade_id": pl.Int64,
                    "last_trade_id": pl.Int64,
                    "transact_time": pl.Int64,
                    "is_buyer_maker": pl.Utf8,
                    "is_best_match": pl.Utf8,
                }
            elif width == len(FUTURES_AGG_TRADE_COLUMNS):
                # Distinguish 7-column Futures aggTrades vs 7-column Spot trades by column 6/7.
                if first_cells[5].lower() in {"true", "false"} and first_cells[6].lower() in {"true", "false"}:
                    col_names = list(SPOT_TRADE_COLUMNS)
                    overrides = {
                        "id": pl.Int64,
                        "price": pl.Float64,
                        "qty": pl.Float64,
                        "quote_qty": pl.Float64,
                        "time": pl.Int64,
                        "is_buyer_maker": pl.Utf8,
                        "is_best_match": pl.Utf8,
                    }
                else:
                    col_names = list(FUTURES_AGG_TRADE_COLUMNS)
                    overrides = {
                        "agg_trade_id": pl.Int64,
                        "price": pl.Float64,
                        "quantity": pl.Float64,
                        "first_trade_id": pl.Int64,
                        "last_trade_id": pl.Int64,
                        "transact_time": pl.Int64,
                        "is_buyer_maker": pl.Utf8,
                    }
            elif width == len(FUTURES_TRADE_COLUMNS):
                col_names = list(FUTURES_TRADE_COLUMNS)
                overrides = {
                    "id": pl.Int64,
                    "price": pl.Float64,
                    "qty": pl.Float64,
                    "quote_qty": pl.Float64,
                    "time": pl.Int64,
                    "is_buyer_maker": pl.Utf8,
                }
            else:
                raise ValueError(f"Unsupported headerless trade CSV width {width} in {source}")
            frame = pl.read_csv(
                io.BytesIO(raw_bytes),
                has_header=False,
                new_columns=col_names,
                schema_overrides=overrides,
            )

    cols = set(frame.columns)
    ts_col = "transact_time" if "transact_time" in cols else ("time" if "time" in cols else "ts_ms")
    qty_col = "quantity" if "quantity" in cols else "qty"
    side_col = "is_buyer_maker" if "is_buyer_maker" in cols else "is_sell"
    for required in (ts_col, "price", qty_col, side_col):
        if required not in cols:
            raise ValueError(f"Missing required trade column {required!r} in {source}")

    ts_ms = normalize_epoch_ms(np.asarray(frame[ts_col].cast(pl.Int64).to_numpy(), dtype=np.int64))
    price = np.asarray(frame["price"].cast(pl.Float64).to_numpy(), dtype=np.float64)
    qty = np.asarray(frame[qty_col].cast(pl.Float64).to_numpy(), dtype=np.float64)
    is_sell = _parse_bool_column(frame[side_col])

    valid = np.isfinite(price) & np.isfinite(qty) & (price > 0.0) & (qty > 0.0)
    if not bool(valid.all()):
        ts_ms = ts_ms[valid]
        price = price[valid]
        qty = qty[valid]
        is_sell = is_sell[valid]

    if ts_ms.size > 1 and bool(np.any(ts_ms[1:] < ts_ms[:-1])):
        order = np.argsort(ts_ms, kind="mergesort")
        ts_ms = ts_ms[order]
        price = price[order]
        qty = qty[order]
        is_sell = is_sell[order]

    return TradeTickStream(
        ts_ms=np.ascontiguousarray(ts_ms, dtype=np.int64),
        price=np.ascontiguousarray(price, dtype=np.float64),
        qty=np.ascontiguousarray(qty, dtype=np.float64),
        is_sell=np.ascontiguousarray(is_sell, dtype=np.bool_),
    )


def concat_quote_streams(streams: Sequence[QuoteTickStream]) -> QuoteTickStream:
    """Concatenate multiple chronological QuoteTickStreams into one contiguous stream."""
    non_empty = [s for s in streams if len(s) > 0]
    if not non_empty:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return QuoteTickStream(empty_i, empty_f, empty_f, empty_f, empty_f, empty_i)
    ts_ms = np.concatenate([s.ts_ms for s in non_empty])
    bid = np.concatenate([s.bid for s in non_empty])
    ask = np.concatenate([s.ask for s in non_empty])
    bid_qty = np.concatenate([s.bid_qty for s in non_empty])
    ask_qty = np.concatenate([s.ask_qty for s in non_empty])
    has_uid = all(s.update_id is not None for s in non_empty)
    update_id = np.concatenate([s.update_id for s in non_empty if s.update_id is not None]) if has_uid else None
    if ts_ms.size > 1 and bool(np.any(ts_ms[1:] < ts_ms[:-1])):
        order = np.argsort(ts_ms, kind="mergesort")
        ts_ms = ts_ms[order]
        bid = bid[order]
        ask = ask[order]
        bid_qty = bid_qty[order]
        ask_qty = ask_qty[order]
        if update_id is not None:
            update_id = update_id[order]
    return QuoteTickStream(ts_ms, bid, ask, bid_qty, ask_qty, update_id)


def concat_trade_streams(streams: Sequence[TradeTickStream]) -> TradeTickStream:
    """Concatenate multiple chronological TradeTickStreams into one contiguous stream."""
    non_empty = [s for s in streams if len(s) > 0]
    if not non_empty:
        return TradeTickStream(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.bool_),
        )
    ts_ms = np.concatenate([s.ts_ms for s in non_empty])
    price = np.concatenate([s.price for s in non_empty])
    qty = np.concatenate([s.qty for s in non_empty])
    is_sell = np.concatenate([s.is_sell for s in non_empty])
    if ts_ms.size > 1 and bool(np.any(ts_ms[1:] < ts_ms[:-1])):
        order = np.argsort(ts_ms, kind="mergesort")
        ts_ms = ts_ms[order]
        price = price[order]
        qty = qty[order]
        is_sell = is_sell[order]
    return TradeTickStream(ts_ms, price, qty, is_sell)


def export_raw_ticks(
    quotes: QuoteTickStream,
    trades: TradeTickStream | None = None,
) -> dict[str, NDArray[Any]]:
    """Export minimal contiguous NumPy arrays for high-speed execution/MM replay."""
    payload: dict[str, NDArray[Any]] = {
        "ts": quotes.ts_ms,
        "bid": quotes.bid,
        "ask": quotes.ask,
        "bid_qty": quotes.bid_qty,
        "ask_qty": quotes.ask_qty,
    }
    if trades is not None:
        payload["trade_ts"] = trades.ts_ms
        payload["trade_price"] = trades.price
        payload["trade_qty"] = trades.qty
        payload["trade_is_sell"] = trades.is_sell
    return payload


def make_decision_grid(
    quotes: QuoteTickStream,
    *,
    grid_ms: int = 1_000,
    start_ms: int | None = None,
    end_ms: int | None = None,
    event_step: int | None = None,
) -> NDArray[np.int64]:
    """Generate a regular wall-clock or event-driven decision timestamp grid (ms UTC)."""
    if len(quotes) == 0:
        return np.empty(0, dtype=np.int64)
    if event_step is not None:
        if event_step <= 0:
            raise ValueError("event_step must be positive")
        # Offset by +1 ms so the triggering event strictly precedes decision time (t < d).
        sampled = quotes.ts_ms[::event_step] + 1
        return np.unique(sampled).astype(np.int64)
    if grid_ms <= 0:
        raise ValueError("grid_ms must be positive")
    first_ts = int(quotes.ts_ms[0])
    last_ts = int(quotes.ts_ms[-1])
    grid_start = start_ms if start_ms is not None else ((first_ts // grid_ms) + 1) * grid_ms
    grid_end = end_ms if end_ms is not None else (last_ts // grid_ms) * grid_ms
    if grid_end < grid_start:
        return np.empty(0, dtype=np.int64)
    return np.arange(grid_start, grid_end + 1, grid_ms, dtype=np.int64)


def _compute_raw_event_ofi(quotes: QuoteTickStream) -> NDArray[np.float64]:
    """Cont-Kukanov-Stoikov (2014) order flow imbalance over every raw BBO transition."""
    n = len(quotes)
    ofi = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return ofi

    bid_prev = quotes.bid[:-1]
    bid_curr = quotes.bid[1:]
    bqty_prev = quotes.bid_qty[:-1]
    bqty_curr = quotes.bid_qty[1:]

    ask_prev = quotes.ask[:-1]
    ask_curr = quotes.ask[1:]
    aqty_prev = quotes.ask_qty[:-1]
    aqty_curr = quotes.ask_qty[1:]

    e_bid = np.where(
        bid_curr > bid_prev,
        bqty_curr,
        np.where(bid_curr == bid_prev, bqty_curr - bqty_prev, -bqty_prev),
    )
    e_ask = np.where(
        ask_curr > ask_prev,
        -aqty_prev,
        np.where(ask_curr == ask_prev, aqty_curr - aqty_prev, aqty_curr),
    )
    ofi[1:] = e_bid - e_ask
    return ofi


def _transform_ofi(raw_norm: NDArray[np.float64], mode: OfiNormMode) -> NDArray[np.float64]:
    if mode == "rolling_mean_depth":
        return raw_norm
    if mode == "signed_log":
        return np.sign(raw_norm) * np.log1p(np.abs(raw_norm))
    if mode == "signed_sqrt":
        return np.sign(raw_norm) * np.sqrt(np.abs(raw_norm))
    raise ValueError(f"Unsupported ofi_normalization mode: {mode!r}")


def _rolling_mean_depth_strict(
    q_ts: NDArray[np.int64],
    cum_depth: NDArray[np.float64],
    tob_depth: NDArray[np.float64],
    decision_times: NDArray[np.int64],
    end_idx: NDArray[np.int64],
    last_idx: NDArray[np.int64],
    has_quote: NDArray[np.bool_],
    window_ms: int,
) -> NDArray[np.float64]:
    """Rolling average top-of-book depth strictly before decision_time over [d - window_ms, d)."""
    start_idx = np.searchsorted(q_ts, decision_times - window_ms, side="left")
    counts = end_idx - start_idx
    depth_sum = cum_depth[end_idx] - cum_depth[start_idx]
    fallback = np.where(has_quote, tob_depth[np.maximum(last_idx, 0)], 1.0)
    mean_depth = np.where(counts > 0, depth_sum / np.maximum(counts, 1), fallback)
    return np.maximum(mean_depth, 1e-9)


def build_microstructure_features(
    quotes: QuoteTickStream,
    trades: TradeTickStream | None = None,
    *,
    decision_times_ms: NDArray[np.int64] | Sequence[int] | None = None,
    grid_ms: int = 1_000,
    max_quote_age_ms: int = 5_000,
    depth_window_ms: int = 60_000,
    ofi_normalization: OfiNormMode = "rolling_mean_depth",
) -> pl.DataFrame:
    """Build strictly causal microstructure features at each decision timestamp.

    Guarantees:
    - Every feature at decision time ``d`` depends ONLY on quotes/trades with ``ts < d``.
    - Multi-scale event OFI is normalized by rolling mean top-of-book depth (never a
      single instantaneous bucket-end depth).
    - Wall-clock gaps exceeding ``max_quote_age_ms`` flag ``is_stale = True`` and
      produce explicit NaNs for returns/RV rather than silently spanning gaps.
    """
    if ofi_normalization not in OFI_NORM_MODES:
        raise ValueError(f"ofi_normalization must be one of {sorted(OFI_NORM_MODES)}")
    if max_quote_age_ms <= 0:
        raise ValueError("max_quote_age_ms must be positive")
    if depth_window_ms <= 0:
        raise ValueError("depth_window_ms must be positive")

    if decision_times_ms is None:
        d_ts = make_decision_grid(quotes, grid_ms=grid_ms)
    else:
        d_ts = np.asarray(decision_times_ms, dtype=np.int64)
        if d_ts.ndim != 1:
            raise ValueError("decision_times_ms must be 1D")

    n_d = int(d_ts.shape[0])
    if n_d == 0 or len(quotes) == 0:
        empty_cols: dict[str, Any] = {
            "decision_time_ms": pl.Series([], dtype=pl.Int64),
            "source_date": pl.Series([], dtype=pl.Utf8),
            "utc_hour": pl.Series([], dtype=pl.Int8),
            "bid": pl.Series([], dtype=pl.Float64),
            "ask": pl.Series([], dtype=pl.Float64),
            "mid": pl.Series([], dtype=pl.Float64),
            "bid_qty": pl.Series([], dtype=pl.Float64),
            "ask_qty": pl.Series([], dtype=pl.Float64),
            "is_stale": pl.Series([], dtype=pl.Boolean),
        }
        for col in BASE_FEATURE_COLS:
            empty_cols[col] = pl.Series([], dtype=pl.Float64)
        return pl.DataFrame(empty_cols)

    q_ts = quotes.ts_ms
    bid = quotes.bid
    ask = quotes.ask
    bid_qty = quotes.bid_qty
    ask_qty = quotes.ask_qty
    mid = quotes.mid
    n_q = len(quotes)

    # Strict causality: searchsorted(side="left") gives count of events with q_ts < d.
    q_end = np.searchsorted(q_ts, d_ts, side="left")
    last_q = q_end - 1
    has_q = q_end > 0
    safe_q = np.maximum(last_q, 0)

    cur_bid = np.where(has_q, bid[safe_q], np.nan)
    cur_ask = np.where(has_q, ask[safe_q], np.nan)
    cur_mid = np.where(has_q, mid[safe_q], np.nan)
    cur_bqty = np.where(has_q, bid_qty[safe_q], np.nan)
    cur_aqty = np.where(has_q, ask_qty[safe_q], np.nan)

    quote_age_ms = np.where(has_q, (d_ts - q_ts[safe_q]).astype(np.float64), np.nan)
    is_stale = (~has_q) | (quote_age_ms > float(max_quote_age_ms))

    # Bid / ask price-level age (time since best price last changed, strictly before d).
    bid_changed = np.empty(n_q, dtype=np.bool_)
    bid_changed[0] = True
    if n_q > 1:
        bid_changed[1:] = bid[1:] != bid[:-1]
    last_bid_change_ts = np.maximum.accumulate(np.where(bid_changed, q_ts, np.iinfo(np.int64).min))
    bid_age_ms = np.where(has_q, (d_ts - last_bid_change_ts[safe_q]).astype(np.float64), np.nan)

    ask_changed = np.empty(n_q, dtype=np.bool_)
    ask_changed[0] = True
    if n_q > 1:
        ask_changed[1:] = ask[1:] != ask[:-1]
    last_ask_change_ts = np.maximum.accumulate(np.where(ask_changed, q_ts, np.iinfo(np.int64).min))
    ask_age_ms = np.where(has_q, (d_ts - last_ask_change_ts[safe_q]).astype(np.float64), np.nan)

    # Top-of-book state features.
    spread_bps = np.where(has_q, 10_000.0 * (cur_ask - cur_bid) / cur_mid, np.nan)
    depth_sum_now = cur_bqty + cur_aqty
    top_imbalance = np.where(has_q & (depth_sum_now > 0.0), (cur_bqty - cur_aqty) / np.where(depth_sum_now > 0.0, depth_sum_now, 1.0), np.where(has_q, 0.0, np.nan))
    microprice = np.where(
        has_q & (depth_sum_now > 0.0),
        (cur_bid * cur_aqty + cur_ask * cur_bqty) / np.where(depth_sum_now > 0.0, depth_sum_now, 1.0),
        cur_mid,
    )
    microprice_dev_bps = np.where(has_q, 10_000.0 * (microprice - cur_mid) / cur_mid, np.nan)
    log_top_notional = np.where(has_q, np.log1p(np.maximum(cur_bid * cur_bqty + cur_ask * cur_aqty, 0.0)), np.nan)

    q_start_1s = np.searchsorted(q_ts, d_ts - 1_000, side="left")
    quote_updates_1s = (q_end - q_start_1s).astype(np.float64)

    # Multi-scale raw event OFI normalized by rolling mean top-of-book depth.
    raw_event_ofi = _compute_raw_event_ofi(quotes)
    cum_ofi = np.empty(n_q + 1, dtype=np.float64)
    cum_ofi[0] = 0.0
    np.cumsum(raw_event_ofi, out=cum_ofi[1:])

    tob_depth = 0.5 * (bid_qty + ask_qty)
    cum_depth = np.empty(n_q + 1, dtype=np.float64)
    cum_depth[0] = 0.0
    np.cumsum(tob_depth, out=cum_depth[1:])

    base_ref_depth = _rolling_mean_depth_strict(
        q_ts, cum_depth, tob_depth, d_ts, q_end, last_q, has_q, depth_window_ms
    )

    ofi_features: dict[str, NDArray[np.float64]] = {}
    for col_name, win_ms in OFI_WINDOWS_MS:
        q_start = np.searchsorted(q_ts, d_ts - win_ms, side="left")
        raw_sum = cum_ofi[q_end] - cum_ofi[q_start]
        if win_ms > depth_window_ms:
            ref_depth = _rolling_mean_depth_strict(
                q_ts, cum_depth, tob_depth, d_ts, q_end, last_q, has_q, win_ms
            )
        else:
            ref_depth = base_ref_depth
        scaled = _transform_ofi(raw_sum / ref_depth, ofi_normalization)
        ofi_features[col_name] = np.where(has_q, scaled, np.nan)

    # Multi-scale aggressive trade flow features (strictly t < d).
    tfi_features: dict[str, NDArray[np.float64]] = {col: np.zeros(n_d, dtype=np.float64) for col, _ in TFI_WINDOWS_MS}
    trade_intensity_1s = np.zeros(n_d, dtype=np.float64)
    signed_trade_vol_ratio_1s = np.zeros(n_d, dtype=np.float64)
    vwap_dev_bps_1s = np.zeros(n_d, dtype=np.float64)

    if trades is not None and len(trades) > 0:
        t_ts = trades.ts_ms
        t_qty = trades.qty
        t_signed = np.where(trades.is_sell, -t_qty, t_qty)
        t_notional = trades.price * t_qty
        n_t = len(trades)

        cum_t_signed = np.empty(n_t + 1, dtype=np.float64)
        cum_t_signed[0] = 0.0
        np.cumsum(t_signed, out=cum_t_signed[1:])

        cum_t_abs = np.empty(n_t + 1, dtype=np.float64)
        cum_t_abs[0] = 0.0
        np.cumsum(t_qty, out=cum_t_abs[1:])

        cum_t_notional = np.empty(n_t + 1, dtype=np.float64)
        cum_t_notional[0] = 0.0
        np.cumsum(t_notional, out=cum_t_notional[1:])

        t_end = np.searchsorted(t_ts, d_ts, side="left")
        for col_name, win_ms in TFI_WINDOWS_MS:
            t_start = np.searchsorted(t_ts, d_ts - win_ms, side="left")
            signed_sum = cum_t_signed[t_end] - cum_t_signed[t_start]
            tfi_features[col_name] = np.where(has_q, signed_sum / base_ref_depth, np.nan)

        t_start_1s = np.searchsorted(t_ts, d_ts - 1_000, side="left")
        trade_intensity_1s = (t_end - t_start_1s).astype(np.float64)
        signed_1s = cum_t_signed[t_end] - cum_t_signed[t_start_1s]
        abs_1s = cum_t_abs[t_end] - cum_t_abs[t_start_1s]
        notional_1s = cum_t_notional[t_end] - cum_t_notional[t_start_1s]

        has_t_1s = abs_1s > 0.0
        signed_trade_vol_ratio_1s = np.where(has_t_1s, signed_1s / np.where(has_t_1s, abs_1s, 1.0), 0.0)
        vwap_1s = np.where(has_t_1s, notional_1s / np.where(has_t_1s, abs_1s, 1.0), cur_mid)
        vwap_dev_bps_1s = np.where(
            has_q & has_t_1s,
            10_000.0 * (vwap_1s - cur_mid) / np.where(has_q, cur_mid, 1.0),
            np.where(has_q, 0.0, np.nan),
        )
    else:
        for col_name in tfi_features:
            tfi_features[col_name] = np.where(has_q, 0.0, np.nan)
        vwap_dev_bps_1s = np.where(has_q, 0.0, np.nan)

    # Wall-clock aligned returns with explicit gap guarding.
    ret_features: dict[str, NDArray[np.float64]] = {}
    for col_name, win_ms in RETURN_WINDOWS_MS:
        past_target = d_ts - win_ms
        past_q = np.searchsorted(q_ts, past_target, side="left") - 1
        has_past = past_q >= 0
        safe_past = np.maximum(past_q, 0)
        past_age = past_target - q_ts[safe_past]
        fresh_pair = (~is_stale) & has_past & (past_age <= max_quote_age_ms)
        past_mid = mid[safe_past]
        ret_bps = np.where(fresh_pair, 10_000.0 * (cur_mid - past_mid) / past_mid, np.nan)
        ret_features[col_name] = ret_bps

    # Realized volatility (bps) over fresh non-gap tick transitions strictly in [d - W, d).
    r2_step = np.zeros(n_q, dtype=np.float64)
    if n_q > 1:
        dt_q = q_ts[1:] - q_ts[:-1]
        step_ret = 10_000.0 * (mid[1:] - mid[:-1]) / mid[:-1]
        r2_step[1:] = np.where(dt_q <= max_quote_age_ms, step_ret * step_ret, 0.0)
    cum_r2 = np.empty(n_q + 1, dtype=np.float64)
    cum_r2[0] = 0.0
    np.cumsum(r2_step, out=cum_r2[1:])

    q_start_5s = np.searchsorted(q_ts, d_ts - 5_000, side="left")
    q_start_60s = np.searchsorted(q_ts, d_ts - 60_000, side="left")
    rv_5s_bps = np.where(~is_stale, np.sqrt(np.maximum(cum_r2[q_end] - cum_r2[q_start_5s], 0.0)), np.nan)
    rv_60s_bps = np.where(~is_stale, np.sqrt(np.maximum(cum_r2[q_end] - cum_r2[q_start_60s], 0.0)), np.nan)

    # Interaction terms.
    ofi_x_imbalance = ofi_features["ofi_1s"] * top_imbalance
    ofi_x_spread_bps = ofi_features["ofi_1s"] * spread_bps

    # UTC calendar metadata.
    dt_series = pl.Series("decision_time_ms", d_ts, dtype=pl.Int64).cast(pl.Datetime("ms", "UTC"))
    source_date = dt_series.dt.strftime("%Y-%m-%d").alias("source_date")
    utc_hour = dt_series.dt.hour().cast(pl.Int8).alias("utc_hour")

    data: dict[str, Any] = {
        "decision_time_ms": d_ts,
        "source_date": source_date,
        "utc_hour": utc_hour,
        "bid": cur_bid,
        "ask": cur_ask,
        "mid": cur_mid,
        "bid_qty": cur_bqty,
        "ask_qty": cur_aqty,
        "is_stale": is_stale,
        "spread_bps": spread_bps,
        "top_imbalance": top_imbalance,
        "microprice_dev_bps": microprice_dev_bps,
        "log_top_notional": log_top_notional,
        "quote_age_ms": quote_age_ms,
        "quote_updates_1s": quote_updates_1s,
        "bid_age_ms": bid_age_ms,
        "ask_age_ms": ask_age_ms,
        **ofi_features,
        **tfi_features,
        "trade_intensity_1s": trade_intensity_1s,
        "signed_trade_vol_ratio_1s": signed_trade_vol_ratio_1s,
        "vwap_dev_bps_1s": vwap_dev_bps_1s,
        **ret_features,
        "rv_5s_bps": rv_5s_bps,
        "rv_60s_bps": rv_60s_bps,
        "ofi_x_imbalance": ofi_x_imbalance,
        "ofi_x_spread_bps": ofi_x_spread_bps,
    }
    return pl.DataFrame(data)


def add_cross_asset_features(
    target_df: pl.DataFrame,
    *,
    spot_trades: TradeTickStream | None = None,
    spot_quotes: QuoteTickStream | None = None,
    spot_df: pl.DataFrame | None = None,
    peer_quotes: QuoteTickStream | None = None,
    peer_trades: TradeTickStream | None = None,
    peer_df: pl.DataFrame | None = None,
    peer_prefix: str = "btc",
    delay_ms: int = 50,
    max_quote_age_ms: int = 5_000,
    depth_window_ms: int = 60_000,
) -> pl.DataFrame:
    """Attach strictly causal Spot-Perp and cross-asset lead-lag features with publisher delay.

    For every target decision timestamp ``d``, only external observations strictly
    before ``d - delay_ms`` (for raw streams) or precomputed causal peer feature rows
    with ``peer_decision_time_ms <= d - delay_ms`` (whose underlying raw ticks are
    strictly ``< peer_decision_time_ms <= d - delay_ms``) are visible.
    """
    if delay_ms < 0:
        raise ValueError("delay_ms must be non-negative")
    if "decision_time_ms" not in target_df.columns:
        raise ValueError("target_df must contain 'decision_time_ms'")
    if target_df.height == 0:
        return target_df

    d_ts = np.asarray(target_df["decision_time_ms"].to_numpy(), dtype=np.int64)
    cutoff_ts = d_ts - int(delay_ms)
    perp_mid = np.asarray(target_df["mid"].to_numpy(), dtype=np.float64) if "mid" in target_df.columns else np.full(len(d_ts), np.nan)
    new_cols: dict[str, NDArray[np.float64]] = {}

    # 1. Spot -> Perp lead-lag features (supports Spot aggTrades-only, Spot bookTicker, or Spot feature DF).
    if spot_quotes is not None or spot_trades is not None:
        spot_price: NDArray[np.float64]
        spot_ret_1s: NDArray[np.float64]
        spot_tfi_1s: NDArray[np.float64]

        if spot_quotes is not None and len(spot_quotes) > 0:
            sq_ts = spot_quotes.ts_ms
            sq_mid = spot_quotes.mid
            sq_end = np.searchsorted(sq_ts, cutoff_ts, side="left")
            sq_last = sq_end - 1
            sq_has = sq_end > 0
            sq_safe = np.maximum(sq_last, 0)
            sq_age = cutoff_ts - sq_ts[sq_safe]
            sq_fresh = sq_has & (sq_age <= max_quote_age_ms)
            spot_price = np.where(sq_fresh, sq_mid[sq_safe], np.nan)

            sq_past = np.searchsorted(sq_ts, cutoff_ts - 1_000, side="left") - 1
            sq_past_has = sq_past >= 0
            sq_past_safe = np.maximum(sq_past, 0)
            sq_past_fresh = sq_past_has & ((cutoff_ts - 1_000 - sq_ts[sq_past_safe]) <= max_quote_age_ms)
            spot_ret_1s = np.where(
                sq_fresh & sq_past_fresh,
                10_000.0 * (sq_mid[sq_safe] - sq_mid[sq_past_safe]) / sq_mid[sq_past_safe],
                np.nan,
            )
            if spot_trades is not None and len(spot_trades) > 0:
                tob_d = 0.5 * (spot_quotes.bid_qty + spot_quotes.ask_qty)
                cum_d = np.empty(len(spot_quotes) + 1, dtype=np.float64)
                cum_d[0] = 0.0
                np.cumsum(tob_d, out=cum_d[1:])
                ref_d = _rolling_mean_depth_strict(
                    sq_ts, cum_d, tob_d, cutoff_ts, sq_end, sq_last, sq_has, depth_window_ms
                )
                spot_tfi_1s = _trade_flow_window_strict(spot_trades, cutoff_ts, 1_000, ref_d)
            else:
                spot_tfi_1s = np.zeros(len(d_ts), dtype=np.float64)
        elif spot_trades is not None and len(spot_trades) > 0:
            st_ts = spot_trades.ts_ms
            st_px = spot_trades.price
            st_end = np.searchsorted(st_ts, cutoff_ts, side="left")
            st_last = st_end - 1
            st_has = st_end > 0
            st_safe = np.maximum(st_last, 0)
            st_age = cutoff_ts - st_ts[st_safe]
            st_fresh = st_has & (st_age <= max_quote_age_ms)
            spot_price = np.where(st_fresh, st_px[st_safe], np.nan)

            st_past = np.searchsorted(st_ts, cutoff_ts - 1_000, side="left") - 1
            st_past_has = st_past >= 0
            st_past_safe = np.maximum(st_past, 0)
            st_past_fresh = st_past_has & ((cutoff_ts - 1_000 - st_ts[st_past_safe]) <= max_quote_age_ms)
            spot_ret_1s = np.where(
                st_fresh & st_past_fresh,
                10_000.0 * (st_px[st_safe] - st_px[st_past_safe]) / st_px[st_past_safe],
                np.nan,
            )
            spot_tfi_1s = _trade_flow_rolling_vol_strict(spot_trades, cutoff_ts, 1_000, depth_window_ms)
        else:
            spot_price = np.full(len(d_ts), np.nan)
            spot_ret_1s = np.full(len(d_ts), np.nan)
            spot_tfi_1s = np.full(len(d_ts), np.nan)

        valid_basis = np.isfinite(perp_mid) & np.isfinite(spot_price) & (spot_price > 0.0)
        new_cols["spot_perp_basis_bps"] = np.where(
            valid_basis, 10_000.0 * (perp_mid - spot_price) / np.where(valid_basis, spot_price, 1.0), np.nan
        )
        new_cols["spot_ret_1s_bps"] = spot_ret_1s
        new_cols["spot_tfi_1s"] = spot_tfi_1s
    elif spot_df is not None:
        joined_spot = _asof_join_peer_df(
            d_ts,
            spot_df,
            delay_ms=delay_ms,
            max_age_ms=max_quote_age_ms,
            source_cols=("mid", "ret_1s_bps", "tfi_1s"),
        )
        spot_mid = joined_spot["mid"]
        valid_basis = np.isfinite(perp_mid) & np.isfinite(spot_mid) & (spot_mid > 0.0)
        new_cols["spot_perp_basis_bps"] = np.where(
            valid_basis, 10_000.0 * (perp_mid - spot_mid) / np.where(valid_basis, spot_mid, 1.0), np.nan
        )
        new_cols["spot_ret_1s_bps"] = joined_spot["ret_1s_bps"]
        new_cols["spot_tfi_1s"] = joined_spot["tfi_1s"]

    # 2. Cross-asset peer lead-lag features (e.g., BTCUSDT -> ETHUSDT / SOLUSDT).
    if peer_quotes is not None:
        peer_feats = build_microstructure_features(
            peer_quotes,
            peer_trades,
            decision_times_ms=cutoff_ts,
            max_quote_age_ms=max_quote_age_ms,
            depth_window_ms=depth_window_ms,
        )
        new_cols[f"{peer_prefix}_ret_1s_bps"] = np.asarray(peer_feats["ret_1s_bps"].to_numpy(), dtype=np.float64)
        new_cols[f"{peer_prefix}_ofi_1s"] = np.asarray(peer_feats["ofi_1s"].to_numpy(), dtype=np.float64)
        new_cols[f"{peer_prefix}_tfi_1s"] = np.asarray(peer_feats["tfi_1s"].to_numpy(), dtype=np.float64)
    elif peer_df is not None:
        joined_peer = _asof_join_peer_df(
            d_ts,
            peer_df,
            delay_ms=delay_ms,
            max_age_ms=max_quote_age_ms,
            source_cols=("ret_1s_bps", "ofi_1s", "tfi_1s"),
        )
        new_cols[f"{peer_prefix}_ret_1s_bps"] = joined_peer["ret_1s_bps"]
        new_cols[f"{peer_prefix}_ofi_1s"] = joined_peer["ofi_1s"]
        new_cols[f"{peer_prefix}_tfi_1s"] = joined_peer["tfi_1s"]

    if not new_cols:
        return target_df
    return target_df.with_columns([pl.Series(name, values, dtype=pl.Float64) for name, values in new_cols.items()])


def _trade_flow_window_strict(
    trades: TradeTickStream,
    cutoff_ts: NDArray[np.int64],
    window_ms: int,
    ref_depth: NDArray[np.float64],
) -> NDArray[np.float64]:
    t_ts = trades.ts_ms
    signed = np.where(trades.is_sell, -trades.qty, trades.qty)
    cum_s = np.empty(len(trades) + 1, dtype=np.float64)
    cum_s[0] = 0.0
    np.cumsum(signed, out=cum_s[1:])
    t_end = np.searchsorted(t_ts, cutoff_ts, side="left")
    t_start = np.searchsorted(t_ts, cutoff_ts - window_ms, side="left")
    return (cum_s[t_end] - cum_s[t_start]) / np.maximum(ref_depth, 1e-9)


def _trade_flow_rolling_vol_strict(
    trades: TradeTickStream,
    cutoff_ts: NDArray[np.int64],
    window_ms: int,
    ref_window_ms: int,
) -> NDArray[np.float64]:
    """Scale signed trade volume in [c - window, c) by rolling average volume per window."""
    t_ts = trades.ts_ms
    t_qty = trades.qty
    signed = np.where(trades.is_sell, -t_qty, t_qty)
    n_t = len(trades)

    cum_s = np.empty(n_t + 1, dtype=np.float64)
    cum_s[0] = 0.0
    np.cumsum(signed, out=cum_s[1:])

    cum_a = np.empty(n_t + 1, dtype=np.float64)
    cum_a[0] = 0.0
    np.cumsum(t_qty, out=cum_a[1:])

    t_end = np.searchsorted(t_ts, cutoff_ts, side="left")
    t_start = np.searchsorted(t_ts, cutoff_ts - window_ms, side="left")
    t_ref_start = np.searchsorted(t_ts, cutoff_ts - ref_window_ms, side="left")

    signed_win = cum_s[t_end] - cum_s[t_start]
    ref_vol = (cum_a[t_end] - cum_a[t_ref_start]) * (float(window_ms) / float(ref_window_ms))
    abs_win = cum_a[t_end] - cum_a[t_start]
    denom = np.where(ref_vol > 1e-12, ref_vol, np.maximum(abs_win, 1e-9))
    return np.where(abs_win > 0.0, signed_win / denom, 0.0)


def _asof_join_peer_df(
    target_decision_ts: NDArray[np.int64],
    peer_df: pl.DataFrame,
    *,
    delay_ms: int,
    max_age_ms: int,
    source_cols: Sequence[str],
) -> dict[str, NDArray[np.float64]]:
    if "decision_time_ms" not in peer_df.columns:
        raise ValueError("peer_df must contain 'decision_time_ms'")
    missing = [col for col in source_cols if col not in peer_df.columns]
    if missing:
        raise ValueError(f"peer_df missing columns: {missing}")

    left = pl.DataFrame({"_cutoff_ms": target_decision_ts - int(delay_ms)})
    right = peer_df.select(["decision_time_ms", *source_cols]).sort("decision_time_ms")
    joined = left.join_asof(
        right,
        left_on="_cutoff_ms",
        right_on="decision_time_ms",
        strategy="backward",
        tolerance=int(max_age_ms),
    )
    return {
        col: np.asarray(joined[col].cast(pl.Float64).fill_null(np.nan).to_numpy(), dtype=np.float64)
        for col in source_cols
    }


def compute_forward_target(
    decision_times_ms: NDArray[np.int64] | Sequence[int],
    quotes: QuoteTickStream,
    *,
    latency_ms: int = 0,
    horizon_ms: int = 1_000,
    min_tick: float | int | str = 0.01,
    label_mode: str = "half_spread",
    compute_labels: bool = True,
) -> ForwardTarget:
    """Compute exact forward mid-return, executable taker gross returns, and decimal 3-class labels.

    Entry quote is the first raw quote at ``t >= d + latency_ms``; exit quote is
    the first raw quote at ``t >= d + latency_ms + horizon_ms``.
    """
    if latency_ms < 0:
        raise ValueError("latency_ms must be non-negative")
    if horizon_ms <= 0:
        raise ValueError("horizon_ms must be positive")

    d_ts = np.asarray(decision_times_ms, dtype=np.int64)
    n_d = int(d_ts.shape[0])
    n_q = len(quotes)

    entry_ts = np.full(n_d, -1, dtype=np.int64)
    exit_ts = np.full(n_d, -1, dtype=np.int64)
    entry_bid = np.full(n_d, np.nan, dtype=np.float64)
    entry_ask = np.full(n_d, np.nan, dtype=np.float64)
    exit_bid = np.full(n_d, np.nan, dtype=np.float64)
    exit_ask = np.full(n_d, np.nan, dtype=np.float64)
    mid_ret_bps = np.full(n_d, np.nan, dtype=np.float64)
    long_gross_bps = np.full(n_d, np.nan, dtype=np.float64)
    short_gross_bps = np.full(n_d, np.nan, dtype=np.float64)
    valid = np.zeros(n_d, dtype=np.bool_)
    labels: NDArray[np.int8] | None = np.zeros(n_d, dtype=np.int8) if compute_labels else None

    if n_d == 0 or n_q == 0:
        return ForwardTarget(
            latency_ms=latency_ms,
            horizon_ms=horizon_ms,
            valid=valid,
            entry_ts_ms=entry_ts,
            exit_ts_ms=exit_ts,
            entry_bid=entry_bid,
            entry_ask=entry_ask,
            exit_bid=exit_bid,
            exit_ask=exit_ask,
            mid_ret_bps=mid_ret_bps,
            long_gross_bps=long_gross_bps,
            short_gross_bps=short_gross_bps,
            label=labels,
        )

    q_ts = quotes.ts_ms
    entry_idx = np.searchsorted(q_ts, d_ts + int(latency_ms), side="left")
    exit_idx = np.searchsorted(q_ts, d_ts + int(latency_ms) + int(horizon_ms), side="left")
    valid = (entry_idx < n_q) & (exit_idx < n_q)

    if bool(valid.any()):
        e_i = entry_idx[valid]
        x_i = exit_idx[valid]
        eb = quotes.bid[e_i]
        ea = quotes.ask[e_i]
        xb = quotes.bid[x_i]
        xa = quotes.ask[x_i]
        em = 0.5 * (eb + ea)
        xm = 0.5 * (xb + xa)

        entry_ts[valid] = q_ts[e_i]
        exit_ts[valid] = q_ts[x_i]
        entry_bid[valid] = eb
        entry_ask[valid] = ea
        exit_bid[valid] = xb
        exit_ask[valid] = xa
        mid_ret_bps[valid] = 10_000.0 * (xm - em) / em
        long_gross_bps[valid] = 10_000.0 * (xb - ea) / ea
        short_gross_bps[valid] = 10_000.0 * (eb - xa) / eb

        if compute_labels and labels is not None:
            labels[valid] = exact_label_array(eb, ea, xb, xa, min_tick=min_tick, mode=label_mode)

    return ForwardTarget(
        latency_ms=latency_ms,
        horizon_ms=horizon_ms,
        valid=valid,
        entry_ts_ms=entry_ts,
        exit_ts_ms=exit_ts,
        entry_bid=entry_bid,
        entry_ask=entry_ask,
        exit_bid=exit_bid,
        exit_ask=exit_ask,
        mid_ret_bps=mid_ret_bps,
        long_gross_bps=long_gross_bps,
        short_gross_bps=short_gross_bps,
        label=labels,
    )


def compute_forward_targets(
    decision_times_ms: NDArray[np.int64] | Sequence[int],
    quotes: QuoteTickStream,
    *,
    latencies_ms: Sequence[int],
    horizons_ms: Sequence[int],
    min_tick: float | int | str = 0.01,
    label_mode: str = "half_spread",
    compute_labels: bool = True,
) -> dict[tuple[int, int], ForwardTarget]:
    """Compute forward targets over a full ``(latency_ms, horizon_ms)`` grid."""
    d_ts = np.asarray(decision_times_ms, dtype=np.int64)
    results: dict[tuple[int, int], ForwardTarget] = {}
    for latency in latencies_ms:
        for horizon in horizons_ms:
            results[(int(latency), int(horizon))] = compute_forward_target(
                d_ts,
                quotes,
                latency_ms=int(latency),
                horizon_ms=int(horizon),
                min_tick=min_tick,
                label_mode=label_mode,
                compute_labels=compute_labels,
            )
    return results


def attach_target(df: pl.DataFrame, target: ForwardTarget, *, suffix: str = "") -> pl.DataFrame:
    """Attach a ForwardTarget's columns to a feature DataFrame."""
    if df.height != target.valid.shape[0]:
        raise ValueError(f"Row count mismatch: DataFrame has {df.height}, target has {target.valid.shape[0]}")
    cols: list[pl.Series] = [
        pl.Series(f"target_valid{suffix}", target.valid, dtype=pl.Boolean),
        pl.Series(f"entry_ts_ms{suffix}", target.entry_ts_ms, dtype=pl.Int64),
        pl.Series(f"exit_ts_ms{suffix}", target.exit_ts_ms, dtype=pl.Int64),
        pl.Series(f"entry_bid{suffix}", target.entry_bid, dtype=pl.Float64),
        pl.Series(f"entry_ask{suffix}", target.entry_ask, dtype=pl.Float64),
        pl.Series(f"exit_bid{suffix}", target.exit_bid, dtype=pl.Float64),
        pl.Series(f"exit_ask{suffix}", target.exit_ask, dtype=pl.Float64),
        pl.Series(f"mid_ret_bps{suffix}", target.mid_ret_bps, dtype=pl.Float64),
        pl.Series(f"long_gross_bps{suffix}", target.long_gross_bps, dtype=pl.Float64),
        pl.Series(f"short_gross_bps{suffix}", target.short_gross_bps, dtype=pl.Float64),
    ]
    if target.label is not None:
        cols.append(pl.Series(f"label{suffix}", target.label, dtype=pl.Int8))
    return df.with_columns(cols)
