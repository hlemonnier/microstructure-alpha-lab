from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from lob_forge.data_sources import NormalizedL2Row

DEFAULT_PRICE_SCALE = 100_000_000
DEFAULT_SIZE_SCALE = 100_000_000
DEFAULT_OFI_LEVELS = 5
INT64_MAX = (1 << 63) - 1
MAX_TICK_VALUE = INT64_MAX // 4


class L2EventType(IntEnum):
    SNAPSHOT = 0
    DELTA = 1


class L2Side(IntEnum):
    BID = 0
    ASK = 1


class L2ErrorCode(IntEnum):
    OK = 0
    NULL_POINTER = 1
    EMPTY_EVENT = 2
    INVALID_EVENT_TYPE = 3
    INVALID_SIDE = 4
    INVALID_PRICE = 5
    INVALID_SIZE = 6
    INVALID_TIMESTAMP = 7
    MISSING_SEQUENCE = 8
    BACKWARD_TIMESTAMP = 9
    BACKWARD_LOCAL_TIMESTAMP = 10
    DUPLICATE_LEVEL_IN_EVENT = 11
    NEEDS_RESNAPSHOT = 12
    BACKWARD_SEQUENCE = 13
    DUPLICATE_SEQUENCE = 14
    SEQUENCE_GAP = 15
    CROSSED_BOOK = 16
    EVENT_NOT_BEGUN = 17
    INVALID_CONFIG = 18
    PRECISION_OVERFLOW = 19


_ERROR_MESSAGES: dict[int, str] = {
    L2ErrorCode.OK: "ok",
    L2ErrorCode.NULL_POINTER: "null pointer argument",
    L2ErrorCode.EMPTY_EVENT: "empty L2 event",
    L2ErrorCode.INVALID_EVENT_TYPE: "event_type must be snapshot or delta",
    L2ErrorCode.INVALID_SIDE: "side must be bid or ask",
    L2ErrorCode.INVALID_PRICE: "price must be finite and positive",
    L2ErrorCode.INVALID_SIZE: "size must be finite and non-negative",
    L2ErrorCode.INVALID_TIMESTAMP: "timestamp must be a non-negative integer",
    L2ErrorCode.MISSING_SEQUENCE: "sequence or update_id is required",
    L2ErrorCode.BACKWARD_TIMESTAMP: "exchange_timestamp moved backward",
    L2ErrorCode.BACKWARD_LOCAL_TIMESTAMP: "local_timestamp moved backward",
    L2ErrorCode.DUPLICATE_LEVEL_IN_EVENT: "duplicate update of side/price in one message",
    L2ErrorCode.NEEDS_RESNAPSHOT: "delta requires an initial valid snapshot or resnapshot",
    L2ErrorCode.BACKWARD_SEQUENCE: "sequence moved backward",
    L2ErrorCode.DUPLICATE_SEQUENCE: "duplicate update or backward sequence",
    L2ErrorCode.SEQUENCE_GAP: "sequence gap requires resnapshot",
    L2ErrorCode.CROSSED_BOOK: "crossed book after atomic message",
    L2ErrorCode.EVENT_NOT_BEGUN: "no active staged event; call begin_event first",
    L2ErrorCode.INVALID_CONFIG: "invalid order book configuration",
    L2ErrorCode.PRECISION_OVERFLOW: "price or size overflows int64 tick representation",
}


def error_message(error_code: int) -> str:
    return _ERROR_MESSAGES.get(int(error_code), "unknown L2 error")


def quantize_price(price: float, scale: int) -> tuple[L2ErrorCode, int]:
    if not math.isfinite(price) or price <= 0.0:
        return L2ErrorCode.INVALID_PRICE, 0
    scaled = price * float(scale)
    if not math.isfinite(scaled) or scaled >= float(MAX_TICK_VALUE):
        return L2ErrorCode.PRECISION_OVERFLOW, 0
    ticks = int(math.floor(scaled + 0.5))
    if ticks <= 0 or ticks >= MAX_TICK_VALUE:
        return L2ErrorCode.INVALID_PRICE, 0
    return L2ErrorCode.OK, ticks


def quantize_size(size: float, scale: int) -> tuple[L2ErrorCode, int]:
    if not math.isfinite(size) or size < 0.0:
        return L2ErrorCode.INVALID_SIZE, 0
    if size == 0.0:
        return L2ErrorCode.OK, 0
    scaled = size * float(scale)
    if not math.isfinite(scaled) or scaled >= float(MAX_TICK_VALUE):
        return L2ErrorCode.PRECISION_OVERFLOW, 0
    ticks = int(math.floor(scaled + 0.5))
    if ticks <= 0 or ticks >= MAX_TICK_VALUE:
        return L2ErrorCode.INVALID_SIZE, 0
    return L2ErrorCode.OK, ticks


@dataclass(frozen=True)
class BookLevel:
    price: float
    size: float


@dataclass(frozen=True)
class BookMetrics:
    error_code: int
    bid_levels: int
    ask_levels: int
    segment: int
    initialized: bool
    needs_resnapshot: bool
    best_bid_ticks: int
    best_ask_ticks: int
    spread_ticks: int
    best_bid: float
    best_ask: float
    best_bid_size: float
    best_ask_size: float
    mid: float
    microprice: float
    top_imbalance: float
    ofi_l1: float
    multi_level_ofi: float
    depth_imbalance_k: float

    @property
    def ok(self) -> bool:
        return self.error_code == L2ErrorCode.OK


@dataclass(frozen=True)
class L2BookSnapshot:
    bids: list[BookLevel]
    asks: list[BookLevel]
    crossed: bool

    @property
    def best_bid(self) -> BookLevel | None:
        return self.bids[0] if self.bids else None

    @property
    def best_ask(self) -> BookLevel | None:
        return self.asks[0] if self.asks else None


@dataclass(frozen=True)
class ReplayUpdate:
    row_index: int
    event_type: str
    side: str
    price: float
    size: float
    sequence_gap: bool
    reset: bool
    crossed: bool
    best_bid: float | None
    best_ask: float | None
    duplicate_update: bool = False
    needs_resnapshot: bool = False


@dataclass(frozen=True)
class ReplayValidation:
    rows_checked: int
    errors: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.errors


class OrderBookReplayer:
    """Row-level replay diagnostic. Use AtomicOrderBookReplayer for observations.

    Intermediate per-row states may be crossed while an exchange message is being
    expanded. They are deliberately not the source for training or validation.
    """

    def __init__(self, *, max_sequence_step: int = 1) -> None:
        if max_sequence_step <= 0:
            raise ValueError("max_sequence_step must be positive")
        self.max_sequence_step = max_sequence_step
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.last_sequence: int | None = None
        self.last_update_id: int | None = None
        self.needs_resnapshot = False
        self._active_snapshot_key: tuple[int, int | None, int | None] | None = None
        self._seen_delta_keys: set[tuple[int, int | None, int | None, str, float]] = set()

    def apply(self, row: NormalizedL2Row, *, row_index: int = 0) -> ReplayUpdate:
        _validate_row(row)
        reset = False
        duplicate_update = self._detect_duplicate_update(row)
        sequence_gap = self._detect_sequence_gap(row)

        if row.event_type == "snapshot":
            sequence_gap = False
            snapshot_key = (row.exchange_timestamp, row.sequence, row.update_id)
            if snapshot_key != self._active_snapshot_key:
                self.bids.clear()
                self.asks.clear()
                self._seen_delta_keys.clear()
                self._active_snapshot_key = snapshot_key
                reset = True
                self.last_sequence = row.sequence
                self.last_update_id = row.update_id
            self.needs_resnapshot = False
        else:
            self._active_snapshot_key = None
            if sequence_gap or duplicate_update or self.needs_resnapshot:
                self.bids.clear()
                self.asks.clear()
                self.needs_resnapshot = True
                reset = True
                snapshot = self.snapshot(depth=1)
                return ReplayUpdate(
                    row_index=row_index,
                    event_type=row.event_type,
                    side=row.side,
                    price=row.price,
                    size=row.size,
                    sequence_gap=sequence_gap,
                    reset=reset,
                    needs_resnapshot=self.needs_resnapshot,
                    crossed=snapshot.crossed,
                    best_bid=snapshot.best_bid.price if snapshot.best_bid else None,
                    best_ask=snapshot.best_ask.price if snapshot.best_ask else None,
                    duplicate_update=duplicate_update,
                )

        levels = self.bids if row.side == "bid" else self.asks
        if row.size <= 0.0:
            levels.pop(row.price, None)
        else:
            levels[row.price] = row.size

        if row.sequence is not None:
            self.last_sequence = row.sequence if self.last_sequence is None else max(self.last_sequence, row.sequence)
        if row.update_id is not None:
            self.last_update_id = (
                row.update_id if self.last_update_id is None else max(self.last_update_id, row.update_id)
            )

        snapshot = self.snapshot(depth=1)
        return ReplayUpdate(
            row_index=row_index,
            event_type=row.event_type,
            side=row.side,
            price=row.price,
            size=row.size,
            sequence_gap=sequence_gap,
            reset=reset,
            needs_resnapshot=self.needs_resnapshot,
            crossed=snapshot.crossed,
            best_bid=snapshot.best_bid.price if snapshot.best_bid else None,
            best_ask=snapshot.best_ask.price if snapshot.best_ask else None,
            duplicate_update=duplicate_update,
        )

    def snapshot(self, *, depth: int) -> L2BookSnapshot:
        if depth <= 0:
            raise ValueError("depth must be positive")
        bids = [
            BookLevel(price, size)
            for price, size in sorted(self.bids.items(), key=lambda item: item[0], reverse=True)[:depth]
        ]
        asks = [BookLevel(price, size) for price, size in sorted(self.asks.items(), key=lambda item: item[0])[:depth]]
        crossed = bool(bids and asks and bids[0].price >= asks[0].price)
        return L2BookSnapshot(bids=bids, asks=asks, crossed=crossed)

    def top_n_tensor(self, *, depth: int, pad: bool = True) -> list[list[float]]:
        snapshot = self.snapshot(depth=depth)
        rows: list[list[float]] = []
        for index in range(depth):
            bid = snapshot.bids[index] if index < len(snapshot.bids) else None
            ask = snapshot.asks[index] if index < len(snapshot.asks) else None
            if not pad and bid is None and ask is None:
                continue
            rows.append(
                [
                    ask.price if ask else 0.0,
                    ask.size if ask else 0.0,
                    bid.price if bid else 0.0,
                    bid.size if bid else 0.0,
                ]
            )
        return rows

    def _detect_duplicate_update(self, row: NormalizedL2Row) -> bool:
        if row.event_type != "delta":
            return False
        key = (row.exchange_timestamp, row.sequence, row.update_id, row.side, row.price)
        if key in self._seen_delta_keys:
            return True
        self._seen_delta_keys.add(key)
        return False

    def _detect_sequence_gap(self, row: NormalizedL2Row) -> bool:
        gap = False
        venue = (row.venue or "").lower()
        update_id_is_primary = venue == "bybit" and row.update_id is not None
        if (
            row.sequence is not None
            and self.last_sequence is not None
            and not update_id_is_primary
            and (row.sequence < self.last_sequence or row.sequence > self.last_sequence + self.max_sequence_step)
        ):
            gap = True
        if (
            row.update_id is not None
            and self.last_update_id is not None
            and (row.update_id < self.last_update_id or row.update_id > self.last_update_id + self.max_sequence_step)
        ):
            gap = True
        return gap


def replay_l2_rows(
    rows: Iterable[NormalizedL2Row],
    *,
    depth: int = 10,
    max_sequence_step: int = 1,
) -> tuple[OrderBookReplayer, list[ReplayUpdate], list[L2BookSnapshot]]:
    replayer = OrderBookReplayer(max_sequence_step=max_sequence_step)
    updates: list[ReplayUpdate] = []
    snapshots: list[L2BookSnapshot] = []
    for index, row in enumerate(rows, start=1):
        updates.append(replayer.apply(row, row_index=index))
        snapshots.append(replayer.snapshot(depth=depth))
    return replayer, updates, snapshots


def validate_monotonic_snapshot(snapshot: L2BookSnapshot) -> list[str]:
    errors: list[str] = []
    bid_prices = [level.price for level in snapshot.bids]
    ask_prices = [level.price for level in snapshot.asks]
    if bid_prices != sorted(bid_prices, reverse=True):
        errors.append("bid prices are not descending")
    if ask_prices != sorted(ask_prices):
        errors.append("ask prices are not ascending")
    if snapshot.crossed:
        errors.append("book is crossed")
    return errors


def validate_l2_replay_contract(
    rows: Iterable[NormalizedL2Row],
    *,
    max_sequence_step: int = 1,
) -> ReplayValidation:
    replayer = AtomicOrderBookReplayer(max_sequence_step=max_sequence_step)
    errors: list[str] = []
    count = 0
    previous_row: NormalizedL2Row | None = None
    for event in iter_l2_events(rows):
        count += len(event)
        row = event[0]
        if previous_row is not None:
            if row.exchange_timestamp < previous_row.exchange_timestamp:
                errors.append(f"through row {count}: exchange_timestamp moved backward")
            prior = previous_row.update_id if row.update_id is not None else previous_row.sequence
            current = row.update_id if row.update_id is not None else row.sequence
            if (
                row.event_type == "delta"
                and prior is not None
                and current is not None
                and current > prior + max_sequence_step
            ):
                errors.append(f"through row {count}: sequence gap requires resnapshot")
        previous_row = row
        try:
            replayer.apply_event(event)
        except ValueError as exc:
            errors.append(f"through row {count}: {exc}")
    return ReplayValidation(rows_checked=count, errors=tuple(errors))


def _validate_row(row: NormalizedL2Row) -> None:
    if row.event_type not in {"snapshot", "delta"}:
        raise ValueError("event_type must be snapshot or delta")
    if row.side not in {"bid", "ask"}:
        raise ValueError("side must be bid or ask")
    if not math.isfinite(row.price) or row.price <= 0.0:
        raise ValueError("price must be finite and positive")
    if not math.isfinite(row.size) or row.size < 0.0:
        raise ValueError("size must be finite and non-negative")
    for name in ("exchange_timestamp", "local_timestamp", "publisher_timestamp", "sequence", "update_id"):
        value = getattr(row, name)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            raise ValueError(f"{name} must be a non-negative integer")


def l2_event_key(row: NormalizedL2Row) -> tuple[Any, ...]:
    """Identity of one exchange message, shared by ingestion and every tensor reader."""
    return (
        row.venue,
        row.symbol,
        row.event_type,
        row.exchange_timestamp,
        row.local_timestamp,
        row.sequence,
        row.update_id,
    )


def l2_event_errors(event: Sequence[NormalizedL2Row], identity: tuple[str | None, str | None] | None) -> list[str]:
    """Row-level faults that both replay engines reject before touching the book."""
    row = event[0]
    errors: list[str] = []
    if not row.venue or not row.symbol:
        errors.append("L2 event requires venue and symbol")
    if identity is not None and (row.venue, row.symbol) != identity:
        errors.append("mixed venue/symbol in one replay stream")
    first_key = l2_event_key(row)
    for item in event:
        try:
            _validate_row(item)
        except ValueError as exc:
            errors.append(str(exc))
        if l2_event_key(item) != first_key:
            errors.append("inconsistent message identity")
    return errors


def iter_l2_events(rows: Iterable[NormalizedL2Row], *, max_rows: int | None = None) -> Iterator[list[NormalizedL2Row]]:
    """Yield whole messages only; a row budget never fabricates a partial book update."""
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows must be positive")
    pending: list[NormalizedL2Row] = []
    key: tuple[Any, ...] | None = None
    emitted = 0
    for row in rows:
        next_key = l2_event_key(row)
        if pending and next_key != key:
            if max_rows is not None and emitted + len(pending) > max_rows:
                return
            yield pending
            emitted += len(pending)
            if max_rows is not None and emitted >= max_rows:
                return
            pending = []
        key = next_key
        pending.append(row)
    if pending and (max_rows is None or emitted + len(pending) <= max_rows):
        yield pending


class AtomicOrderBookReplayer:
    """Strict single-instrument integer-tick atomic L2 order book replayer.

    Shares exact integer-tick quantization, fail-closed atomic commit semantics,
    and per-event microstructure features (mid, microprice, top_imbalance,
    multi-level Cont-Kukanov-Stoikov OFI, depth_imbalance_k) with the C++17
    `lob_forge::AtomicOrderBook` engine.
    """

    def __init__(
        self,
        *,
        max_sequence_step: int = 1,
        price_scale: int = DEFAULT_PRICE_SCALE,
        size_scale: int = DEFAULT_SIZE_SCALE,
        ofi_levels: int = DEFAULT_OFI_LEVELS,
    ) -> None:
        if max_sequence_step <= 0:
            raise ValueError("max_sequence_step must be positive")
        if price_scale <= 0 or price_scale > MAX_TICK_VALUE:
            raise ValueError("price_scale must be a positive int64 scale")
        if size_scale <= 0 or size_scale > MAX_TICK_VALUE:
            raise ValueError("size_scale must be a positive int64 scale")
        if ofi_levels <= 0 or ofi_levels > 1024:
            raise ValueError("ofi_levels must be between 1 and 1024")
        self.max_sequence_step = max_sequence_step
        self.price_scale = price_scale
        self.size_scale = size_scale
        self.ofi_levels = ofi_levels
        self._bid_ticks: dict[int, int] = {}
        self._ask_ticks: dict[int, int] = {}
        self._prev_top_bids: list[tuple[int, int]] = []
        self._prev_top_asks: list[tuple[int, int]] = []
        self.identity: tuple[str | None, str | None] | None = None
        self.last_timestamp: int | None = None
        self.last_local_timestamp: int | None = None
        self.last_sequence: int | None = None
        self.last_update_id: int | None = None
        self.initialized = False
        self.needs_resnapshot = False
        self.segment = -1
        self.events_applied = 0
        self.events_rejected = 0
        self._last_metrics = self._build_metrics(L2ErrorCode.OK, 0.0, 0.0)

    @property
    def bids(self) -> dict[float, float]:
        p_scale = float(self.price_scale)
        s_scale = float(self.size_scale)
        return {px / p_scale: sz / s_scale for px, sz in self._bid_ticks.items()}

    @property
    def asks(self) -> dict[float, float]:
        p_scale = float(self.price_scale)
        s_scale = float(self.size_scale)
        return {px / p_scale: sz / s_scale for px, sz in self._ask_ticks.items()}

    def reset(self) -> None:
        self._bid_ticks.clear()
        self._ask_ticks.clear()
        self._prev_top_bids.clear()
        self._prev_top_asks.clear()
        self.identity = None
        self.last_timestamp = None
        self.last_local_timestamp = None
        self.last_sequence = None
        self.last_update_id = None
        self.initialized = False
        self.needs_resnapshot = False
        self.segment = -1
        self.events_applied = 0
        self.events_rejected = 0
        self._last_metrics = self._build_metrics(L2ErrorCode.OK, 0.0, 0.0)

    def metrics(self) -> BookMetrics:
        return self._last_metrics

    def snapshot(self, *, depth: int | None = None) -> L2BookSnapshot:
        if depth is not None and depth <= 0:
            raise ValueError("depth must be positive")
        p_scale = float(self.price_scale)
        s_scale = float(self.size_scale)
        sorted_bids = sorted(self._bid_ticks.items(), reverse=True)
        sorted_asks = sorted(self._ask_ticks.items())
        if depth is not None:
            sorted_bids = sorted_bids[:depth]
            sorted_asks = sorted_asks[:depth]
        bids = [BookLevel(p / p_scale, s / s_scale) for p, s in sorted_bids]
        asks = [BookLevel(p / p_scale, s / s_scale) for p, s in sorted_asks]
        crossed = bool(bids and asks and bids[0].price >= asks[0].price)
        return L2BookSnapshot(bids=bids, asks=asks, crossed=crossed)

    def apply_raw_doubles(
        self,
        event_type: int,
        exchange_timestamp: int,
        local_timestamp: int,
        sequence: int,
        update_id: int,
        levels: Sequence[tuple[int, float, float]],
    ) -> BookMetrics:
        if not levels:
            return self._fail_closed(L2ErrorCode.EMPTY_EVENT)
        header_err = self._validate_header(event_type, exchange_timestamp, local_timestamp, sequence, update_id)
        if header_err != L2ErrorCode.OK:
            return self._fail_closed(header_err)

        tick_levels: list[tuple[int, int, int]] = []
        p_scale = self.price_scale
        s_scale = self.size_scale
        for side, price, size in levels:
            if side not in (L2Side.BID, L2Side.ASK):
                return self._fail_closed(L2ErrorCode.INVALID_SIDE)
            p_err, p_ticks = quantize_price(price, p_scale)
            if p_err != L2ErrorCode.OK:
                return self._fail_closed(p_err)
            s_err, s_ticks = quantize_size(size, s_scale)
            if s_err != L2ErrorCode.OK:
                return self._fail_closed(s_err)
            tick_levels.append((side, p_ticks, s_ticks))

        return self.apply_raw_ticks(
            event_type,
            exchange_timestamp,
            local_timestamp,
            sequence,
            update_id,
            tick_levels,
        )

    def apply_raw_ticks(
        self,
        event_type: int,
        exchange_timestamp: int,
        local_timestamp: int,
        sequence: int,
        update_id: int,
        levels: Sequence[tuple[int, int, int]],
    ) -> BookMetrics:
        if not levels:
            return self._fail_closed(L2ErrorCode.EMPTY_EVENT)
        header_err = self._validate_header(event_type, exchange_timestamp, local_timestamp, sequence, update_id)
        if header_err != L2ErrorCode.OK:
            return self._fail_closed(header_err)

        for side, p_ticks, s_ticks in levels:
            if side not in (L2Side.BID, L2Side.ASK):
                return self._fail_closed(L2ErrorCode.INVALID_SIDE)
            if p_ticks <= 0 or p_ticks >= MAX_TICK_VALUE:
                return self._fail_closed(L2ErrorCode.INVALID_PRICE)
            if s_ticks < 0 or s_ticks >= MAX_TICK_VALUE:
                return self._fail_closed(L2ErrorCode.INVALID_SIZE)
        if len({(side, p_ticks) for side, p_ticks, _ in levels}) != len(levels):
            return self._fail_closed(L2ErrorCode.DUPLICATE_LEVEL_IN_EVENT)

        use_update_id = update_id >= 0
        primary = update_id if use_update_id else sequence
        previous_opt = self.last_update_id if use_update_id else self.last_sequence
        previous = -1 if previous_opt is None else previous_opt

        if event_type == L2EventType.DELTA:
            if not self.initialized:
                return self._fail_closed(L2ErrorCode.NEEDS_RESNAPSHOT)
            if self.last_sequence is not None and sequence >= 0 and sequence < self.last_sequence:
                return self._fail_closed(L2ErrorCode.BACKWARD_SEQUENCE)
            if previous >= 0 and primary >= 0:
                if primary == previous:
                    return self._fail_closed(L2ErrorCode.DUPLICATE_SEQUENCE)
                if primary < previous:
                    return self._fail_closed(L2ErrorCode.BACKWARD_SEQUENCE)
                if primary - previous > self.max_sequence_step:
                    return self._fail_closed(L2ErrorCode.SEQUENCE_GAP)

        if event_type == L2EventType.SNAPSHOT:
            next_bids: dict[int, int] = {}
            next_asks: dict[int, int] = {}
            for side, p_ticks, s_ticks in levels:
                if s_ticks == 0:
                    continue
                if side == L2Side.BID:
                    next_bids[p_ticks] = s_ticks
                else:
                    next_asks[p_ticks] = s_ticks
            if next_bids and next_asks and max(next_bids) >= min(next_asks):
                return self._fail_closed(L2ErrorCode.CROSSED_BOOK)
            self._bid_ticks = next_bids
            self._ask_ticks = next_asks
        else:
            # Atomic delta application with rollback on crossed book.
            undo: list[tuple[int, int, bool, int]] = []
            for side, p_ticks, s_ticks in levels:
                book_side = self._bid_ticks if side == L2Side.BID else self._ask_ticks
                had_prev = p_ticks in book_side
                old_sz = book_side[p_ticks] if had_prev else 0
                if s_ticks == 0:
                    if had_prev:
                        undo.append((side, p_ticks, True, old_sz))
                        del book_side[p_ticks]
                else:
                    undo.append((side, p_ticks, had_prev, old_sz))
                    book_side[p_ticks] = s_ticks
            if self._bid_ticks and self._ask_ticks and max(self._bid_ticks) >= min(self._ask_ticks):
                for side, p_ticks, had_prev, old_sz in reversed(undo):
                    book_side = self._bid_ticks if side == L2Side.BID else self._ask_ticks
                    if had_prev:
                        book_side[p_ticks] = old_sz
                    else:
                        book_side.pop(p_ticks, None)
                return self._fail_closed(L2ErrorCode.CROSSED_BOOK)

        new_epoch = not self.initialized or previous < 0 or primary < 0 or primary != previous + 1
        reset_ofi_epoch = event_type == L2EventType.SNAPSHOT and new_epoch

        top_bids = sorted(self._bid_ticks.items(), reverse=True)[: self.ofi_levels]
        top_asks = sorted(self._ask_ticks.items())[: self.ofi_levels]

        ofi_l1, multi_level_ofi = self._compute_ofi(reset_ofi_epoch, top_bids, top_asks)
        self._prev_top_bids = top_bids
        self._prev_top_asks = top_asks

        self.last_timestamp = exchange_timestamp
        if local_timestamp >= 0:
            self.last_local_timestamp = local_timestamp
        self.last_sequence = sequence if sequence >= 0 else None
        self.last_update_id = update_id if update_id >= 0 else None
        self.initialized = True
        self.needs_resnapshot = False
        if reset_ofi_epoch:
            self.segment += 1
        self.events_applied += 1

        self._last_metrics = self._build_metrics(
            L2ErrorCode.OK,
            ofi_l1,
            multi_level_ofi,
            top_bids=top_bids,
            top_asks=top_asks,
        )
        return self._last_metrics

    def apply_event_with_metrics(self, event: list[NormalizedL2Row]) -> tuple[L2BookSnapshot, BookMetrics]:
        if not event:
            self._fail_closed(L2ErrorCode.EMPTY_EVENT)
            raise ValueError("empty L2 event")
        row = event[0]
        errors = l2_event_errors(event, self.identity)
        if errors:
            self._fail_closed(L2ErrorCode.INVALID_CONFIG)
            raise ValueError("; ".join(errors))

        event_type = L2EventType.SNAPSHOT if row.event_type == "snapshot" else L2EventType.DELTA
        levels: list[tuple[int, float, float]] = [
            (L2Side.BID if item.side == "bid" else L2Side.ASK, item.price, item.size) for item in event
        ]
        metrics = self.apply_raw_doubles(
            int(event_type),
            row.exchange_timestamp,
            -1 if row.local_timestamp is None else row.local_timestamp,
            -1 if row.sequence is None else row.sequence,
            -1 if row.update_id is None else row.update_id,
            levels,
        )
        if not metrics.ok:
            raise ValueError(error_message(metrics.error_code))
        self.identity = (row.venue, row.symbol)
        return self.snapshot(), metrics

    def apply_event(self, event: list[NormalizedL2Row]) -> L2BookSnapshot:
        snap, _ = self.apply_event_with_metrics(event)
        return snap

    def _validate_header(
        self,
        event_type: int,
        exchange_timestamp: int,
        local_timestamp: int,
        sequence: int,
        update_id: int,
    ) -> L2ErrorCode:
        if event_type not in (L2EventType.SNAPSHOT, L2EventType.DELTA):
            return L2ErrorCode.INVALID_EVENT_TYPE
        # The engines share int64 fields, so larger Python integers are invalid here as well.
        if not 0 <= exchange_timestamp <= INT64_MAX or not -1 <= local_timestamp <= INT64_MAX:
            return L2ErrorCode.INVALID_TIMESTAMP
        if (
            not -1 <= sequence <= INT64_MAX
            or not -1 <= update_id <= INT64_MAX
            or (sequence < 0 and update_id < 0)
        ):
            return L2ErrorCode.MISSING_SEQUENCE
        if self.last_timestamp is not None and exchange_timestamp < self.last_timestamp:
            return L2ErrorCode.BACKWARD_TIMESTAMP
        if (
            self.last_local_timestamp is not None
            and local_timestamp >= 0
            and local_timestamp < self.last_local_timestamp
        ):
            return L2ErrorCode.BACKWARD_LOCAL_TIMESTAMP
        return L2ErrorCode.OK

    def _fail_closed(self, code: L2ErrorCode) -> BookMetrics:
        self.initialized = False
        self.needs_resnapshot = True
        self.events_rejected += 1
        self._last_metrics = self._build_metrics(code, 0.0, 0.0)
        return self._last_metrics

    def _compute_ofi(
        self,
        is_new_epoch: bool,
        top_bids: list[tuple[int, int]],
        top_asks: list[tuple[int, int]],
    ) -> tuple[float, float]:
        if is_new_epoch:
            return 0.0, 0.0
        scale = float(self.size_scale)
        ofi_l1_ticks = 0.0
        ofi_sum_ticks = 0.0
        n_cb = len(top_bids)
        n_pb = len(self._prev_top_bids)
        n_ca = len(top_asks)
        n_pa = len(self._prev_top_asks)
        for i in range(self.ofi_levels):
            eb = 0.0
            if i < n_cb and i < n_pb:
                cb_p, cb_q = top_bids[i]
                pb_p, pb_q = self._prev_top_bids[i]
                if cb_p > pb_p:
                    eb = float(cb_q)
                elif cb_p == pb_p:
                    eb = float(cb_q - pb_q)
                else:
                    eb = -float(pb_q)
            elif i < n_cb:
                eb = float(top_bids[i][1])
            elif i < n_pb:
                eb = -float(self._prev_top_bids[i][1])

            ea = 0.0
            if i < n_ca and i < n_pa:
                ca_p, ca_q = top_asks[i]
                pa_p, pa_q = self._prev_top_asks[i]
                if ca_p < pa_p:
                    ea = float(ca_q)
                elif ca_p == pa_p:
                    ea = float(ca_q - pa_q)
                else:
                    ea = -float(pa_q)
            elif i < n_ca:
                ea = float(top_asks[i][1])
            elif i < n_pa:
                ea = -float(self._prev_top_asks[i][1])

            level_ofi = eb - ea
            if i == 0:
                ofi_l1_ticks = level_ofi
            ofi_sum_ticks += level_ofi
        return ofi_l1_ticks / scale, ofi_sum_ticks / scale

    def _build_metrics(
        self,
        error_code: L2ErrorCode,
        ofi_l1: float,
        multi_level_ofi: float,
        *,
        top_bids: list[tuple[int, int]] | None = None,
        top_asks: list[tuple[int, int]] | None = None,
    ) -> BookMetrics:
        p_scale = float(self.price_scale)
        s_scale = float(self.size_scale)
        nan = math.nan

        if top_bids is None:
            top_bids = sorted(self._bid_ticks.items(), reverse=True)[: self.ofi_levels]
        if top_asks is None:
            top_asks = sorted(self._ask_ticks.items())[: self.ofi_levels]

        has_bid = len(top_bids) > 0
        has_ask = len(top_asks) > 0

        if has_bid:
            best_bid_ticks, best_bid_sz_ticks = top_bids[0]
            best_bid = float(best_bid_ticks) / p_scale
            best_bid_size = float(best_bid_sz_ticks) / s_scale
        else:
            best_bid_ticks = 0
            best_bid = nan
            best_bid_size = 0.0

        if has_ask:
            best_ask_ticks, best_ask_sz_ticks = top_asks[0]
            best_ask = float(best_ask_ticks) / p_scale
            best_ask_size = float(best_ask_sz_ticks) / s_scale
        else:
            best_ask_ticks = 0
            best_ask = nan
            best_ask_size = 0.0

        if has_bid and has_ask:
            spread_ticks = best_ask_ticks - best_bid_ticks
            mid = 0.5 * (best_bid + best_ask)
            top_total = best_bid_size + best_ask_size
            if top_total > 0.0:
                microprice = (best_bid * best_ask_size + best_ask * best_bid_size) / top_total
                top_imbalance = (best_bid_size - best_ask_size) / top_total
            else:
                microprice = nan
                top_imbalance = nan
            # Add level by level in double precision, as C++ does. An exact integer sum rounds differently above 2**53.
            bid_depth = 0.0
            for _, sz in top_bids:
                bid_depth += float(sz)
            ask_depth = 0.0
            for _, sz in top_asks:
                ask_depth += float(sz)
            total_depth = bid_depth + ask_depth
            depth_imbalance_k = (bid_depth - ask_depth) / total_depth if total_depth > 0.0 else nan
        else:
            spread_ticks = -1
            mid = nan
            microprice = nan
            top_imbalance = nan
            depth_imbalance_k = nan

        return BookMetrics(
            error_code=int(error_code),
            bid_levels=len(self._bid_ticks),
            ask_levels=len(self._ask_ticks),
            segment=self.segment,
            initialized=self.initialized,
            needs_resnapshot=self.needs_resnapshot,
            best_bid_ticks=best_bid_ticks,
            best_ask_ticks=best_ask_ticks,
            spread_ticks=spread_ticks,
            best_bid=best_bid,
            best_ask=best_ask,
            best_bid_size=best_bid_size,
            best_ask_size=best_ask_size,
            mid=mid,
            microprice=microprice,
            top_imbalance=top_imbalance,
            ofi_l1=ofi_l1,
            multi_level_ofi=multi_level_ofi,
            depth_imbalance_k=depth_imbalance_k,
        )
