from __future__ import annotations

import ctypes
import math
import os
import platform
import struct
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lob_forge.data_sources import NormalizedL2Row
from lob_forge.l2_replay import (
    DEFAULT_OFI_LEVELS,
    DEFAULT_PRICE_SCALE,
    DEFAULT_SIZE_SCALE,
    INT64_MAX,
    MAX_TICK_VALUE,
    AtomicOrderBookReplayer,
    BookLevel,
    BookMetrics,
    L2BookSnapshot,
    L2ErrorCode,
    L2EventType,
    L2Side,
    error_message,
    l2_event_errors,
)


class _L2LevelTicksC(ctypes.Structure):
    _fields_ = [
        ("side", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("price_ticks", ctypes.c_int64),
        ("size_ticks", ctypes.c_int64),
    ]


class _L2LevelDoubleC(ctypes.Structure):
    _fields_ = [
        ("side", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("price", ctypes.c_double),
        ("size", ctypes.c_double),
    ]


class _L2EventHeaderC(ctypes.Structure):
    _fields_ = [
        ("event_type", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("exchange_timestamp", ctypes.c_int64),
        ("local_timestamp", ctypes.c_int64),
        ("sequence", ctypes.c_int64),
        ("update_id", ctypes.c_int64),
    ]


class _L2BookLevelOutC(ctypes.Structure):
    _fields_ = [
        ("price_ticks", ctypes.c_int64),
        ("size_ticks", ctypes.c_int64),
        ("price", ctypes.c_double),
        ("size", ctypes.c_double),
    ]


class _L2EventMetricsC(ctypes.Structure):
    _fields_ = [
        ("error_code", ctypes.c_int32),
        ("bid_levels", ctypes.c_int32),
        ("ask_levels", ctypes.c_int32),
        ("segment", ctypes.c_int32),
        ("initialized", ctypes.c_int32),
        ("needs_resnapshot", ctypes.c_int32),
        ("best_bid_ticks", ctypes.c_int64),
        ("best_ask_ticks", ctypes.c_int64),
        ("spread_ticks", ctypes.c_int64),
        ("best_bid", ctypes.c_double),
        ("best_ask", ctypes.c_double),
        ("best_bid_size", ctypes.c_double),
        ("best_ask_size", ctypes.c_double),
        ("mid", ctypes.c_double),
        ("microprice", ctypes.c_double),
        ("top_imbalance", ctypes.c_double),
        ("ofi_l1", ctypes.c_double),
        ("multi_level_ofi", ctypes.c_double),
        ("depth_imbalance_k", ctypes.c_double),
    ]


EVENT_HEADER_DTYPE = np.dtype(
    [
        ("event_type", "u1"),
        ("_pad", "u1", (7,)),
        ("exchange_timestamp", "=i8"),
        ("local_timestamp", "=i8"),
        ("sequence", "=i8"),
        ("update_id", "=i8"),
    ]
)

LEVEL_TICKS_DTYPE = np.dtype(
    [
        ("side", "u1"),
        ("_pad", "u1", (7,)),
        ("price_ticks", "=i8"),
        ("size_ticks", "=i8"),
    ]
)

EVENT_METRICS_DTYPE = np.dtype(
    [
        ("error_code", "=i4"),
        ("bid_levels", "=i4"),
        ("ask_levels", "=i4"),
        ("segment", "=i4"),
        ("initialized", "=i4"),
        ("needs_resnapshot", "=i4"),
        ("best_bid_ticks", "=i8"),
        ("best_ask_ticks", "=i8"),
        ("spread_ticks", "=i8"),
        ("best_bid", "=f8"),
        ("best_ask", "=f8"),
        ("best_bid_size", "=f8"),
        ("best_ask_size", "=f8"),
        ("mid", "=f8"),
        ("microprice", "=f8"),
        ("top_imbalance", "=f8"),
        ("ofi_l1", "=f8"),
        ("multi_level_ofi", "=f8"),
        ("depth_imbalance_k", "=f8"),
    ]
)


# Packed views of the ctypes structs above. One pack call is faster than setting each field and, unlike a
# ctypes assignment, it raises instead of silently wrapping an integer that does not fit.
_EVENT_HEADER_FORMAT = struct.Struct("=B7x4q")
_LEVEL_TICKS_FORMAT = struct.Struct("=B7x2q")
_EVENT_METRICS_FORMAT = struct.Struct("=6i3q10d")


def _int64(value: int) -> int:
    """Replace an integer outside int64 with -2, which the engine rejects in every field."""
    return int(value) if -INT64_MAX <= value <= INT64_MAX else -2


def _uint8(value: int) -> int:
    """Replace an event type or side outside uint8 with 255, which the engine rejects."""
    return int(value) if 0 <= value <= 255 else 255


def _metrics_from_c(raw: _L2EventMetricsC) -> BookMetrics:
    values = list(_EVENT_METRICS_FORMAT.unpack_from(raw))
    values[4:6] = map(bool, values[4:6])  # initialized, needs_resnapshot
    return BookMetrics(*values)


def _default_shared_lib_name() -> str:
    system = platform.system()
    if system == "Darwin":
        return "libl2_replay.dylib"
    if system == "Windows":
        return "l2_replay.dll"
    return "libl2_replay.so"


def find_library_path(library_path: Path | str | None = None) -> Path | None:
    if library_path is not None:
        candidate = Path(library_path)
        return candidate if candidate.is_file() else None

    env_path = os.environ.get("LOB_FORGE_CPP_LIB")
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate

    lib_name = _default_shared_lib_name()
    module_root = Path(__file__).resolve().parents[2]
    candidates = [
        module_root / "cpp" / lib_name,
        Path.cwd() / "cpp" / lib_name,
        module_root / "build" / lib_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def _configure_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_int64 = ctypes.c_int64
    c_int32 = ctypes.c_int32
    c_uint8 = ctypes.c_uint8
    c_size_t = ctypes.c_size_t
    c_double = ctypes.c_double

    lib.l2_book_create.argtypes = [c_int64, c_int64, c_int64, c_int32]
    lib.l2_book_create.restype = c_void_p

    lib.l2_book_destroy.argtypes = [c_void_p]
    lib.l2_book_destroy.restype = None

    lib.l2_book_reset.argtypes = [c_void_p]
    lib.l2_book_reset.restype = None

    lib.l2_book_begin_event.argtypes = [c_void_p, ctypes.POINTER(_L2EventHeaderC)]
    lib.l2_book_begin_event.restype = c_int32

    lib.l2_book_add_level_ticks.argtypes = [c_void_p, c_uint8, c_int64, c_int64]
    lib.l2_book_add_level_ticks.restype = c_int32

    lib.l2_book_add_level_double.argtypes = [c_void_p, c_uint8, c_double, c_double]
    lib.l2_book_add_level_double.restype = c_int32

    lib.l2_book_commit_event.argtypes = [c_void_p, ctypes.POINTER(_L2EventMetricsC)]
    lib.l2_book_commit_event.restype = c_int32

    lib.l2_book_abort_event.argtypes = [c_void_p]
    lib.l2_book_abort_event.restype = None

    if not hasattr(lib, "l2_book_reject_event"):
        raise RuntimeError(
            "C++ L2 replay shared library is out of date. Rebuild it with `bash scripts/build_cpp_l2_replay.sh`."
        )
    lib.l2_book_reject_event.argtypes = [c_void_p, c_int32]
    lib.l2_book_reject_event.restype = c_int32

    lib.l2_book_apply_event_ticks.argtypes = [
        c_void_p,
        ctypes.POINTER(_L2EventHeaderC),
        ctypes.POINTER(_L2LevelTicksC),
        c_size_t,
        ctypes.POINTER(_L2EventMetricsC),
    ]
    lib.l2_book_apply_event_ticks.restype = c_int32

    lib.l2_book_apply_event_doubles.argtypes = [
        c_void_p,
        ctypes.POINTER(_L2EventHeaderC),
        ctypes.POINTER(_L2LevelDoubleC),
        c_size_t,
        ctypes.POINTER(_L2EventMetricsC),
    ]
    lib.l2_book_apply_event_doubles.restype = c_int32

    lib.l2_book_apply_stream_ticks.argtypes = [
        c_void_p,
        ctypes.POINTER(_L2EventHeaderC),
        ctypes.POINTER(c_size_t),
        c_size_t,
        ctypes.POINTER(_L2LevelTicksC),
        c_size_t,
        ctypes.POINTER(_L2EventMetricsC),
        c_int32,
    ]
    lib.l2_book_apply_stream_ticks.restype = c_size_t

    lib.l2_book_apply_stream_doubles.argtypes = [
        c_void_p,
        ctypes.POINTER(_L2EventHeaderC),
        ctypes.POINTER(c_size_t),
        c_size_t,
        ctypes.POINTER(_L2LevelDoubleC),
        c_size_t,
        ctypes.POINTER(_L2EventMetricsC),
        c_int32,
    ]
    lib.l2_book_apply_stream_doubles.restype = c_size_t

    lib.l2_book_get_metrics.argtypes = [c_void_p, ctypes.POINTER(_L2EventMetricsC)]
    lib.l2_book_get_metrics.restype = c_int32

    lib.l2_book_get_bids.argtypes = [c_void_p, ctypes.POINTER(_L2BookLevelOutC), c_size_t]
    lib.l2_book_get_bids.restype = c_size_t

    lib.l2_book_get_asks.argtypes = [c_void_p, ctypes.POINTER(_L2BookLevelOutC), c_size_t]
    lib.l2_book_get_asks.restype = c_size_t

    lib.l2_book_events_applied.argtypes = [c_void_p]
    lib.l2_book_events_applied.restype = c_int64

    lib.l2_book_events_rejected.argtypes = [c_void_p]
    lib.l2_book_events_rejected.restype = c_int64

    lib.l2_book_error_message.argtypes = [c_int32]
    lib.l2_book_error_message.restype = ctypes.c_char_p

    lib.l2_book_abi_metrics_size.argtypes = []
    lib.l2_book_abi_metrics_size.restype = c_size_t

    abi_size = int(lib.l2_book_abi_metrics_size())
    py_size = ctypes.sizeof(_L2EventMetricsC)
    if abi_size != py_size or EVENT_METRICS_DTYPE.itemsize != py_size:
        raise RuntimeError(
            f"C++ ABI struct size mismatch: C++={abi_size}, ctypes={py_size}, numpy={EVENT_METRICS_DTYPE.itemsize}"
        )
    return lib


def load_cpp_library(library_path: Path | str | None = None) -> tuple[ctypes.CDLL, Path] | None:
    resolved = find_library_path(library_path)
    if resolved is None:
        return None
    cached = _LIB_CACHE.get(resolved)
    if cached is not None:
        return cached, resolved
    # The loader searches system directories for a bare file name, so pass an absolute path.
    lib = _configure_library(ctypes.CDLL(str(resolved.resolve())))
    _LIB_CACHE[resolved] = lib
    return lib, resolved


def is_cpp_available(library_path: Path | str | None = None) -> bool:
    return find_library_path(library_path) is not None


class CppOrderBook:
    """High-performance C++17 integer-tick atomic L2 order book with automatic Python fallback."""

    def __init__(
        self,
        *,
        price_scale: int = DEFAULT_PRICE_SCALE,
        size_scale: int = DEFAULT_SIZE_SCALE,
        max_sequence_step: int = 1,
        ofi_levels: int = DEFAULT_OFI_LEVELS,
        library_path: Path | str | None = None,
        allow_fallback: bool = True,
    ) -> None:
        self.price_scale = price_scale
        self.size_scale = size_scale
        self.max_sequence_step = max_sequence_step
        self.ofi_levels = ofi_levels
        self._identity: tuple[str | None, str | None] | None = None
        self._lib: ctypes.CDLL | None = None
        self._lib_path: Path | None = None
        self._handle: int | None = None
        self._fallback: AtomicOrderBookReplayer | None = None
        self._staged_header: tuple[int, int, int, int, int] | None = None
        self._staged_levels_ticks: list[tuple[int, int, int]] = []
        self._staged_error: L2ErrorCode = L2ErrorCode.OK
        self._ticks_buf = (_L2LevelTicksC * 64)()
        self._doubles_buf = (_L2LevelDoubleC * 64)()
        self._hdr_buf = _L2EventHeaderC()
        self._metrics_buf = _L2EventMetricsC()

        loaded = load_cpp_library(library_path)
        if loaded is not None:
            lib, resolved_path = loaded
            handle = lib.l2_book_create(price_scale, size_scale, max_sequence_step, ofi_levels)
            if not handle:
                raise ValueError("invalid order book configuration")
            self._lib = lib
            self._lib_path = resolved_path
            self._handle = int(handle)
        elif allow_fallback:
            self._fallback = AtomicOrderBookReplayer(
                max_sequence_step=max_sequence_step,
                price_scale=price_scale,
                size_scale=size_scale,
                ofi_levels=ofi_levels,
            )
        else:
            raise RuntimeError(
                "C++ L2 replay shared library not found. Build it with `bash scripts/build_cpp_l2_replay.sh`."
            )

    @property
    def backend(self) -> str:
        return "cpp" if self._handle is not None else "python"

    @property
    def library_path(self) -> Path | None:
        return self._lib_path

    @property
    def events_applied(self) -> int:
        if self._lib is not None and self._handle is not None:
            return int(self._lib.l2_book_events_applied(self._handle))
        assert self._fallback is not None
        return self._fallback.events_applied

    @property
    def events_rejected(self) -> int:
        if self._lib is not None and self._handle is not None:
            return int(self._lib.l2_book_events_rejected(self._handle))
        assert self._fallback is not None
        return self._fallback.events_rejected

    def close(self) -> None:
        if self._lib is not None and self._handle is not None:
            self._lib.l2_book_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> CppOrderBook:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._lib is not None and self._handle is None:
            raise RuntimeError("CppOrderBook handle has been closed")

    def reset(self) -> None:
        self._require_open()
        self._identity = None
        self._staged_header = None
        self._staged_levels_ticks.clear()
        self._staged_error = L2ErrorCode.OK
        if self._lib is not None and self._handle is not None:
            self._lib.l2_book_reset(self._handle)
        elif self._fallback is not None:
            self._fallback.reset()

    def _fill_header(
        self, event_type: int, exchange_timestamp: int, local_timestamp: int, sequence: int, update_id: int
    ) -> None:
        fields = (exchange_timestamp, local_timestamp, sequence, update_id)
        try:
            _EVENT_HEADER_FORMAT.pack_into(self._hdr_buf, 0, event_type, *fields)
        except struct.error:
            _EVENT_HEADER_FORMAT.pack_into(self._hdr_buf, 0, _uint8(event_type), *map(_int64, fields))

    def begin_event(
        self,
        *,
        event_type: int,
        exchange_timestamp: int,
        local_timestamp: int = -1,
        sequence: int = -1,
        update_id: int = -1,
    ) -> int:
        self._require_open()
        if self._lib is not None and self._handle is not None:
            self._fill_header(event_type, exchange_timestamp, local_timestamp, sequence, update_id)
            return int(self._lib.l2_book_begin_event(self._handle, ctypes.byref(self._hdr_buf)))
        self._staged_header = (
            int(event_type),
            int(exchange_timestamp),
            int(local_timestamp),
            int(sequence),
            int(update_id),
        )
        self._staged_levels_ticks = []
        self._staged_error = L2ErrorCode.OK
        return int(L2ErrorCode.OK)

    def add_level_ticks(self, side: int, price_ticks: int, size_ticks: int) -> int:
        self._require_open()
        if self._lib is not None and self._handle is not None:
            return int(
                self._lib.l2_book_add_level_ticks(self._handle, _uint8(side), _int64(price_ticks), _int64(size_ticks))
            )
        if self._staged_header is None:
            return int(L2ErrorCode.EVENT_NOT_BEGUN)
        if side not in (L2Side.BID, L2Side.ASK):
            if self._staged_error == L2ErrorCode.OK:
                self._staged_error = L2ErrorCode.INVALID_SIDE
            return int(L2ErrorCode.INVALID_SIDE)
        if price_ticks <= 0 or price_ticks >= MAX_TICK_VALUE:
            if self._staged_error == L2ErrorCode.OK:
                self._staged_error = L2ErrorCode.INVALID_PRICE
            return int(L2ErrorCode.INVALID_PRICE)
        if size_ticks < 0 or size_ticks >= MAX_TICK_VALUE:
            if self._staged_error == L2ErrorCode.OK:
                self._staged_error = L2ErrorCode.INVALID_SIZE
            return int(L2ErrorCode.INVALID_SIZE)
        self._staged_levels_ticks.append((int(side), int(price_ticks), int(size_ticks)))
        return int(L2ErrorCode.OK)

    def add_level(self, side: int, price: float, size: float) -> int:
        self._require_open()
        if self._lib is not None and self._handle is not None:
            return int(self._lib.l2_book_add_level_double(self._handle, _uint8(side), float(price), float(size)))
        if self._staged_header is None:
            return int(L2ErrorCode.EVENT_NOT_BEGUN)
        from lob_forge.l2_replay import quantize_price, quantize_size

        if side not in (L2Side.BID, L2Side.ASK):
            if self._staged_error == L2ErrorCode.OK:
                self._staged_error = L2ErrorCode.INVALID_SIDE
            return int(L2ErrorCode.INVALID_SIDE)
        p_err, p_ticks = quantize_price(float(price), self.price_scale)
        if p_err != L2ErrorCode.OK:
            if self._staged_error == L2ErrorCode.OK:
                self._staged_error = p_err
            return int(p_err)
        s_err, s_ticks = quantize_size(float(size), self.size_scale)
        if s_err != L2ErrorCode.OK:
            if self._staged_error == L2ErrorCode.OK:
                self._staged_error = s_err
            return int(s_err)
        return self.add_level_ticks(side, p_ticks, s_ticks)

    def abort_event(self) -> None:
        self._require_open()
        if self._lib is not None and self._handle is not None:
            self._lib.l2_book_abort_event(self._handle)
        else:
            self._staged_header = None
            self._staged_levels_ticks.clear()
            self._staged_error = L2ErrorCode.OK

    def commit_event(self) -> BookMetrics:
        self._require_open()
        if self._lib is not None and self._handle is not None:
            out = _L2EventMetricsC()
            self._lib.l2_book_commit_event(self._handle, ctypes.byref(out))
            return _metrics_from_c(out)
        assert self._fallback is not None
        if self._staged_header is None:
            return self._fallback._build_metrics(L2ErrorCode.EVENT_NOT_BEGUN, 0.0, 0.0)
        hdr = self._staged_header
        self._staged_header = None
        if self._staged_error != L2ErrorCode.OK:
            err = self._staged_error
            self._staged_error = L2ErrorCode.OK
            self._staged_levels_ticks.clear()
            return self._fallback._fail_closed(err)
        levels = self._staged_levels_ticks
        self._staged_levels_ticks = []
        return self._fallback.apply_raw_ticks(hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], levels)

    def apply_event_ticks(
        self,
        *,
        event_type: int,
        exchange_timestamp: int,
        local_timestamp: int = -1,
        sequence: int = -1,
        update_id: int = -1,
        levels: Sequence[tuple[int, int, int]],
    ) -> BookMetrics:
        self._require_open()
        if self._lib is not None and self._handle is not None:
            self._fill_header(event_type, exchange_timestamp, local_timestamp, sequence, update_id)
            hdr = self._hdr_buf
            n = len(levels)
            out = self._metrics_buf
            if n == 0:
                self._lib.l2_book_apply_event_ticks(self._handle, ctypes.byref(hdr), None, 0, ctypes.byref(out))
            else:
                arr = self._ticks_buf if n <= len(self._ticks_buf) else (_L2LevelTicksC * n)()
                for idx, (side, px, sz) in enumerate(levels):
                    try:
                        _LEVEL_TICKS_FORMAT.pack_into(arr, idx * _LEVEL_TICKS_FORMAT.size, side, px, sz)
                    except struct.error:
                        entry = arr[idx]
                        entry.side = _uint8(side)
                        entry.price_ticks = _int64(px)
                        entry.size_ticks = _int64(sz)
                self._lib.l2_book_apply_event_ticks(self._handle, ctypes.byref(hdr), arr, n, ctypes.byref(out))
            return _metrics_from_c(out)
        assert self._fallback is not None
        return self._fallback.apply_raw_ticks(
            int(event_type),
            int(exchange_timestamp),
            int(local_timestamp),
            int(sequence),
            int(update_id),
            levels,
        )

    def apply_event_doubles(
        self,
        *,
        event_type: int,
        exchange_timestamp: int,
        local_timestamp: int = -1,
        sequence: int = -1,
        update_id: int = -1,
        levels: Sequence[tuple[int, float, float]],
    ) -> BookMetrics:
        self._require_open()
        if self._lib is not None and self._handle is not None:
            self._fill_header(event_type, exchange_timestamp, local_timestamp, sequence, update_id)
            hdr = self._hdr_buf
            n = len(levels)
            out = self._metrics_buf
            if n == 0:
                self._lib.l2_book_apply_event_doubles(self._handle, ctypes.byref(hdr), None, 0, ctypes.byref(out))
            else:
                arr = self._doubles_buf if n <= len(self._doubles_buf) else (_L2LevelDoubleC * n)()
                for idx, (side, px, sz) in enumerate(levels):
                    entry = arr[idx]
                    entry.side = _uint8(side)
                    entry.price = float(px)
                    entry.size = float(sz)
                self._lib.l2_book_apply_event_doubles(self._handle, ctypes.byref(hdr), arr, n, ctypes.byref(out))
            return _metrics_from_c(out)
        assert self._fallback is not None
        return self._fallback.apply_raw_doubles(
            int(event_type),
            int(exchange_timestamp),
            int(local_timestamp),
            int(sequence),
            int(update_id),
            levels,
        )

    def apply_event(self, event: list[NormalizedL2Row], *, depth: int = 20) -> tuple[L2BookSnapshot, BookMetrics]:
        self._require_open()
        if not event:
            self.apply_event_doubles(event_type=L2EventType.DELTA, exchange_timestamp=0, sequence=0, levels=())
            raise ValueError("empty L2 event")
        row = event[0]
        errors = l2_event_errors(event, self._identity)
        if errors:
            self._reject_event(L2ErrorCode.INVALID_CONFIG)
            raise ValueError("; ".join(errors))
        levels = [
            (int(L2Side.BID) if item.side == "bid" else int(L2Side.ASK), item.price, item.size) for item in event
        ]
        metrics = self.apply_event_doubles(
            event_type=int(L2EventType.SNAPSHOT) if row.event_type == "snapshot" else int(L2EventType.DELTA),
            exchange_timestamp=row.exchange_timestamp,
            local_timestamp=-1 if row.local_timestamp is None else row.local_timestamp,
            sequence=-1 if row.sequence is None else row.sequence,
            update_id=-1 if row.update_id is None else row.update_id,
            levels=levels,
        )
        if not metrics.ok:
            raise ValueError(error_message(metrics.error_code))
        self._identity = (row.venue, row.symbol)
        return self.snapshot(depth=depth), metrics

    def _reject_event(self, code: L2ErrorCode) -> None:
        if self._lib is not None and self._handle is not None:
            self._lib.l2_book_reject_event(self._handle, int(code))
        elif self._fallback is not None:
            self._fallback._fail_closed(code)

    def apply_stream_ticks_array(
        self,
        headers: np.ndarray,
        offsets: np.ndarray,
        levels: np.ndarray,
        *,
        stop_on_error: bool = False,
        out: np.ndarray | None = None,
    ) -> tuple[int, np.ndarray]:
        """Apply a contiguous CSR batch of tick events directly inside C++ (or Python fallback).

        Returns `(processed_count, structured_metrics_array)` where `structured_metrics_array`
        has dtype `EVENT_METRICS_DTYPE`.
        """
        self._require_open()
        headers_c = np.ascontiguousarray(headers, dtype=EVENT_HEADER_DTYPE)
        offsets_c = np.ascontiguousarray(offsets, dtype=np.uintp)
        levels_c = np.ascontiguousarray(levels, dtype=LEVEL_TICKS_DTYPE)
        num_events = len(headers_c)
        if len(offsets_c) != num_events + 1:
            raise ValueError("offsets length must equal len(headers) + 1")

        if out is None:
            out_arr = np.empty(num_events, dtype=EVENT_METRICS_DTYPE)
        else:
            if (
                out.dtype != EVENT_METRICS_DTYPE
                or len(out) < num_events
                or not out.flags.c_contiguous
                or not out.flags.writeable
            ):
                raise ValueError(
                    "out must be a writeable C-contiguous EVENT_METRICS_DTYPE array of length >= len(headers)"
                )
            out_arr = out
        if self._lib is not None and self._handle is not None:
            processed = int(
                self._lib.l2_book_apply_stream_ticks(
                    self._handle,
                    headers_c.ctypes.data_as(ctypes.POINTER(_L2EventHeaderC)),
                    offsets_c.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
                    num_events,
                    levels_c.ctypes.data_as(ctypes.POINTER(_L2LevelTicksC)),
                    len(levels_c),
                    out_arr.ctypes.data_as(ctypes.POINTER(_L2EventMetricsC)),
                    1 if stop_on_error else 0,
                )
            )
            return processed, out_arr

        assert self._fallback is not None
        processed = 0
        for i in range(num_events):
            start = int(offsets_c[i])
            end = int(offsets_c[i + 1])
            if end > len(levels_c):
                start = end  # Out-of-range offsets are an empty, rejected event, as in C++.
            slice_lvls = [
                (int(levels_c[j]["side"]), int(levels_c[j]["price_ticks"]), int(levels_c[j]["size_ticks"]))
                for j in range(start, end)
            ]
            m = self._fallback.apply_raw_ticks(
                int(headers_c[i]["event_type"]),
                int(headers_c[i]["exchange_timestamp"]),
                int(headers_c[i]["local_timestamp"]),
                int(headers_c[i]["sequence"]),
                int(headers_c[i]["update_id"]),
                slice_lvls,
            )
            out_arr[i] = (
                m.error_code,
                m.bid_levels,
                m.ask_levels,
                m.segment,
                int(m.initialized),
                int(m.needs_resnapshot),
                m.best_bid_ticks,
                m.best_ask_ticks,
                m.spread_ticks,
                m.best_bid,
                m.best_ask,
                m.best_bid_size,
                m.best_ask_size,
                m.mid,
                m.microprice,
                m.top_imbalance,
                m.ofi_l1,
                m.multi_level_ofi,
                m.depth_imbalance_k,
            )
            processed += 1
            if stop_on_error and not m.ok:
                break
        return processed, out_arr

    def metrics(self) -> BookMetrics:
        self._require_open()
        if self._lib is not None and self._handle is not None:
            out = _L2EventMetricsC()
            self._lib.l2_book_get_metrics(self._handle, ctypes.byref(out))
            return _metrics_from_c(out)
        assert self._fallback is not None
        return self._fallback.metrics()

    def bids(self, *, max_levels: int = 20) -> list[BookLevel]:
        self._require_open()
        if max_levels <= 0:
            raise ValueError("max_levels must be positive")
        if self._lib is not None and self._handle is not None:
            buf = (_L2BookLevelOutC * max_levels)()
            count = int(self._lib.l2_book_get_bids(self._handle, buf, max_levels))
            return [BookLevel(float(buf[i].price), float(buf[i].size)) for i in range(count)]
        assert self._fallback is not None
        return self._fallback.snapshot(depth=max_levels).bids

    def asks(self, *, max_levels: int = 20) -> list[BookLevel]:
        self._require_open()
        if max_levels <= 0:
            raise ValueError("max_levels must be positive")
        if self._lib is not None and self._handle is not None:
            buf = (_L2BookLevelOutC * max_levels)()
            count = int(self._lib.l2_book_get_asks(self._handle, buf, max_levels))
            return [BookLevel(float(buf[i].price), float(buf[i].size)) for i in range(count)]
        assert self._fallback is not None
        return self._fallback.snapshot(depth=max_levels).asks

    def snapshot(self, *, depth: int = 20) -> L2BookSnapshot:
        bid_levels = self.bids(max_levels=depth)
        ask_levels = self.asks(max_levels=depth)
        crossed = bool(bid_levels and ask_levels and bid_levels[0].price >= ask_levels[0].price)
        return L2BookSnapshot(bids=bid_levels, asks=ask_levels, crossed=crossed)


@dataclass(frozen=True)
class SyntheticL2Stream:
    num_events: int
    depth: int
    price_scale: int
    size_scale: int
    headers: np.ndarray
    offsets: np.ndarray
    levels: np.ndarray
    py_events: list[tuple[int, int, int, int, int, list[tuple[int, int, int]]]]
    injected_fault_events: int


def generate_synthetic_l2_stream(
    num_events: int = 100_000,
    *,
    depth: int = 20,
    price_scale: int = 100,
    size_scale: int = 10_000,
    seed: int = 42,
    inject_faults: bool = True,
) -> SyntheticL2Stream:
    """Generate a deterministic multi-level L2 stream with snapshots, multi-level deltas,
    atomic touch shifts, and (optionally) injected sequence gaps + resnapshot recovery."""
    if num_events < 10:
        raise ValueError("num_events must be >= 10")
    if depth < 2:
        raise ValueError("depth must be >= 2")

    rng = np.random.default_rng(seed)
    base_mid = 5_000_000  # $50,000.00 at price_scale=100
    bid_cap = base_mid - 1
    ask_floor = base_mid + 1

    # Pre-draw random integers in bulk for fast deterministic generation.
    n_lvls_arr = rng.integers(1, 5, size=num_events)
    max_levels = num_events * 4 + depth * 2 * 16
    side_pool = rng.integers(0, 2, size=max_levels)
    offset_pool = rng.integers(0, depth, size=max_levels)
    del_pool = rng.integers(0, 6, size=max_levels)
    size_pool = rng.integers(1_000, 50_000, size=max_levels)

    headers = np.zeros(num_events, dtype=EVENT_HEADER_DTYPE)
    offsets = np.zeros(num_events + 1, dtype=np.uintp)
    level_rows: list[tuple[int, int, int]] = []
    py_events: list[tuple[int, int, int, int, int, list[tuple[int, int, int]]]] = []

    # Fault schedule: inject a sequence gap + post-gap delta (must fail closed!) + clean resnapshot
    # at 25%, 50%, 75% of the stream, plus a duplicate-sequence fault at 60%.
    gap_indices: set[int] = set()
    post_gap_indices: set[int] = set()
    resnap_indices: set[int] = set()
    dup_seq_indices: set[int] = set()
    if inject_faults and num_events >= 100:
        for frac in (0.25, 0.50, 0.75):
            idx = int(num_events * frac)
            gap_indices.add(idx)
            post_gap_indices.add(idx + 1)
            resnap_indices.add(idx + 2)
        dup_idx = int(num_events * 0.60)
        dup_seq_indices.add(dup_idx)
        resnap_indices.add(dup_idx + 1)

    pool_pos = 0
    seq = 1
    ts_base = 1_700_000_000_000
    injected_faults = 0

    def _build_snapshot_levels(mid_px: int) -> list[tuple[int, int, int]]:
        snap: list[tuple[int, int, int]] = []
        for d_idx in range(depth):
            snap.append((int(L2Side.BID), mid_px - 1 - d_idx, 10_000 + d_idx * 500))
            snap.append((int(L2Side.ASK), mid_px + 1 + d_idx, 10_000 + d_idx * 500))
        return snap

    for i in range(num_events):
        ts = ts_base + i * 5
        local_ts = ts + 1
        if i == 0 or i in resnap_indices:
            ev_type = int(L2EventType.SNAPSHOT)
            if i in resnap_indices:
                seq += 10
            ev_levels = _build_snapshot_levels(base_mid)
            ev_seq = seq
        elif i in gap_indices:
            ev_type = int(L2EventType.DELTA)
            ev_seq = seq + 5  # Sequence gap!
            ev_levels = [(int(L2Side.BID), bid_cap - 1, 25_000)]
            injected_faults += 1
        elif i in post_gap_indices:
            ev_type = int(L2EventType.DELTA)
            ev_seq = seq + 1  # Valid next sequence, but MUST fail closed with NEEDS_RESNAPSHOT!
            ev_levels = [(int(L2Side.ASK), ask_floor + 1, 22_000)]
            injected_faults += 1
        elif i in dup_seq_indices:
            ev_type = int(L2EventType.DELTA)
            ev_seq = seq  # Duplicate sequence!
            ev_levels = [(int(L2Side.BID), bid_cap - 2, 18_000)]
            injected_faults += 1
        else:
            ev_type = int(L2EventType.DELTA)
            seq += 1
            ev_seq = seq
            n_lvl = int(n_lvls_arr[i])
            ev_levels = []
            used_keys: set[tuple[int, int]] = set()
            for _ in range(n_lvl):
                side = int(side_pool[pool_pos])
                d_off = int(offset_pool[pool_pos])
                do_del = d_off > 0 and int(del_pool[pool_pos]) == 0
                sz = 0 if do_del else int(size_pool[pool_pos])
                pool_pos += 1
                px = (bid_cap - d_off) if side == L2Side.BID else (ask_floor + d_off)
                key = (side, px)
                if key not in used_keys:
                    used_keys.add(key)
                    ev_levels.append((side, px, sz))
            if not ev_levels:
                ev_levels.append((int(L2Side.BID), bid_cap, 15_000))

        headers[i]["event_type"] = ev_type
        headers[i]["exchange_timestamp"] = ts
        headers[i]["local_timestamp"] = local_ts
        headers[i]["sequence"] = ev_seq
        headers[i]["update_id"] = ev_seq
        offsets[i] = len(level_rows)
        level_rows.extend(ev_levels)
        offsets[i + 1] = len(level_rows)
        py_events.append((ev_type, ts, local_ts, ev_seq, ev_seq, ev_levels))

    levels_arr = np.zeros(len(level_rows), dtype=LEVEL_TICKS_DTYPE)
    if level_rows:
        arr_2d = np.asarray(level_rows, dtype=np.int64)
        levels_arr["side"] = arr_2d[:, 0].astype(np.uint8)
        levels_arr["price_ticks"] = arr_2d[:, 1]
        levels_arr["size_ticks"] = arr_2d[:, 2]

    return SyntheticL2Stream(
        num_events=num_events,
        depth=depth,
        price_scale=price_scale,
        size_scale=size_scale,
        headers=headers,
        offsets=offsets,
        levels=levels_arr,
        py_events=py_events,
        injected_fault_events=injected_faults,
    )


@dataclass(frozen=True)
class DepthScalingPoint:
    depth: int
    num_events: int
    python_events_per_sec: float
    python_ns_per_event: float
    cpp_batch_events_per_sec: float
    cpp_batch_ns_per_event: float
    speedup_batch_vs_python: float


@dataclass(frozen=True)
class L2BenchmarkResult:
    num_events: int
    total_level_updates: int
    depth: int
    ofi_levels: int
    price_scale: int
    size_scale: int
    events_applied: int
    events_rejected: int
    cpp_available: bool
    library_path: str | None
    parity_verified: bool
    mismatches: int
    max_abs_diff: float
    python_seconds: float
    python_events_per_sec: float
    python_ns_per_event: float
    cpp_batch_seconds: float | None
    cpp_batch_events_per_sec: float | None
    cpp_batch_ns_per_event: float | None
    speedup_batch_vs_python: float | None
    cpp_per_event_seconds: float | None
    cpp_per_event_events_per_sec: float | None
    cpp_per_event_ns_per_event: float | None
    speedup_per_event_vs_python: float | None
    depth_scaling: tuple[DepthScalingPoint, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _float_diff(a: float, b: float) -> float:
    if math.isnan(a) and math.isnan(b):
        return 0.0
    if math.isnan(a) != math.isnan(b):
        return math.inf
    return abs(a - b)


def _verify_parity_arrays(
    py_metrics: list[BookMetrics],
    cpp_metrics_arr: np.ndarray,
    *,
    tol: float = 1e-9,
) -> tuple[int, float]:
    mismatches = 0
    max_diff = 0.0
    for i, pm in enumerate(py_metrics):
        cm = cpp_metrics_arr[i]
        int_ok = (
            int(cm["error_code"]) == pm.error_code
            and int(cm["bid_levels"]) == pm.bid_levels
            and int(cm["ask_levels"]) == pm.ask_levels
            and int(cm["segment"]) == pm.segment
            and bool(cm["initialized"]) == pm.initialized
            and bool(cm["needs_resnapshot"]) == pm.needs_resnapshot
            and int(cm["best_bid_ticks"]) == pm.best_bid_ticks
            and int(cm["best_ask_ticks"]) == pm.best_ask_ticks
            and int(cm["spread_ticks"]) == pm.spread_ticks
        )
        if not int_ok:
            mismatches += 1
            continue
        diffs = (
            _float_diff(pm.best_bid, float(cm["best_bid"])),
            _float_diff(pm.best_ask, float(cm["best_ask"])),
            _float_diff(pm.best_bid_size, float(cm["best_bid_size"])),
            _float_diff(pm.best_ask_size, float(cm["best_ask_size"])),
            _float_diff(pm.mid, float(cm["mid"])),
            _float_diff(pm.microprice, float(cm["microprice"])),
            _float_diff(pm.top_imbalance, float(cm["top_imbalance"])),
            _float_diff(pm.ofi_l1, float(cm["ofi_l1"])),
            _float_diff(pm.multi_level_ofi, float(cm["multi_level_ofi"])),
            _float_diff(pm.depth_imbalance_k, float(cm["depth_imbalance_k"])),
        )
        ev_max = max(diffs)
        if ev_max > max_diff:
            max_diff = ev_max
        if ev_max > tol:
            mismatches += 1
    return mismatches, max_diff


def benchmark_l2_replay(
    num_events: int = 100_000,
    *,
    depth: int = 20,
    ofi_levels: int = DEFAULT_OFI_LEVELS,
    seed: int = 42,
    inject_faults: bool = True,
    include_depth_scaling: bool = False,
    library_path: Path | str | None = None,
) -> L2BenchmarkResult:
    """Benchmark C++17 integer-tick atomic L2 engine vs pure-Python AtomicOrderBookReplayer,
    verifying 100% exact per-event parity on bids, asks, mid, microprice, OFI, and gap rejection."""
    stream = generate_synthetic_l2_stream(
        num_events=num_events,
        depth=depth,
        seed=seed,
        inject_faults=inject_faults,
    )

    # 1. Pure Python benchmark
    py_book = AtomicOrderBookReplayer(
        price_scale=stream.price_scale,
        size_scale=stream.size_scale,
        max_sequence_step=1,
        ofi_levels=ofi_levels,
    )
    py_metrics: list[BookMetrics] = []
    t0 = time.perf_counter()
    for ev_type, ts, local_ts, seq, upd_id, lvls in stream.py_events:
        py_metrics.append(py_book.apply_raw_ticks(ev_type, ts, local_ts, seq, upd_id, lvls))
    py_seconds = time.perf_counter() - t0
    py_eps = num_events / py_seconds
    py_ns = (py_seconds * 1e9) / num_events

    resolved = find_library_path(library_path)
    if resolved is None:
        return L2BenchmarkResult(
            num_events=num_events,
            total_level_updates=len(stream.levels),
            depth=depth,
            ofi_levels=ofi_levels,
            price_scale=stream.price_scale,
            size_scale=stream.size_scale,
            events_applied=py_book.events_applied,
            events_rejected=py_book.events_rejected,
            cpp_available=False,
            library_path=None,
            parity_verified=False,
            mismatches=0,
            max_abs_diff=0.0,
            python_seconds=py_seconds,
            python_events_per_sec=py_eps,
            python_ns_per_event=py_ns,
            cpp_batch_seconds=None,
            cpp_batch_events_per_sec=None,
            cpp_batch_ns_per_event=None,
            speedup_batch_vs_python=None,
            cpp_per_event_seconds=None,
            cpp_per_event_events_per_sec=None,
            cpp_per_event_ns_per_event=None,
            speedup_per_event_vs_python=None,
            depth_scaling=(),
        )

    # 2. C++ contiguous batch stream benchmark (pre-allocated output buffer to avoid OS page-fault noise)
    cpp_out_buf = np.zeros(num_events, dtype=EVENT_METRICS_DTYPE)
    with CppOrderBook(
        price_scale=stream.price_scale,
        size_scale=stream.size_scale,
        max_sequence_step=1,
        ofi_levels=ofi_levels,
        library_path=resolved,
        allow_fallback=False,
    ) as cpp_batch_book:
        t0 = time.perf_counter()
        processed, cpp_metrics_arr = cpp_batch_book.apply_stream_ticks_array(
            stream.headers,
            stream.offsets,
            stream.levels,
            stop_on_error=False,
            out=cpp_out_buf,
        )
        cpp_batch_seconds = time.perf_counter() - t0
        cpp_final_bids = cpp_batch_book.bids(max_levels=depth)
        cpp_final_asks = cpp_batch_book.asks(max_levels=depth)
        cpp_applied = cpp_batch_book.events_applied
        cpp_rejected = cpp_batch_book.events_rejected

    assert processed == num_events
    mismatches, max_diff = _verify_parity_arrays(py_metrics, cpp_metrics_arr)
    py_final = py_book.snapshot(depth=depth)
    if py_final.bids != cpp_final_bids or py_final.asks != cpp_final_asks:
        mismatches += 1
    if cpp_applied != py_book.events_applied or cpp_rejected != py_book.events_rejected:
        mismatches += 1

    # 3. C++ per-event FFI benchmark
    with CppOrderBook(
        price_scale=stream.price_scale,
        size_scale=stream.size_scale,
        max_sequence_step=1,
        ofi_levels=ofi_levels,
        library_path=resolved,
        allow_fallback=False,
    ) as cpp_ev_book:
        t0 = time.perf_counter()
        last_ev_metrics: BookMetrics | None = None
        for ev_type, ts, local_ts, seq, upd_id, lvls in stream.py_events:
            last_ev_metrics = cpp_ev_book.apply_event_ticks(
                event_type=ev_type,
                exchange_timestamp=ts,
                local_timestamp=local_ts,
                sequence=seq,
                update_id=upd_id,
                levels=lvls,
            )
        cpp_ev_seconds = time.perf_counter() - t0
        if (
            last_ev_metrics != py_metrics[-1]
            and (
                last_ev_metrics is None
                or last_ev_metrics.error_code != py_metrics[-1].error_code
                or last_ev_metrics.best_bid_ticks != py_metrics[-1].best_bid_ticks
                or last_ev_metrics.best_ask_ticks != py_metrics[-1].best_ask_ticks
                or _float_diff(last_ev_metrics.multi_level_ofi, py_metrics[-1].multi_level_ofi) > 1e-9
            )
        ):
            mismatches += 1

    cpp_batch_eps = num_events / cpp_batch_seconds
    cpp_batch_ns = (cpp_batch_seconds * 1e9) / num_events
    cpp_ev_eps = num_events / cpp_ev_seconds
    cpp_ev_ns = (cpp_ev_seconds * 1e9) / num_events

    scaling_points: list[DepthScalingPoint] = []
    if include_depth_scaling:
        scaling_events = min(25_000, num_events)
        for d in (5, 20, 50, 100):
            s_stream = generate_synthetic_l2_stream(
                num_events=scaling_events,
                depth=d,
                seed=seed + d,
                inject_faults=False,
            )
            s_py = AtomicOrderBookReplayer(
                price_scale=s_stream.price_scale,
                size_scale=s_stream.size_scale,
                ofi_levels=ofi_levels,
            )
            st0 = time.perf_counter()
            for ev_type, ts, local_ts, seq, upd_id, lvls in s_stream.py_events:
                s_py.apply_raw_ticks(ev_type, ts, local_ts, seq, upd_id, lvls)
            s_py_sec = time.perf_counter() - st0

            s_out_buf = np.zeros(scaling_events, dtype=EVENT_METRICS_DTYPE)
            with CppOrderBook(
                price_scale=s_stream.price_scale,
                size_scale=s_stream.size_scale,
                ofi_levels=ofi_levels,
                library_path=resolved,
                allow_fallback=False,
            ) as s_cpp:
                st0 = time.perf_counter()
                s_cpp.apply_stream_ticks_array(s_stream.headers, s_stream.offsets, s_stream.levels, out=s_out_buf)
                s_cpp_sec = time.perf_counter() - st0

            scaling_points.append(
                DepthScalingPoint(
                    depth=d,
                    num_events=scaling_events,
                    python_events_per_sec=scaling_events / s_py_sec,
                    python_ns_per_event=(s_py_sec * 1e9) / scaling_events,
                    cpp_batch_events_per_sec=scaling_events / s_cpp_sec,
                    cpp_batch_ns_per_event=(s_cpp_sec * 1e9) / scaling_events,
                    speedup_batch_vs_python=s_py_sec / s_cpp_sec,
                )
            )

    repo_root = Path(__file__).resolve().parents[2]
    try:
        portable_lib_path = resolved.resolve().relative_to(repo_root).as_posix()
    except ValueError:
        portable_lib_path = resolved.name

    return L2BenchmarkResult(
        num_events=num_events,
        total_level_updates=len(stream.levels),
        depth=depth,
        ofi_levels=ofi_levels,
        price_scale=stream.price_scale,
        size_scale=stream.size_scale,
        events_applied=py_book.events_applied,
        events_rejected=py_book.events_rejected,
        cpp_available=True,
        library_path=portable_lib_path,
        parity_verified=(mismatches == 0),
        mismatches=mismatches,
        max_abs_diff=max_diff,
        python_seconds=py_seconds,
        python_events_per_sec=py_eps,
        python_ns_per_event=py_ns,
        cpp_batch_seconds=cpp_batch_seconds,
        cpp_batch_events_per_sec=cpp_batch_eps,
        cpp_batch_ns_per_event=cpp_batch_ns,
        speedup_batch_vs_python=py_seconds / cpp_batch_seconds,
        cpp_per_event_seconds=cpp_ev_seconds,
        cpp_per_event_events_per_sec=cpp_ev_eps,
        cpp_per_event_ns_per_event=cpp_ev_ns,
        speedup_per_event_vs_python=py_seconds / cpp_ev_seconds,
        depth_scaling=tuple(scaling_points),
    )
