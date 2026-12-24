"""Real multi-level L2 order-book empirical study wired through the C++17 atomic engine.

Streams real exchange multi-level snapshot+delta archives (Bybit linear perpetual
``ob500.data.zip`` or Tardis ``incremental_book_L2`` ``.csv.gz``) directly through
``lob_forge.cpp_book.CppOrderBook`` using zero-copy contiguous CSR NumPy batches,
verifies bit-level integer and floating-point parity against Python
``AtomicOrderBookReplayer``, extracts strictly causal (``t < d``) depth-band L2
features (L1, L2..L5, L6..L10, book slope, depth depletion), and evaluates strictly
out-of-sample purged incremental predictability with Newey-West HAC inference.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import time
import zipfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from lob_forge.binance_vision import sha256_file
from lob_forge.cpp_book import (
    EVENT_HEADER_DTYPE,
    EVENT_METRICS_DTYPE,
    LEVEL_TICKS_DTYPE,
    CppOrderBook,
)
from lob_forge.data_pipeline import QuoteTickStream, compute_forward_target
from lob_forge.econometrics import newey_west_hac
from lob_forge.l2_ingest import (
    bybit_orderbook_archive_path,
    download_bybit_orderbook_archive,
    download_tardis_incremental_book_archive,
    tardis_incremental_book_path,
)
from lob_forge.l2_replay import (
    AtomicOrderBookReplayer,
    L2ErrorCode,
    L2EventType,
    L2Side,
)
from lob_forge.models import FoldStandardizer

L1_FEATURE_COLS: tuple[str, ...] = (
    "spread_bps",
    "top_imbalance",
    "microprice_dev_bps",
    "ofi_l1_1s",
    "ofi_l1_5s",
    "ret_1s_bps",
    "rv_5s_bps",
)

L2_L5_FEATURE_COLS: tuple[str, ...] = (
    "ofi_l2_l5_1s",
    "ofi_l2_l5_5s",
    "depth_imbalance_l5",
    "depth_depletion_l5_1s",
)

L6_L10_FEATURE_COLS: tuple[str, ...] = (
    "ofi_l6_l10_1s",
    "depth_imbalance_l10",
    "book_slope_bid",
    "book_slope_ask",
    "book_slope_imbalance",
)

L1_L5_FEATURE_COLS: tuple[str, ...] = L1_FEATURE_COLS + L2_L5_FEATURE_COLS
ALL_L2_FEATURE_COLS: tuple[str, ...] = L1_FEATURE_COLS + L2_L5_FEATURE_COLS + L6_L10_FEATURE_COLS

DEPTH_BAND_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "L1": L1_FEATURE_COLS,
    "L1+L2..L5": L1_L5_FEATURE_COLS,
    "L1+L2..L10": ALL_L2_FEATURE_COLS,
}

_DEPTH_BAND_ORDER: tuple[str, ...] = ("L1", "L1+L2..L5", "L1+L2..L10")
_MICROSECOND_THRESHOLD = 100_000_000_000_000
_MIN_SLOPE_DIST_BPS = 0.05
_DEPTH_FLOOR = 1e-9
_DEFAULT_CHUNK_EVENTS = 20_000
# Tardis v2: snapshots after the first open a new replay segment.
_CACHE_SCHEMA_VERSIONS = {"bybit": "v1", "tardis": "v2"}


@dataclass(frozen=True)
class L2StudyConfig:
    """Configuration for the reproducible real multi-level L2 empirical study."""

    source_id: str = "bybit"
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
    session_dates: tuple[str, ...] = ("2024-03-25", "2024-03-26")
    horizons_ms: tuple[int, ...] = (100, 500, 1000, 5000)
    latency_ms: int = 25
    grid_ms: int = 1000
    max_quote_age_ms: int = 5000
    norm_window_seconds: int = 60
    price_scale: int = 10_000
    size_scale: int = 10_000
    max_sequence_step: int = 1
    ridge_alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0)
    include_hgb: bool = True
    train_fraction: float = 0.6
    purge_ms: int = 60_000
    embargo_ms: int = 60_000
    parity_sample_events: int = 2_000
    max_events_per_archive: int | None = None
    chunk_events: int = _DEFAULT_CHUNK_EVENTS
    bybit_market: str = "linear"
    bybit_depth: int = 500
    tardis_exchange: str = "binance-futures"
    random_seed: int = 42


@dataclass(frozen=True)
class L2ParityCheckResult:
    """Exact real-exchange C++17 vs Python AtomicOrderBookReplayer parity and speed metrics."""

    sample_events: int
    sample_levels: int
    passed: bool
    mismatch_count: int
    first_mismatch: str
    max_abs_diff: float
    cpp_seconds: float
    python_seconds: float
    cpp_events_per_sec: float
    python_events_per_sec: float
    speedup_vs_python: float


@dataclass(frozen=True)
class L2ReplayTelemetry:
    """Real-exchange C++17 L2 replay engineering and data-quality telemetry."""

    source_id: str
    symbol: str
    session_date: str
    archive_key: str
    archive_bytes: int
    archive_sha256: str
    backend: str
    total_atomic_events: int
    total_level_updates: int
    events_applied: int
    events_rejected: int
    mean_levels_per_event: float
    snapshot_count: int
    snapshot_resets: int
    sequence_gaps: int
    backward_timestamps: int
    duplicate_sequences: int
    crossed_book_detections: int
    needs_resnapshot_rejections: int
    other_errors: int
    bid_depth_min: int
    bid_depth_median: float
    bid_depth_max: int
    ask_depth_min: int
    ask_depth_median: float
    ask_depth_max: int
    replay_wall_seconds: float
    cpp_replay_seconds: float
    cpp_events_per_sec: float
    cpp_ns_per_event: float
    cpp_levels_per_sec: float
    cpp_ns_per_level: float
    parity_sample_events: int
    parity_passed: bool
    parity_max_abs_diff: float
    parity_cpp_events_per_sec: float
    parity_python_events_per_sec: float
    cpp_vs_python_speedup: float
    first_ts_ms: int
    last_ts_ms: int
    span_seconds: float


@dataclass(frozen=True)
class L2BandEvalResult:
    """Strictly out-of-sample purged evaluation for one depth band, model, and horizon."""

    band_name: str
    model_name: str
    horizon_ms: int
    latency_ms: int
    n_features: int
    selected_alpha: float | None
    n_train: int
    n_val: int
    n_purged: int
    n_test: int
    oos_r2: float
    oos_r2_bps: float
    oos_spearman_ic: float
    oos_pearson_ic: float
    oos_mse: float
    oos_null_mse: float
    delta_r2_vs_l1_bps: float
    delta_ic_vs_l1: float
    hac_mse_diff_mean: float
    hac_mse_diff_se: float
    hac_t_stat: float
    hac_p_one_sided: float
    hac_p_two_sided: float
    hac_lags: int
    delta_r2_vs_prev_band_bps: float | None = None
    delta_ic_vs_prev_band: float | None = None
    prev_band_hac_t_stat: float | None = None
    prev_band_hac_p_two_sided: float | None = None


@dataclass(frozen=True)
class L2SymbolStudyResult:
    """Empirical real-L2 replay and depth-band attribution summary for one symbol."""

    symbol: str
    source_id: str
    session_dates: tuple[str, ...]
    split_description: str
    telemetry_by_day: tuple[L2ReplayTelemetry, ...]
    aggregate_telemetry: dict[str, Any]
    grid_rows_total: int
    grid_rows_valid: int
    horizon_results: tuple[L2BandEvalResult, ...]
    feature_coefficients_1000ms: dict[str, float]


@dataclass(frozen=True)
class L2MultiLevelStudyResult:
    """Top-level multi-symbol empirical L2 study result (JSON-serializable, no host paths)."""

    source_id: str
    symbols: tuple[str, ...]
    session_dates: tuple[str, ...]
    horizons_ms: tuple[int, ...]
    latency_ms: int
    grid_ms: int
    by_symbol: dict[str, L2SymbolStudyResult]
    pooled_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(asdict(self))


@dataclass(frozen=True)
class L2ReplayOutput:
    """Combined per-day feature/target Polars DataFrame and C++17 replay telemetry."""

    features_df: pl.DataFrame
    telemetry: L2ReplayTelemetry


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return obj.name
    return obj


def _safe_pearson(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    val = float(np.corrcoef(x, y)[0, 1])
    return val if math.isfinite(val) else 0.0


def _safe_spearman(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    val = float(stats.spearmanr(x, y).statistic)
    return val if math.isfinite(val) else 0.0


def _causal_rolling_mean(
    values: NDArray[np.float64],
    valid: NDArray[np.bool_],
    window_steps: int,
    *,
    floor_value: float = _DEPTH_FLOOR,
) -> NDArray[np.float64]:
    """Strictly causal trailing mean over `[max(0, i - window_steps + 1), i]`."""
    n = int(values.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)
    w = max(1, int(window_steps))
    clean = np.where(valid & np.isfinite(values) & (values > 0.0), values, 0.0)
    v_int = (valid & np.isfinite(values) & (values > 0.0)).astype(np.int64)

    cs_val = np.empty(n + 1, dtype=np.float64)
    cs_val[0] = 0.0
    np.cumsum(clean, out=cs_val[1:])

    cs_cnt = np.empty(n + 1, dtype=np.int64)
    cs_cnt[0] = 0
    np.cumsum(v_int, out=cs_cnt[1:])

    idx = np.arange(n, dtype=np.int64)
    starts = np.maximum(0, idx - (w - 1))
    win_sum = cs_val[idx + 1] - cs_val[starts]
    win_cnt = cs_cnt[idx + 1] - cs_cnt[starts]

    with np.errstate(divide="ignore", invalid="ignore"):
        raw_mean = np.where(win_cnt > 0, win_sum / np.maximum(win_cnt, 1), np.nan)

    # Forward-fill strictly causally from earlier valid points if a gap occurs; fallback to floor.
    out = np.empty(n, dtype=np.float64)
    last_good = floor_value
    for i in range(n):
        v = float(raw_mean[i])
        if math.isfinite(v) and v > floor_value:
            last_good = v
        out[i] = last_good
    return out


def _exact_ticks(values: NDArray[np.float64], scale: int, field: str) -> NDArray[np.int64]:
    """Convert decimals to integer ticks and refuse to round.

    Rounding would merge neighbouring price levels, or turn a small resting size into a delete.
    """
    scaled = values * float(scale)
    ticks = np.floor(scaled + 0.5)
    exact = (np.abs(scaled - ticks) <= 1e-3 + 1e-15 * np.abs(scaled)) & (np.abs(ticks) < 2.0**62)
    if not bool(np.all(exact)):
        raise ValueError(f"{field} {float(values[~exact][0])!r} is not a whole number of ticks at {field}_scale={scale}")
    return ticks.astype(np.int64)


def iter_bybit_csr_chunks(
    archive_path: Path | str,
    *,
    price_scale: int = 10_000,
    size_scale: int = 10_000,
    chunk_events: int = _DEFAULT_CHUNK_EVENTS,
    max_events: int | None = None,
) -> Iterator[tuple[NDArray[Any], NDArray[np.uintp], NDArray[Any]]]:
    """Stream Bybit `*_ob*.data.zip` NDJSON messages into contiguous CSR tick arrays."""
    if chunk_events <= 0:
        raise ValueError("chunk_events must be positive")
    if max_events is not None and max_events <= 0:
        raise ValueError("max_events must be positive when provided")

    path = Path(archive_path)
    emitted = 0

    with zipfile.ZipFile(path) as archive:
        data_names = [
            name for name in archive.namelist() if name.endswith(".data") or name.endswith(".json")
        ]
        if not data_names:
            raise ValueError(f"No Bybit .data member found in {path}")
        with archive.open(data_names[0]) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            done = False
            while not done:
                limit = chunk_events if max_events is None else min(chunk_events, max_events - emitted)
                if limit <= 0:
                    break
                ev_types: list[int] = []
                ev_ts: list[int] = []
                ev_seq: list[int] = []
                ev_uid: list[int] = []
                side_counts: list[int] = []  # bid and ask level counts of each message in turn
                numbers: list[float] = []  # price, size, price, size, ...

                while len(ev_types) < limit:
                    line = text.readline()
                    if not line:
                        done = True
                        break
                    stripped = line.strip()
                    if not stripped:
                        continue
                    msg = json.loads(stripped)
                    data = msg["data"]
                    ev_types.append(int(L2EventType.SNAPSHOT) if msg["type"] == "snapshot" else int(L2EventType.DELTA))
                    cts_raw = data.get("cts")
                    if cts_raw is None:
                        cts_raw = msg.get("cts")
                    if cts_raw is None:
                        cts_raw = msg["ts"]
                    ts_val = int(cts_raw)
                    if ts_val >= _MICROSECOND_THRESHOLD:
                        ts_val //= 1000
                    ev_ts.append(ts_val)
                    ev_seq.append(int(data.get("seq", -1)))
                    ev_uid.append(int(data.get("u", -1)))

                    for pairs in (data.get("b", ()), data.get("a", ())):
                        if not set(map(len, pairs)) <= {2}:
                            raise ValueError(f"Bybit order-book level is not a price and size pair in {path}")
                        side_counts.append(len(pairs))
                        numbers.extend(map(float, chain.from_iterable(pairs)))

                m = len(ev_types)
                if m == 0:
                    break
                headers = np.zeros(m, dtype=EVENT_HEADER_DTYPE)
                headers["event_type"] = ev_types
                headers["exchange_timestamp"] = ev_ts
                headers["local_timestamp"] = -1
                headers["sequence"] = ev_seq
                headers["update_id"] = ev_uid

                values = np.asarray(numbers, dtype=np.float64)
                offsets = np.concatenate(([0], np.cumsum(side_counts)[1::2])).astype(np.uintp)
                levels = np.zeros(len(values) // 2, dtype=LEVEL_TICKS_DTYPE)
                levels["side"] = np.repeat(np.tile([int(L2Side.BID), int(L2Side.ASK)], m), side_counts)
                levels["price_ticks"] = _exact_ticks(values[0::2], price_scale, "price")
                levels["size_ticks"] = _exact_ticks(values[1::2], size_scale, "size")

                emitted += m
                yield headers, offsets, levels


def iter_tardis_csr_chunks(
    archive_path: Path | str,
    *,
    price_scale: int = 10_000,
    size_scale: int = 10_000,
    chunk_events: int = _DEFAULT_CHUNK_EVENTS,
    max_events: int | None = None,
) -> Iterator[tuple[NDArray[Any], NDArray[np.uintp], NDArray[Any]]]:
    """Stream Tardis `incremental_book_L2` `.csv` / `.csv.gz` into atomic CSR tick arrays.

    Rows sharing `(is_snapshot, timestamp, local_timestamp)` are grouped into one atomic
    exchange message, timestamps are normalized from microseconds to milliseconds, duplicate
    `(side, price)` entries within one batch resolve last-wins, and deterministic
    monotonic sequence numbers are assigned because Tardis CSV omits exchange update IDs.
    Snapshots after the first one break the sequence because they mark a feed reconnect.
    """
    if chunk_events <= 0:
        raise ValueError("chunk_events must be positive")
    if max_events is not None and max_events <= 0:
        raise ValueError("max_events must be positive when provided")

    path = Path(archive_path)

    def _open_csv() -> io.TextIOBase:
        if path.suffix.lower() == ".gz":
            return gzip.open(path, "rt", encoding="utf-8", newline="")
        return path.open("r", encoding="utf-8", newline="")

    emitted = 0
    seq_counter = 0

    with _open_csv() as handle:
        reader = csv.DictReader(handle)
        ev_types: list[int] = []
        ev_ts: list[int] = []
        ev_local_ts: list[int] = []
        ev_seq: list[int] = []
        offsets_list: list[int] = [0]
        lvl_sides: list[int] = []
        lvl_px: list[float] = []
        lvl_sz: list[float] = []

        current_key: tuple[int, int, int] | None = None
        current_levels: dict[tuple[int, float], float] = {}

        def _flush_event() -> None:
            nonlocal seq_counter
            if current_key is None or not current_levels:
                return
            ev_type_k, ts_ms_k, local_ms_k = current_key
            if ev_type_k == int(L2EventType.SNAPSHOT) and seq_counter > 0:
                # A later snapshot follows a feed reconnect. Skip one number so replay opens a new
                # segment instead of reading the unobserved gap as one continuous book update.
                seq_counter += 1
            ev_types.append(ev_type_k)
            ev_ts.append(ts_ms_k)
            ev_local_ts.append(local_ms_k)
            ev_seq.append(seq_counter)
            seq_counter += 1
            for (side_k, px_k), sz_k in current_levels.items():
                lvl_sides.append(side_k)
                lvl_px.append(px_k)
                lvl_sz.append(sz_k)
            offsets_list.append(len(lvl_sides))
            current_levels.clear()

        def _build_chunk() -> tuple[NDArray[Any], NDArray[np.uintp], NDArray[Any]]:
            m = len(ev_types)
            headers = np.zeros(m, dtype=EVENT_HEADER_DTYPE)
            headers["event_type"] = ev_types
            headers["exchange_timestamp"] = ev_ts
            headers["local_timestamp"] = ev_local_ts
            headers["sequence"] = ev_seq
            headers["update_id"] = -1
            offsets = np.asarray(offsets_list, dtype=np.uintp)
            levels = np.zeros(len(lvl_sides), dtype=LEVEL_TICKS_DTYPE)
            if lvl_sides:
                levels["side"] = lvl_sides
                levels["price_ticks"] = _exact_ticks(np.asarray(lvl_px, dtype=np.float64), price_scale, "price")
                levels["size_ticks"] = _exact_ticks(np.asarray(lvl_sz, dtype=np.float64), size_scale, "size")
            ev_types.clear()
            ev_ts.clear()
            ev_local_ts.clear()
            ev_seq.clear()
            offsets_list[:] = [0]
            lvl_sides.clear()
            lvl_px.clear()
            lvl_sz.clear()
            return headers, offsets, levels

        for row in reader:
            snap_raw = (row.get("is_snapshot") or row.get("type") or "").strip().lower()
            ev_type = (
                int(L2EventType.SNAPSHOT)
                if snap_raw in {"true", "1", "snapshot", "snap"}
                else int(L2EventType.DELTA)
            )
            ts_raw = int(float(row["timestamp"]))
            ts_ms = ts_raw // 1000 if ts_raw >= _MICROSECOND_THRESHOLD else ts_raw
            local_raw_str = row.get("local_timestamp")
            if local_raw_str:
                local_raw = int(float(local_raw_str))
                local_ms = local_raw // 1000 if local_raw >= _MICROSECOND_THRESHOLD else local_raw
            else:
                local_ms = -1

            side_raw = (row.get("side") or "").strip().lower()
            side_i = int(L2Side.BID) if side_raw in {"bid", "buy", "b"} else int(L2Side.ASK)
            price = float(row["price"])
            size = float(row.get("amount") or row.get("size") or row.get("qty") or 0.0)

            row_key = (ev_type, ts_ms, local_ms)
            if current_key is not None and row_key != current_key:
                _flush_event()
                if max_events is not None and emitted + len(ev_types) >= max_events:
                    emitted += len(ev_types)
                    yield _build_chunk()
                    return
                if len(ev_types) >= chunk_events:
                    emitted += len(ev_types)
                    yield _build_chunk()
            current_key = row_key
            current_levels[(side_i, price)] = size

        _flush_event()
        if ev_types:
            if max_events is not None and emitted + len(ev_types) > max_events:
                keep = max_events - emitted
                ev_types = ev_types[:keep]
                ev_ts = ev_ts[:keep]
                ev_local_ts = ev_local_ts[:keep]
                ev_seq = ev_seq[:keep]
                offsets_list = offsets_list[: keep + 1]
                last_off = offsets_list[-1]
                lvl_sides = lvl_sides[:last_off]
                lvl_px = lvl_px[:last_off]
                lvl_sz = lvl_sz[:last_off]
            if ev_types:
                yield _build_chunk()


def verify_real_l2_cpp_python_parity(
    headers: NDArray[Any],
    offsets: NDArray[np.uintp],
    levels: NDArray[Any],
    *,
    price_scale: int = 10_000,
    size_scale: int = 10_000,
    max_sequence_step: int = 1,
    ofi_levels: int = 10,
    tolerance: float = 1e-10,
) -> L2ParityCheckResult:
    """Verify bit-level integer and float parity between C++17 CppOrderBook and Python AtomicOrderBookReplayer."""
    n = int(len(headers))
    if n == 0:
        return L2ParityCheckResult(
            sample_events=0,
            sample_levels=0,
            passed=True,
            mismatch_count=0,
            first_mismatch="",
            max_abs_diff=0.0,
            cpp_seconds=0.0,
            python_seconds=0.0,
            cpp_events_per_sec=0.0,
            python_events_per_sec=0.0,
            speedup_vs_python=1.0,
        )

    headers_c = np.ascontiguousarray(headers, dtype=EVENT_HEADER_DTYPE)
    offsets_c = np.ascontiguousarray(offsets, dtype=np.uintp)
    levels_c = np.ascontiguousarray(levels, dtype=LEVEL_TICKS_DTYPE)

    with CppOrderBook(
        price_scale=price_scale,
        size_scale=size_scale,
        max_sequence_step=max_sequence_step,
        ofi_levels=ofi_levels,
        allow_fallback=False,
    ) as cpp_book:
        t0 = time.perf_counter()
        processed, cpp_metrics = cpp_book.apply_stream_ticks_array(
            headers_c,
            offsets_c,
            levels_c,
            stop_on_error=False,
        )
        cpp_dt = max(time.perf_counter() - t0, 1e-9)

    assert processed == n

    py_events: list[tuple[int, int, int, int, int, list[tuple[int, int, int]]]] = []
    for i in range(n):
        start = int(offsets_c[i])
        end = int(offsets_c[i + 1])
        lvls = [
            (
                int(levels_c[j]["side"]),
                int(levels_c[j]["price_ticks"]),
                int(levels_c[j]["size_ticks"]),
            )
            for j in range(start, end)
        ]
        py_events.append(
            (
                int(headers_c[i]["event_type"]),
                int(headers_c[i]["exchange_timestamp"]),
                int(headers_c[i]["local_timestamp"]),
                int(headers_c[i]["sequence"]),
                int(headers_c[i]["update_id"]),
                lvls,
            )
        )

    py_book = AtomicOrderBookReplayer(
        price_scale=price_scale,
        size_scale=size_scale,
        max_sequence_step=max_sequence_step,
        ofi_levels=ofi_levels,
    )
    t1 = time.perf_counter()
    py_metrics = [py_book.apply_raw_ticks(*ev) for ev in py_events]
    py_dt = max(time.perf_counter() - t1, 1e-9)

    int_fields = (
        "error_code",
        "bid_levels",
        "ask_levels",
        "segment",
        "initialized",
        "needs_resnapshot",
        "best_bid_ticks",
        "best_ask_ticks",
        "spread_ticks",
    )
    float_fields = (
        "best_bid",
        "best_ask",
        "best_bid_size",
        "best_ask_size",
        "mid",
        "microprice",
        "top_imbalance",
        "ofi_l1",
        "multi_level_ofi",
        "depth_imbalance_k",
    )

    mismatches = 0
    first_mismatch = ""
    max_abs_diff = 0.0

    for i in range(n):
        cm = cpp_metrics[i]
        pm = py_metrics[i]
        for fname in int_fields:
            c_val = int(cm[fname])
            p_val = int(getattr(pm, fname))
            if c_val != p_val:
                mismatches += 1
                if not first_mismatch:
                    first_mismatch = f"event {i} {fname}: cpp={c_val} != py={p_val}"
        for fname in float_fields:
            c_f = float(cm[fname])
            p_f = float(getattr(pm, fname))
            if math.isnan(c_f) and math.isnan(p_f):
                continue
            if math.isnan(c_f) != math.isnan(p_f):
                mismatches += 1
                if not first_mismatch:
                    first_mismatch = f"event {i} {fname}: cpp={c_f} != py={p_f}"
                continue
            diff = abs(c_f - p_f)
            if diff > max_abs_diff:
                max_abs_diff = diff
            if diff > tolerance:
                mismatches += 1
                if not first_mismatch:
                    first_mismatch = f"event {i} {fname}: cpp={c_f} != py={p_f} (diff={diff:.3e})"

    cpp_eps = n / cpp_dt
    py_eps = n / py_dt
    return L2ParityCheckResult(
        sample_events=n,
        sample_levels=int(len(levels_c)),
        passed=(mismatches == 0),
        mismatch_count=mismatches,
        first_mismatch=first_mismatch,
        max_abs_diff=float(max_abs_diff),
        cpp_seconds=float(cpp_dt),
        python_seconds=float(py_dt),
        cpp_events_per_sec=float(cpp_eps),
        python_events_per_sec=float(py_eps),
        speedup_vs_python=float(cpp_eps / max(py_eps, 1e-9)),
    )


def replay_l2_chunks_to_features(
    chunks: Iterable[tuple[NDArray[Any], NDArray[np.uintp], NDArray[Any]]],
    *,
    source_id: str,
    symbol: str,
    session_date: str,
    archive_key: str = "",
    archive_bytes: int = 0,
    archive_sha256: str = "",
    horizons_ms: Sequence[int] = (100, 500, 1000, 5000),
    latency_ms: int = 25,
    grid_ms: int = 1000,
    max_quote_age_ms: int = 5000,
    norm_window_seconds: int = 60,
    price_scale: int = 10_000,
    size_scale: int = 10_000,
    max_sequence_step: int = 1,
    parity_sample_events: int = 2_000,
    require_cpp: bool = True,
) -> L2ReplayOutput:
    """Replay CSR tick chunks through C++17 `CppOrderBook` and extract strictly causal (`t < d`) L2 features."""
    if grid_ms <= 0:
        raise ValueError("grid_ms must be positive")
    if max_quote_age_ms <= 0:
        raise ValueError("max_quote_age_ms must be positive")
    if latency_ms < 0:
        raise ValueError("latency_ms must be non-negative")
    sorted_horizons = tuple(sorted({int(h) for h in horizons_ms}))
    if not sorted_horizons or sorted_horizons[0] <= 0:
        raise ValueError("horizons_ms must contain positive integers")

    t_wall_start = time.perf_counter()
    cpp_replay_seconds = 0.0
    total_atomic_events = 0
    total_level_updates = 0
    snapshot_count = 0
    err_counts: dict[int, int] = {}

    # Retain only valid committed event 1D series for O(N) prefix-sum OFI/RV and exact forward targets.
    ev_ts_chunks: list[NDArray[np.int64]] = []
    ev_seg_chunks: list[NDArray[np.int32]] = []
    ev_bid_chunks: list[NDArray[np.float64]] = []
    ev_ask_chunks: list[NDArray[np.float64]] = []
    ev_bid_sz_chunks: list[NDArray[np.float64]] = []
    ev_ask_sz_chunks: list[NDArray[np.float64]] = []
    ev_ofi_l1_chunks: list[NDArray[np.float64]] = []
    ev_ofi_l2_l5_chunks: list[NDArray[np.float64]] = []
    ev_ofi_l6_l10_chunks: list[NDArray[np.float64]] = []
    bid_depth_chunks: list[NDArray[np.int32]] = []
    ask_depth_chunks: list[NDArray[np.int32]] = []

    # Grid-point snapshots captured strictly from events with exchange_timestamp < d.
    grid_ts_list: list[int] = []
    grid_bid_px_list: list[list[float]] = []
    grid_bid_sz_list: list[list[float]] = []
    grid_ask_px_list: list[list[float]] = []
    grid_ask_sz_list: list[list[float]] = []
    grid_segment_list: list[int] = []
    grid_initialized_list: list[bool] = []
    grid_depth_imb_l5_list: list[float] = []
    grid_depth_imb_l10_list: list[float] = []

    parity_result: L2ParityCheckResult | None = None
    next_grid_ts: int | None = None
    first_ts_ms: int | None = None
    last_ts_ms: int = 0
    running_max_ts: int = -1

    with (
        CppOrderBook(
            price_scale=price_scale,
            size_scale=size_scale,
            max_sequence_step=max_sequence_step,
            ofi_levels=5,
            allow_fallback=not require_cpp,
        ) as book5,
        CppOrderBook(
            price_scale=price_scale,
            size_scale=size_scale,
            max_sequence_step=max_sequence_step,
            ofi_levels=10,
            allow_fallback=not require_cpp,
        ) as book10,
    ):
        backend = book5.backend

        for headers, offsets, levels in chunks:
            m = int(len(headers))
            if m == 0:
                continue

            headers_c = np.ascontiguousarray(headers, dtype=EVENT_HEADER_DTYPE)
            offsets_c = np.ascontiguousarray(offsets, dtype=np.uintp)
            levels_c = np.ascontiguousarray(levels, dtype=LEVEL_TICKS_DTYPE)

            if parity_result is None and parity_sample_events > 0:
                p_n = min(m, parity_sample_events)
                p_lvl_end = int(offsets_c[p_n])
                parity_result = verify_real_l2_cpp_python_parity(
                    headers_c[:p_n],
                    offsets_c[: p_n + 1],
                    levels_c[:p_lvl_end],
                    price_scale=price_scale,
                    size_scale=size_scale,
                    max_sequence_step=max_sequence_step,
                    ofi_levels=10,
                )
                if not parity_result.passed:
                    raise RuntimeError(f"C++17 vs Python L2 parity failed: {parity_result.first_mismatch}")

            ts_c = np.asarray(headers_c["exchange_timestamp"], dtype=np.int64)
            if first_ts_ms is None:
                first_ts_ms = int(ts_c[0])
                next_grid_ts = ((first_ts_ms // grid_ms) + 1) * grid_ms
            if running_max_ts < 0:
                running_max_ts = int(ts_c[0])

            # Pass 1: Zero-copy C++17 batch replay at K=5 (exact L1 + L1..L5 OFI and pure C++ timing).
            tc0 = time.perf_counter()
            proc5, m5 = book5.apply_stream_ticks_array(headers_c, offsets_c, levels_c, stop_on_error=False)
            cpp_replay_seconds += time.perf_counter() - tc0
            assert proc5 == m

            # Pass 2: Stepped C++17 replay at K=10 stopping strictly BEFORE each decision time d (t < d).
            m10 = np.empty(m, dtype=EVENT_METRICS_DTYPE)
            cummax_ts = np.maximum(np.maximum.accumulate(ts_c), running_max_ts)
            chunk_max_ts = int(cummax_ts[-1])
            running_max_ts = chunk_max_ts
            last_ts_ms = max(last_ts_ms, chunk_max_ts)

            assert next_grid_ts is not None
            if next_grid_ts <= chunk_max_ts:
                grid_chunk = np.arange(next_grid_ts, chunk_max_ts + 1, grid_ms, dtype=np.int64)
                cutoffs = np.searchsorted(cummax_ts, grid_chunk, side="left")
                prev_idx = 0
                for g_ts_val, cut in zip(grid_chunk, cutoffs, strict=True):
                    cut_i = int(cut)
                    if cut_i > prev_idx:
                        lvl_start = int(offsets_c[prev_idx])
                        lvl_end = int(offsets_c[cut_i])
                        sub_offs = offsets_c[prev_idx : cut_i + 1] - lvl_start
                        book10.apply_stream_ticks_array(
                            headers_c[prev_idx:cut_i],
                            sub_offs,
                            levels_c[lvl_start:lvl_end],
                            stop_on_error=False,
                            out=m10[prev_idx:cut_i],
                        )
                        prev_idx = cut_i

                    cur_m = book10.metrics()
                    bs = book10.bids(max_levels=10)
                    aks = book10.asks(max_levels=10)
                    b_px = [lvl.price for lvl in bs] + [0.0] * (10 - len(bs))
                    b_sz = [lvl.size for lvl in bs] + [0.0] * (10 - len(bs))
                    a_px = [lvl.price for lvl in aks] + [0.0] * (10 - len(aks))
                    a_sz = [lvl.size for lvl in aks] + [0.0] * (10 - len(aks))

                    b5_sum = sum(b_sz[:5])
                    a5_sum = sum(a_sz[:5])
                    b10_sum = sum(b_sz)
                    a10_sum = sum(a_sz)
                    imb5 = (b5_sum - a5_sum) / (b5_sum + a5_sum) if (b5_sum + a5_sum) > 0.0 else float("nan")
                    imb10 = (b10_sum - a10_sum) / (b10_sum + a10_sum) if (b10_sum + a10_sum) > 0.0 else float("nan")

                    grid_ts_list.append(int(g_ts_val))
                    grid_bid_px_list.append(b_px)
                    grid_bid_sz_list.append(b_sz)
                    grid_ask_px_list.append(a_px)
                    grid_ask_sz_list.append(a_sz)
                    grid_segment_list.append(int(cur_m.segment))
                    grid_initialized_list.append(bool(cur_m.initialized))
                    grid_depth_imb_l5_list.append(imb5)
                    grid_depth_imb_l10_list.append(imb10)

                if prev_idx < m:
                    lvl_start = int(offsets_c[prev_idx])
                    sub_offs = offsets_c[prev_idx:] - lvl_start
                    book10.apply_stream_ticks_array(
                        headers_c[prev_idx:],
                        sub_offs,
                        levels_c[lvl_start:],
                        stop_on_error=False,
                        out=m10[prev_idx:],
                    )
                next_grid_ts = int(grid_chunk[-1]) + grid_ms
            else:
                book10.apply_stream_ticks_array(
                    headers_c,
                    offsets_c,
                    levels_c,
                    stop_on_error=False,
                    out=m10,
                )

            # Accumulate telemetry statistics.
            total_atomic_events += m
            total_level_updates += int(len(levels_c))
            snapshot_count += int(np.sum(headers_c["event_type"] == int(L2EventType.SNAPSHOT)))

            codes, counts = np.unique(m5["error_code"], return_counts=True)
            for c_val, cnt in zip(codes, counts, strict=True):
                key = int(c_val)
                err_counts[key] = err_counts.get(key, 0) + int(cnt)

            valid_mask = (m5["error_code"] == int(L2ErrorCode.OK)) & (m5["initialized"] == 1)
            if bool(np.any(valid_mask)):
                ev_ts_chunks.append(ts_c[valid_mask])
                ev_seg_chunks.append(np.asarray(m5["segment"][valid_mask], dtype=np.int32))
                ev_bid_chunks.append(np.asarray(m5["best_bid"][valid_mask], dtype=np.float64))
                ev_ask_chunks.append(np.asarray(m5["best_ask"][valid_mask], dtype=np.float64))
                ev_bid_sz_chunks.append(np.asarray(m5["best_bid_size"][valid_mask], dtype=np.float64))
                ev_ask_sz_chunks.append(np.asarray(m5["best_ask_size"][valid_mask], dtype=np.float64))
                ofi_1 = np.asarray(m5["ofi_l1"][valid_mask], dtype=np.float64)
                ofi_1_5 = np.asarray(m5["multi_level_ofi"][valid_mask], dtype=np.float64)
                ofi_1_10 = np.asarray(m10["multi_level_ofi"][valid_mask], dtype=np.float64)
                ev_ofi_l1_chunks.append(ofi_1)
                ev_ofi_l2_l5_chunks.append(ofi_1_5 - ofi_1)
                ev_ofi_l6_l10_chunks.append(ofi_1_10 - ofi_1_5)
                bid_depth_chunks.append(np.asarray(m5["bid_levels"][valid_mask], dtype=np.int32))
                ask_depth_chunks.append(np.asarray(m5["ask_levels"][valid_mask], dtype=np.int32))

        events_applied = book5.events_applied
        events_rejected = book5.events_rejected
        final_segment = int(book5.metrics().segment)

    if total_atomic_events == 0 or not ev_ts_chunks:
        raise ValueError(f"No valid committed L2 events replayed for {symbol} {session_date}")

    ev_ts = np.concatenate(ev_ts_chunks)
    ev_seg = np.concatenate(ev_seg_chunks)
    ev_bid = np.concatenate(ev_bid_chunks)
    ev_ask = np.concatenate(ev_ask_chunks)
    ev_bid_sz = np.concatenate(ev_bid_sz_chunks)
    ev_ask_sz = np.concatenate(ev_ask_sz_chunks)
    ev_ofi_l1 = np.concatenate(ev_ofi_l1_chunks)
    ev_ofi_l2_l5 = np.concatenate(ev_ofi_l2_l5_chunks)
    ev_ofi_l6_l10 = np.concatenate(ev_ofi_l6_l10_chunks)
    ev_mid = 0.5 * (ev_bid + ev_ask)

    bid_depths = np.concatenate(bid_depth_chunks)
    ask_depths = np.concatenate(ask_depth_chunks)

    # Build strictly causal (t < d) multi-level feature table on the regular decision grid.
    features_df = _build_causal_l2_feature_frame(
        session_date=session_date,
        symbol=symbol,
        ev_ts=ev_ts,
        ev_seg=ev_seg,
        ev_bid=ev_bid,
        ev_ask=ev_ask,
        ev_bid_sz=ev_bid_sz,
        ev_ask_sz=ev_ask_sz,
        ev_mid=ev_mid,
        ev_ofi_l1=ev_ofi_l1,
        ev_ofi_l2_l5=ev_ofi_l2_l5,
        ev_ofi_l6_l10=ev_ofi_l6_l10,
        grid_ts=np.asarray(grid_ts_list, dtype=np.int64),
        grid_bid_px=np.asarray(grid_bid_px_list, dtype=np.float64)
        if grid_bid_px_list
        else np.empty((0, 10), dtype=np.float64),
        grid_bid_sz=np.asarray(grid_bid_sz_list, dtype=np.float64)
        if grid_bid_sz_list
        else np.empty((0, 10), dtype=np.float64),
        grid_ask_px=np.asarray(grid_ask_px_list, dtype=np.float64)
        if grid_ask_px_list
        else np.empty((0, 10), dtype=np.float64),
        grid_ask_sz=np.asarray(grid_ask_sz_list, dtype=np.float64)
        if grid_ask_sz_list
        else np.empty((0, 10), dtype=np.float64),
        grid_segment=np.asarray(grid_segment_list, dtype=np.int32),
        grid_initialized=np.asarray(grid_initialized_list, dtype=np.bool_),
        grid_depth_imb_l5=np.asarray(grid_depth_imb_l5_list, dtype=np.float64),
        grid_depth_imb_l10=np.asarray(grid_depth_imb_l10_list, dtype=np.float64),
        horizons_ms=sorted_horizons,
        latency_ms=latency_ms,
        grid_ms=grid_ms,
        max_quote_age_ms=max_quote_age_ms,
        norm_window_seconds=norm_window_seconds,
    )

    wall_dt = max(time.perf_counter() - t_wall_start, 1e-9)
    cpp_dt = max(cpp_replay_seconds, 1e-9)

    known_err_keys = {
        int(L2ErrorCode.OK),
        int(L2ErrorCode.SEQUENCE_GAP),
        int(L2ErrorCode.BACKWARD_TIMESTAMP),
        int(L2ErrorCode.DUPLICATE_SEQUENCE),
        int(L2ErrorCode.CROSSED_BOOK),
        int(L2ErrorCode.NEEDS_RESNAPSHOT),
    }
    other_errors = sum(v for k, v in err_counts.items() if k not in known_err_keys)

    p_res = parity_result or L2ParityCheckResult(
        sample_events=0,
        sample_levels=0,
        passed=True,
        mismatch_count=0,
        first_mismatch="",
        max_abs_diff=0.0,
        cpp_seconds=0.0,
        python_seconds=0.0,
        cpp_events_per_sec=0.0,
        python_events_per_sec=0.0,
        speedup_vs_python=0.0,
    )

    first_ts = first_ts_ms if first_ts_ms is not None else 0
    telemetry = L2ReplayTelemetry(
        source_id=source_id,
        symbol=symbol,
        session_date=session_date,
        archive_key=archive_key,
        archive_bytes=int(archive_bytes),
        archive_sha256=archive_sha256,
        backend=backend,
        total_atomic_events=int(total_atomic_events),
        total_level_updates=int(total_level_updates),
        events_applied=int(events_applied),
        events_rejected=int(events_rejected),
        mean_levels_per_event=float(total_level_updates / max(total_atomic_events, 1)),
        snapshot_count=int(snapshot_count),
        snapshot_resets=int(final_segment + 1),
        sequence_gaps=int(err_counts.get(int(L2ErrorCode.SEQUENCE_GAP), 0)),
        backward_timestamps=int(err_counts.get(int(L2ErrorCode.BACKWARD_TIMESTAMP), 0)),
        duplicate_sequences=int(err_counts.get(int(L2ErrorCode.DUPLICATE_SEQUENCE), 0)),
        crossed_book_detections=int(err_counts.get(int(L2ErrorCode.CROSSED_BOOK), 0)),
        needs_resnapshot_rejections=int(err_counts.get(int(L2ErrorCode.NEEDS_RESNAPSHOT), 0)),
        other_errors=int(other_errors),
        bid_depth_min=int(np.min(bid_depths)),
        bid_depth_median=float(np.median(bid_depths)),
        bid_depth_max=int(np.max(bid_depths)),
        ask_depth_min=int(np.min(ask_depths)),
        ask_depth_median=float(np.median(ask_depths)),
        ask_depth_max=int(np.max(ask_depths)),
        replay_wall_seconds=float(wall_dt),
        cpp_replay_seconds=float(cpp_dt),
        cpp_events_per_sec=float(total_atomic_events / cpp_dt),
        cpp_ns_per_event=float(cpp_dt * 1e9 / max(total_atomic_events, 1)),
        cpp_levels_per_sec=float(total_level_updates / cpp_dt),
        cpp_ns_per_level=float(cpp_dt * 1e9 / max(total_level_updates, 1)),
        parity_sample_events=int(p_res.sample_events),
        parity_passed=bool(p_res.passed),
        parity_max_abs_diff=float(p_res.max_abs_diff),
        parity_cpp_events_per_sec=float(p_res.cpp_events_per_sec),
        parity_python_events_per_sec=float(p_res.python_events_per_sec),
        cpp_vs_python_speedup=float(p_res.speedup_vs_python),
        first_ts_ms=int(first_ts),
        last_ts_ms=int(last_ts_ms),
        span_seconds=float((last_ts_ms - first_ts) / 1000.0),
    )
    return L2ReplayOutput(features_df=features_df, telemetry=telemetry)


def _build_causal_l2_feature_frame(
    *,
    session_date: str,
    symbol: str,
    ev_ts: NDArray[np.int64],
    ev_seg: NDArray[np.int32],
    ev_bid: NDArray[np.float64],
    ev_ask: NDArray[np.float64],
    ev_bid_sz: NDArray[np.float64],
    ev_ask_sz: NDArray[np.float64],
    ev_mid: NDArray[np.float64],
    ev_ofi_l1: NDArray[np.float64],
    ev_ofi_l2_l5: NDArray[np.float64],
    ev_ofi_l6_l10: NDArray[np.float64],
    grid_ts: NDArray[np.int64],
    grid_bid_px: NDArray[np.float64],
    grid_bid_sz: NDArray[np.float64],
    grid_ask_px: NDArray[np.float64],
    grid_ask_sz: NDArray[np.float64],
    grid_segment: NDArray[np.int32],
    grid_initialized: NDArray[np.bool_],
    grid_depth_imb_l5: NDArray[np.float64],
    grid_depth_imb_l10: NDArray[np.float64],
    horizons_ms: tuple[int, ...],
    latency_ms: int,
    grid_ms: int,
    max_quote_age_ms: int,
    norm_window_seconds: int,
) -> pl.DataFrame:
    """Construct strictly causal (`t < d`) multi-level L2 features and exact forward targets."""
    g_n = int(grid_ts.shape[0])
    if g_n == 0:
        raise ValueError("Decision grid is empty; L2 stream span is shorter than grid_ms")

    # Locate the last committed event strictly before each decision time d (`ev_ts < d`).
    hi = np.searchsorted(ev_ts, grid_ts, side="left")
    idx = hi - 1
    has_prior = idx >= 0
    safe_idx = np.maximum(idx, 0)

    quote_age_ms = np.where(has_prior, grid_ts - ev_ts[safe_idx], max_quote_age_ms + 1)
    bid = np.where(has_prior, ev_bid[safe_idx], np.nan)
    ask = np.where(has_prior, ev_ask[safe_idx], np.nan)
    bid_sz = np.where(has_prior, ev_bid_sz[safe_idx], np.nan)
    ask_sz = np.where(has_prior, ev_ask_sz[safe_idx], np.nan)
    mid = np.where(has_prior, ev_mid[safe_idx], np.nan)

    valid = (
        has_prior
        & grid_initialized
        & (quote_age_ms <= max_quote_age_ms)
        & np.isfinite(bid)
        & np.isfinite(ask)
        & (bid > 0.0)
        & (ask > bid)
        & np.isfinite(bid_sz)
        & np.isfinite(ask_sz)
        & ((bid_sz + ask_sz) > 0.0)
    )

    # L1 instantaneous book state features.
    with np.errstate(divide="ignore", invalid="ignore"):
        spread_bps = np.where(valid, 1e4 * (ask - bid) / mid, np.nan)
        top_total = bid_sz + ask_sz
        top_imbalance = np.where(valid, (bid_sz - ask_sz) / top_total, np.nan)
        microprice = np.where(valid, (bid * ask_sz + ask * bid_sz) / top_total, np.nan)
        microprice_dev_bps = np.where(valid, 1e4 * (microprice - mid) / mid, np.nan)

    # Causal rolling mean depth normalizers by depth band (using strictly `<= g`, hence `t < d`).
    win_steps = max(1, int(round((norm_window_seconds * 1000.0) / float(grid_ms))))
    depth_l1_raw = 0.5 * (grid_bid_sz[:, 0] + grid_ask_sz[:, 0])
    depth_l2_l5_raw = 0.5 * (np.sum(grid_bid_sz[:, 1:5], axis=1) + np.sum(grid_ask_sz[:, 1:5], axis=1))
    depth_l6_l10_raw = 0.5 * (np.sum(grid_bid_sz[:, 5:10], axis=1) + np.sum(grid_ask_sz[:, 5:10], axis=1))
    depth_l1_l10_raw = 0.5 * (np.sum(grid_bid_sz[:, :10], axis=1) + np.sum(grid_ask_sz[:, :10], axis=1))

    roll_depth_l1 = _causal_rolling_mean(depth_l1_raw, valid, win_steps)
    roll_depth_l2_l5 = _causal_rolling_mean(depth_l2_l5_raw, valid, win_steps)
    roll_depth_l6_l10 = _causal_rolling_mean(depth_l6_l10_raw, valid, win_steps)
    roll_depth_l1_l10 = _causal_rolling_mean(depth_l1_l10_raw, valid, win_steps)

    # Strictly causal prefix-summed OFI over [d - W, d) decomposed by depth band.
    n_ev = int(ev_ts.shape[0])
    cs_l1 = np.empty(n_ev + 1, dtype=np.float64)
    cs_l1[0] = 0.0
    np.cumsum(ev_ofi_l1, out=cs_l1[1:])

    cs_l2_l5 = np.empty(n_ev + 1, dtype=np.float64)
    cs_l2_l5[0] = 0.0
    np.cumsum(ev_ofi_l2_l5, out=cs_l2_l5[1:])

    cs_l6_l10 = np.empty(n_ev + 1, dtype=np.float64)
    cs_l6_l10[0] = 0.0
    np.cumsum(ev_ofi_l6_l10, out=cs_l6_l10[1:])

    lo_1s = np.searchsorted(ev_ts, grid_ts - 1_000, side="left")
    lo_5s = np.searchsorted(ev_ts, grid_ts - 5_000, side="left")

    ofi_l1_1s = np.where(valid, (cs_l1[hi] - cs_l1[lo_1s]) / roll_depth_l1, np.nan)
    ofi_l1_5s = np.where(valid, (cs_l1[hi] - cs_l1[lo_5s]) / roll_depth_l1, np.nan)
    ofi_l2_l5_1s = np.where(valid, (cs_l2_l5[hi] - cs_l2_l5[lo_1s]) / roll_depth_l2_l5, np.nan)
    ofi_l2_l5_5s = np.where(valid, (cs_l2_l5[hi] - cs_l2_l5[lo_5s]) / roll_depth_l2_l5, np.nan)
    ofi_l6_l10_1s = np.where(valid, (cs_l6_l10[hi] - cs_l6_l10[lo_1s]) / roll_depth_l6_l10, np.nan)

    # Strictly causal 1s mid return and 5s realized volatility (guarded against segment resets).
    prev_1s_idx = lo_1s - 1
    has_prev_1s = (prev_1s_idx >= 0) & valid
    safe_prev_1s = np.maximum(prev_1s_idx, 0)
    same_seg_1s = has_prev_1s & (ev_seg[safe_prev_1s] == ev_seg[safe_idx]) & (ev_mid[safe_prev_1s] > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret_1s_bps = np.where(
            valid,
            np.where(same_seg_1s, 1e4 * (mid - ev_mid[safe_prev_1s]) / ev_mid[safe_prev_1s], 0.0),
            np.nan,
        )

    ev_sq_ret = np.zeros(n_ev, dtype=np.float64)
    if n_ev > 1:
        same_seg_ev = (ev_seg[1:] == ev_seg[:-1]) & (ev_mid[:-1] > 0.0) & np.isfinite(ev_mid[1:]) & np.isfinite(ev_mid[:-1])
        with np.errstate(divide="ignore", invalid="ignore"):
            step_ret = np.where(same_seg_ev, 1e4 * (ev_mid[1:] - ev_mid[:-1]) / ev_mid[:-1], 0.0)
        ev_sq_ret[1:] = step_ret * step_ret
    cs_sq = np.empty(n_ev + 1, dtype=np.float64)
    cs_sq[0] = 0.0
    np.cumsum(ev_sq_ret, out=cs_sq[1:])
    rv_5s_bps = np.where(valid, np.sqrt(np.maximum(cs_sq[hi] - cs_sq[lo_5s], 0.0)), np.nan)

    # Multi-level depth depletion across L2..L5 over trailing 1s (signed net liquidity addition/removal).
    bid_l2_l5 = np.sum(grid_bid_sz[:, 1:5], axis=1)
    ask_l2_l5 = np.sum(grid_ask_sz[:, 1:5], axis=1)
    step_1s = max(1, int(round(1000.0 / float(grid_ms))))
    depth_depletion_l5_1s = np.full(g_n, np.nan, dtype=np.float64)
    if g_n > 0:
        depth_depletion_l5_1s[valid] = 0.0
    if g_n > step_1s:
        can_diff = (
            valid[step_1s:]
            & valid[:-step_1s]
            & (grid_segment[step_1s:] == grid_segment[:-step_1s])
        )
        d_bid = bid_l2_l5[step_1s:] - bid_l2_l5[:-step_1s]
        d_ask = ask_l2_l5[step_1s:] - ask_l2_l5[:-step_1s]
        depth_depletion_l5_1s[step_1s:] = np.where(
            valid[step_1s:],
            np.where(can_diff, (d_bid - d_ask) / roll_depth_l2_l5[step_1s:], 0.0),
            np.nan,
        )

    # Book slope across top-10 bid/ask levels: cumulative depth per bp from mid, normalized by rolling top-10 depth.
    bid_present = (grid_bid_px > 0.0) & (grid_bid_sz > 0.0)
    ask_present = (grid_ask_px > 0.0) & (grid_ask_sz > 0.0)
    bid_counts = np.sum(bid_present, axis=1)
    ask_counts = np.sum(ask_present, axis=1)
    last_bid_col = np.clip(bid_counts - 1, 0, 9)
    last_ask_col = np.clip(ask_counts - 1, 0, 9)
    row_idx = np.arange(g_n, dtype=np.int64)

    deep_bid_px = grid_bid_px[row_idx, last_bid_col]
    deep_ask_px = grid_ask_px[row_idx, last_ask_col]
    cum_bid_10 = np.sum(np.where(bid_present, grid_bid_sz, 0.0), axis=1)
    cum_ask_10 = np.sum(np.where(ask_present, grid_ask_sz, 0.0), axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        dist_bid_bps = np.maximum(1e4 * (mid - deep_bid_px) / mid, _MIN_SLOPE_DIST_BPS)
        dist_ask_bps = np.maximum(1e4 * (deep_ask_px - mid) / mid, _MIN_SLOPE_DIST_BPS)
        raw_slope_bid = np.where(valid & (bid_counts > 0), cum_bid_10 / dist_bid_bps, np.nan)
        raw_slope_ask = np.where(valid & (ask_counts > 0), cum_ask_10 / dist_ask_bps, np.nan)
        book_slope_bid = np.where(valid, raw_slope_bid / roll_depth_l1_l10, np.nan)
        book_slope_ask = np.where(valid, raw_slope_ask / roll_depth_l1_l10, np.nan)
        slope_sum = raw_slope_bid + raw_slope_ask
        book_slope_imbalance = np.where(
            valid & np.isfinite(slope_sum) & (slope_sum > 0.0),
            (raw_slope_bid - raw_slope_ask) / slope_sum,
            np.nan,
        )

    depth_imb_l5 = np.where(valid, grid_depth_imb_l5, np.nan)
    depth_imb_l10 = np.where(valid, grid_depth_imb_l10, np.nan)

    # Exact forward targets aligned to the decision grid via shared `compute_forward_target`.
    quote_stream = QuoteTickStream(
        ts_ms=ev_ts,
        bid=ev_bid,
        ask=ev_ask,
        bid_qty=ev_bid_sz,
        ask_qty=ev_ask_sz,
    )

    columns: dict[str, Any] = {
        "session_date": [session_date] * g_n,
        "symbol": [symbol] * g_n,
        "ts_ms": grid_ts,
        "segment": grid_segment,
        "quote_age_ms": quote_age_ms.astype(np.int64),
        "valid": valid,
        "mid": mid,
        # L1 baseline features
        "spread_bps": spread_bps,
        "top_imbalance": top_imbalance,
        "microprice_dev_bps": microprice_dev_bps,
        "ofi_l1_1s": ofi_l1_1s,
        "ofi_l1_5s": ofi_l1_5s,
        "ret_1s_bps": ret_1s_bps,
        "rv_5s_bps": rv_5s_bps,
        # L2..L5 features
        "ofi_l2_l5_1s": ofi_l2_l5_1s,
        "ofi_l2_l5_5s": ofi_l2_l5_5s,
        "depth_imbalance_l5": depth_imb_l5,
        "depth_depletion_l5_1s": depth_depletion_l5_1s,
        # L6..L10 + book slope features
        "ofi_l6_l10_1s": ofi_l6_l10_1s,
        "depth_imbalance_l10": depth_imb_l10,
        "book_slope_bid": book_slope_bid,
        "book_slope_ask": book_slope_ask,
        "book_slope_imbalance": book_slope_imbalance,
    }

    for horizon_ms in horizons_ms:
        target = compute_forward_target(
            grid_ts,
            quote_stream,
            latency_ms=latency_ms,
            horizon_ms=horizon_ms,
            compute_labels=False,
        )
        # Invalidate targets whose entry or exit spans a snapshot-reset segment boundary.
        entry_idx = np.searchsorted(ev_ts, grid_ts + latency_ms, side="left")
        exit_idx = np.searchsorted(ev_ts, grid_ts + latency_ms + horizon_ms, side="left")
        in_bounds = (entry_idx < n_ev) & (exit_idx < n_ev)
        safe_e = np.minimum(entry_idx, max(n_ev - 1, 0))
        safe_x = np.minimum(exit_idx, max(n_ev - 1, 0))
        same_target_seg = in_bounds & (ev_seg[safe_e] == ev_seg[safe_x])
        target_ok = valid & target.valid & same_target_seg & np.isfinite(target.mid_ret_bps)

        columns[f"target_mid_ret_bps_{horizon_ms}"] = np.where(target_ok, target.mid_ret_bps, np.nan)
        columns[f"target_valid_{horizon_ms}"] = target_ok
        columns[f"target_exit_ts_ms_{horizon_ms}"] = target.exit_ts_ms

    return pl.DataFrame(columns)


def replay_l2_archive(
    archive_path: Path | str,
    *,
    source_id: str,
    symbol: str,
    session_date: str,
    archive_key: str | None = None,
    horizons_ms: Sequence[int] = (100, 500, 1000, 5000),
    latency_ms: int = 25,
    grid_ms: int = 1000,
    max_quote_age_ms: int = 5000,
    norm_window_seconds: int = 60,
    price_scale: int = 10_000,
    size_scale: int = 10_000,
    max_sequence_step: int = 1,
    parity_sample_events: int = 2_000,
    chunk_events: int = _DEFAULT_CHUNK_EVENTS,
    max_events: int | None = None,
    require_cpp: bool = True,
) -> L2ReplayOutput:
    """Replay a real Bybit `ob500.data.zip` or Tardis `incremental_book_L2` archive through C++17."""
    path = Path(archive_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = sha256_file(path)
    size_bytes = int(path.stat().st_size)
    key = archive_key if archive_key is not None else path.name

    src = source_id.strip().lower()
    if src == "bybit":
        chunks = iter_bybit_csr_chunks(
            path,
            price_scale=price_scale,
            size_scale=size_scale,
            chunk_events=chunk_events,
            max_events=max_events,
        )
    elif src == "tardis":
        chunks = iter_tardis_csr_chunks(
            path,
            price_scale=price_scale,
            size_scale=size_scale,
            chunk_events=chunk_events,
            max_events=max_events,
        )
    else:
        raise ValueError(f"Unsupported L2 archive source_id {source_id!r}; expected 'bybit' or 'tardis'")

    return replay_l2_chunks_to_features(
        chunks,
        source_id=src,
        symbol=symbol,
        session_date=session_date,
        archive_key=key,
        archive_bytes=size_bytes,
        archive_sha256=digest,
        horizons_ms=horizons_ms,
        latency_ms=latency_ms,
        grid_ms=grid_ms,
        max_quote_age_ms=max_quote_age_ms,
        norm_window_seconds=norm_window_seconds,
        price_scale=price_scale,
        size_scale=size_scale,
        max_sequence_step=max_sequence_step,
        parity_sample_events=parity_sample_events,
        require_cpp=require_cpp,
    )


def _select_purged_split(
    df: pl.DataFrame,
    *,
    horizon_ms: int,
    train_fraction: float,
    purge_ms: int,
    embargo_ms: int,
    train_dates: Sequence[str] | None,
    test_dates: Sequence[str] | None,
) -> tuple[NDArray[np.int64], NDArray[np.int64], int, str]:
    """Build strictly chronological purged + embargoed train/test indices."""
    target_valid_col = f"target_valid_{horizon_ms}"
    target_exit_col = f"target_exit_ts_ms_{horizon_ms}"
    target_col = f"target_mid_ret_bps_{horizon_ms}"

    ts_all = df["ts_ms"].to_numpy().astype(np.int64)
    exit_all = df[target_exit_col].to_numpy().astype(np.int64)
    y_all = df[target_col].to_numpy().astype(np.float64)
    row_valid = (
        df["valid"].to_numpy().astype(np.bool_)
        & df[target_valid_col].to_numpy().astype(np.bool_)
        & np.isfinite(y_all)
        & (exit_all >= ts_all)
    )
    dates_all = df["session_date"].to_list()
    unique_dates = sorted({str(d) for d in dates_all})

    if train_dates is not None and test_dates is not None:
        tr_set = set(train_dates)
        te_set = set(test_dates)
        if tr_set & te_set:
            raise ValueError("train_dates and test_dates must be disjoint")
        if max(tr_set) >= min(te_set):
            raise ValueError("train_dates must strictly precede test_dates chronologically")
        date_arr = np.asarray(dates_all, dtype=object)
        raw_train = np.flatnonzero(row_valid & np.isin(date_arr, list(tr_set))).astype(np.int64)
        test_idx = np.flatnonzero(row_valid & np.isin(date_arr, list(te_set))).astype(np.int64)
        split_desc = f"cross_day_purged(train={sorted(tr_set)}, test={sorted(te_set)}, purge={purge_ms}ms, embargo={embargo_ms}ms)"
    elif len(unique_dates) >= 2:
        tr_dates = unique_dates[:-1]
        te_dates = [unique_dates[-1]]
        date_arr = np.asarray(dates_all, dtype=object)
        raw_train = np.flatnonzero(row_valid & np.isin(date_arr, tr_dates)).astype(np.int64)
        test_idx = np.flatnonzero(row_valid & np.isin(date_arr, te_dates)).astype(np.int64)
        split_desc = f"cross_day_purged(train={tr_dates}, test={te_dates}, purge={purge_ms}ms, embargo={embargo_ms}ms)"
    else:
        valid_idx = np.flatnonzero(row_valid).astype(np.int64)
        if valid_idx.size < 20:
            raise ValueError(f"Insufficient valid rows ({valid_idx.size}) for purged chronological split")
        cut = int(round(valid_idx.size * train_fraction))
        cut = max(10, min(valid_idx.size - 10, cut))
        raw_train = valid_idx[:cut]
        test_idx = valid_idx[cut:]
        split_desc = (
            f"intraday_chronological_purged(train_frac={train_fraction:.2f}, "
            f"purge={purge_ms}ms, embargo={embargo_ms}ms)"
        )

    if raw_train.size == 0 or test_idx.size == 0:
        raise ValueError("Purged split produced empty train or test partition")

    test_start_ts = int(np.min(ts_all[test_idx]))
    keep = (ts_all[raw_train] < (test_start_ts - purge_ms - embargo_ms)) & (
        exit_all[raw_train] < (test_start_ts - embargo_ms)
    )
    train_idx = raw_train[keep]
    n_purged = int(raw_train.size - train_idx.size)
    if train_idx.size < 10:
        raise ValueError(f"Too few training rows remaining after purge/embargo ({train_idx.size})")
    return train_idx, test_idx, n_purged, split_desc


def _select_ridge_alpha_purged(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    ts_train: NDArray[np.int64],
    exit_train: NDArray[np.int64],
    *,
    ridge_alphas: Sequence[float],
    purge_ms: int,
    embargo_ms: int,
) -> tuple[float, int]:
    """Choose Ridge regularization alpha strictly inside the training split using purged inner validation."""
    alphas = tuple(float(a) for a in ridge_alphas)
    if not alphas:
        raise ValueError("ridge_alphas must be non-empty")
    n = int(x_train.shape[0])
    if len(alphas) == 1 or n < 40:
        return alphas[0], 0

    val_cut = int(round(n * 0.75))
    val_cut = max(15, min(n - 10, val_cut))
    val_start_ts = int(ts_train[val_cut])
    inner_keep = (ts_train[:val_cut] < (val_start_ts - purge_ms - embargo_ms)) & (
        exit_train[:val_cut] < (val_start_ts - embargo_ms)
    )
    inner_tr = np.flatnonzero(inner_keep)
    if inner_tr.size < 10:
        # Short series: drop the extra gap, but never train on labels that end inside validation.
        inner_tr = np.flatnonzero(exit_train[:val_cut] < val_start_ts)
        if inner_tr.size < 10:
            return alphas[0], 0
    inner_val = np.arange(val_cut, n, dtype=np.int64)

    scaler = FoldStandardizer.fit(x_train[inner_tr])
    z_tr = scaler.transform(x_train[inner_tr])
    z_val = scaler.transform(x_train[inner_val])
    y_tr = y_train[inner_tr]
    y_val = y_train[inner_val]

    best_alpha = alphas[0]
    best_mse = math.inf
    for alpha in alphas:
        model = Ridge(alpha=alpha)
        model.fit(z_tr, y_tr)
        preds = np.asarray(model.predict(z_val), dtype=np.float64)
        mse = float(np.mean((y_val - preds) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha
    return best_alpha, int(inner_val.size)


def _effective_hac_lags(n_obs: int, *, latency_ms: int, horizon_ms: int, grid_ms: int) -> int | None:
    if n_obs <= 2:
        return 0
    overlap_lags = int(math.ceil((latency_ms + horizon_ms) / max(grid_ms, 1)))
    auto_lags = int(math.floor(4.0 * ((n_obs / 100.0) ** (2.0 / 9.0))))
    chosen = max(overlap_lags, auto_lags)
    return min(chosen, n_obs - 1)


def evaluate_l2_feature_panel(
    df: pl.DataFrame,
    *,
    horizons_ms: Sequence[int] = (100, 500, 1000, 5000),
    latency_ms: int = 25,
    grid_ms: int = 1000,
    ridge_alphas: Sequence[float] = (1.0, 10.0, 100.0, 1000.0),
    include_hgb: bool = True,
    train_fraction: float = 0.6,
    purge_ms: int = 60_000,
    embargo_ms: int = 60_000,
    train_dates: Sequence[str] | None = None,
    test_dates: Sequence[str] | None = None,
    random_seed: int = 42,
) -> tuple[list[L2BandEvalResult], dict[str, float], str]:
    """Run strictly out-of-sample purged depth-band evaluation (L1 vs L1+L2..L5 vs L1+L2..L10)."""
    results: list[L2BandEvalResult] = []
    feature_coefs_1000ms: dict[str, float] = {}
    split_description = ""

    ts_all = df["ts_ms"].to_numpy().astype(np.int64)
    all_cols = list(ALL_L2_FEATURE_COLS)
    missing_cols = [col for col in all_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Feature panel missing required L2 columns: {missing_cols}")

    x_full = df.select(all_cols).to_numpy().astype(np.float64)
    col_to_idx = {col: i for i, col in enumerate(all_cols)}

    for horizon_ms in sorted({int(h) for h in horizons_ms}):
        train_idx, test_idx, n_purged, split_desc = _select_purged_split(
            df,
            horizon_ms=horizon_ms,
            train_fraction=train_fraction,
            purge_ms=purge_ms,
            embargo_ms=embargo_ms,
            train_dates=train_dates,
            test_dates=test_dates,
        )
        if not split_description:
            split_description = split_desc

        y_all = df[f"target_mid_ret_bps_{horizon_ms}"].to_numpy().astype(np.float64)
        exit_all = df[f"target_exit_ts_ms_{horizon_ms}"].to_numpy().astype(np.int64)

        y_tr = y_all[train_idx]
        y_te = y_all[test_idx]
        ts_tr = ts_all[train_idx]
        exit_tr = exit_all[train_idx]
        y_bar_tr = float(np.mean(y_tr))
        null_mse = float(np.mean((y_te - y_bar_tr) ** 2))
        hac_lags = _effective_hac_lags(int(y_te.size), latency_ms=latency_ms, horizon_ms=horizon_ms, grid_ms=grid_ms)

        # Evaluate Ridge across the 3 nested depth bands: L1 -> L1+L2..L5 -> L1+L2..L10.
        ridge_sq_err: dict[str, NDArray[np.float64]] = {}
        ridge_r2: dict[str, float] = {}
        ridge_ic: dict[str, float] = {}

        for band_pos, band_name in enumerate(_DEPTH_BAND_ORDER):
            band_cols = DEPTH_BAND_FEATURE_SETS[band_name]
            idx_cols = [col_to_idx[c] for c in band_cols]
            x_tr_b = x_full[train_idx][:, idx_cols]
            x_te_b = x_full[test_idx][:, idx_cols]

            best_alpha, n_val = _select_ridge_alpha_purged(
                x_tr_b,
                y_tr,
                ts_tr,
                exit_tr,
                ridge_alphas=ridge_alphas,
                purge_ms=purge_ms,
                embargo_ms=embargo_ms,
            )

            scaler = FoldStandardizer.fit(x_tr_b)
            z_tr = scaler.transform(x_tr_b)
            z_te = scaler.transform(x_te_b)

            model = Ridge(alpha=best_alpha)
            model.fit(z_tr, y_tr)
            preds = np.asarray(model.predict(z_te), dtype=np.float64)

            sq_err = (y_te - preds) ** 2
            mse = float(np.mean(sq_err))
            oos_r2 = 1.0 - (mse / null_mse) if null_mse > 1e-18 else 0.0
            spearman_ic = _safe_spearman(preds, y_te)
            pearson_ic = _safe_pearson(preds, y_te)

            ridge_sq_err[band_name] = sq_err
            ridge_r2[band_name] = oos_r2
            ridge_ic[band_name] = spearman_ic

            if horizon_ms == 1000 and band_name == "L1+L2..L10":
                coef_arr = np.asarray(model.coef_, dtype=np.float64)
                feature_coefs_1000ms = {
                    col: float(coef_arr[i]) for i, col in enumerate(band_cols)
                }

            if band_name == "L1":
                delta_r2_bps = 0.0
                delta_ic = 0.0
                hac_mean = 0.0
                hac_se = 0.0
                hac_t = 0.0
                hac_p1 = 0.5
                hac_p2 = 1.0
                used_lags = 0 if hac_lags is None else hac_lags
                prev_dr2: float | None = None
                prev_dic: float | None = None
                prev_t: float | None = None
                prev_p2: float | None = None
            else:
                loss_diff_l1 = ridge_sq_err["L1"] - sq_err
                hac_vs_l1 = newey_west_hac(loss_diff_l1, lags=hac_lags)
                delta_r2_bps = (oos_r2 - ridge_r2["L1"]) * 1e4
                delta_ic = spearman_ic - ridge_ic["L1"]
                hac_mean = hac_vs_l1.mean
                hac_se = hac_vs_l1.se
                hac_t = hac_vs_l1.t_stat
                hac_p1 = hac_vs_l1.p_one_sided
                hac_p2 = hac_vs_l1.p_two_sided
                used_lags = hac_vs_l1.lags

                prev_band = _DEPTH_BAND_ORDER[band_pos - 1]
                loss_diff_prev = ridge_sq_err[prev_band] - sq_err
                hac_prev = newey_west_hac(loss_diff_prev, lags=hac_lags)
                prev_dr2 = (oos_r2 - ridge_r2[prev_band]) * 1e4
                prev_dic = spearman_ic - ridge_ic[prev_band]
                prev_t = hac_prev.t_stat
                prev_p2 = hac_prev.p_two_sided

            results.append(
                L2BandEvalResult(
                    band_name=band_name,
                    model_name="ridge",
                    horizon_ms=horizon_ms,
                    latency_ms=latency_ms,
                    n_features=len(band_cols),
                    selected_alpha=float(best_alpha),
                    n_train=int(train_idx.size),
                    n_val=int(n_val),
                    n_purged=int(n_purged),
                    n_test=int(test_idx.size),
                    oos_r2=float(oos_r2),
                    oos_r2_bps=float(oos_r2 * 1e4),
                    oos_spearman_ic=float(spearman_ic),
                    oos_pearson_ic=float(pearson_ic),
                    oos_mse=float(mse),
                    oos_null_mse=float(null_mse),
                    delta_r2_vs_l1_bps=float(delta_r2_bps),
                    delta_ic_vs_l1=float(delta_ic),
                    hac_mse_diff_mean=float(hac_mean),
                    hac_mse_diff_se=float(hac_se),
                    hac_t_stat=float(hac_t),
                    hac_p_one_sided=float(hac_p1),
                    hac_p_two_sided=float(hac_p2),
                    hac_lags=int(used_lags),
                    delta_r2_vs_prev_band_bps=None if prev_dr2 is None else float(prev_dr2),
                    delta_ic_vs_prev_band=None if prev_dic is None else float(prev_dic),
                    prev_band_hac_t_stat=None if prev_t is None else float(prev_t),
                    prev_band_hac_p_two_sided=None if prev_p2 is None else float(prev_p2),
                )
            )

        # Optional non-linear HGB robustness check comparing L1 vs L1+L2..L10.
        if include_hgb and int(train_idx.size) >= 50:
            hgb_sq_err: dict[str, NDArray[np.float64]] = {}
            hgb_r2: dict[str, float] = {}
            hgb_ic: dict[str, float] = {}
            for band_name in ("L1", "L1+L2..L10"):
                band_cols = DEPTH_BAND_FEATURE_SETS[band_name]
                idx_cols = [col_to_idx[c] for c in band_cols]
                x_tr_b = x_full[train_idx][:, idx_cols]
                x_te_b = x_full[test_idx][:, idx_cols]
                scaler = FoldStandardizer.fit(x_tr_b)
                z_tr = scaler.transform(x_tr_b)
                z_te = scaler.transform(x_te_b)

                hgb = HistGradientBoostingRegressor(
                    max_depth=4,
                    max_iter=100,
                    learning_rate=0.05,
                    min_samples_leaf=min(50, max(5, int(train_idx.size) // 10)),
                    l2_regularization=10.0,
                    early_stopping=False,
                    random_state=random_seed,
                )
                hgb.fit(z_tr, y_tr)
                preds = np.asarray(hgb.predict(z_te), dtype=np.float64)
                sq_err = (y_te - preds) ** 2
                mse = float(np.mean(sq_err))
                oos_r2 = 1.0 - (mse / null_mse) if null_mse > 1e-18 else 0.0
                spearman_ic = _safe_spearman(preds, y_te)
                pearson_ic = _safe_pearson(preds, y_te)

                hgb_sq_err[band_name] = sq_err
                hgb_r2[band_name] = oos_r2
                hgb_ic[band_name] = spearman_ic

                if band_name == "L1":
                    delta_r2_bps = 0.0
                    delta_ic = 0.0
                    hac_mean = 0.0
                    hac_se = 0.0
                    hac_t = 0.0
                    hac_p1 = 0.5
                    hac_p2 = 1.0
                    used_lags = 0 if hac_lags is None else hac_lags
                else:
                    hac_hgb = newey_west_hac(hgb_sq_err["L1"] - sq_err, lags=hac_lags)
                    delta_r2_bps = (oos_r2 - hgb_r2["L1"]) * 1e4
                    delta_ic = spearman_ic - hgb_ic["L1"]
                    hac_mean = hac_hgb.mean
                    hac_se = hac_hgb.se
                    hac_t = hac_hgb.t_stat
                    hac_p1 = hac_hgb.p_one_sided
                    hac_p2 = hac_hgb.p_two_sided
                    used_lags = hac_hgb.lags

                results.append(
                    L2BandEvalResult(
                        band_name=band_name,
                        model_name="hgb",
                        horizon_ms=horizon_ms,
                        latency_ms=latency_ms,
                        n_features=len(band_cols),
                        selected_alpha=None,
                        n_train=int(train_idx.size),
                        n_val=0,
                        n_purged=int(n_purged),
                        n_test=int(test_idx.size),
                        oos_r2=float(oos_r2),
                        oos_r2_bps=float(oos_r2 * 1e4),
                        oos_spearman_ic=float(spearman_ic),
                        oos_pearson_ic=float(pearson_ic),
                        oos_mse=float(mse),
                        oos_null_mse=float(null_mse),
                        delta_r2_vs_l1_bps=float(delta_r2_bps),
                        delta_ic_vs_l1=float(delta_ic),
                        hac_mse_diff_mean=float(hac_mean),
                        hac_mse_diff_se=float(hac_se),
                        hac_t_stat=float(hac_t),
                        hac_p_one_sided=float(hac_p1),
                        hac_p_two_sided=float(hac_p2),
                        hac_lags=int(used_lags),
                    )
                )

    return results, feature_coefs_1000ms, split_description


def _aggregate_telemetry(items: Sequence[L2ReplayTelemetry]) -> dict[str, Any]:
    total_events = int(sum(t.total_atomic_events for t in items))
    total_levels = int(sum(t.total_level_updates for t in items))
    total_applied = int(sum(t.events_applied for t in items))
    total_rejected = int(sum(t.events_rejected for t in items))
    total_cpp_s = float(sum(t.cpp_replay_seconds for t in items))
    total_wall_s = float(sum(t.replay_wall_seconds for t in items))
    speedups = [t.cpp_vs_python_speedup for t in items if t.cpp_vs_python_speedup > 0.0]
    return {
        "days_replayed": len(items),
        "backend": items[0].backend if items else "cpp",
        "total_archive_bytes": int(sum(t.archive_bytes for t in items)),
        "total_atomic_events": total_events,
        "total_level_updates": total_levels,
        "events_applied": total_applied,
        "events_rejected": total_rejected,
        "mean_levels_per_event": float(total_levels / max(total_events, 1)),
        "snapshot_count": int(sum(t.snapshot_count for t in items)),
        "snapshot_resets": int(sum(t.snapshot_resets for t in items)),
        "sequence_gaps": int(sum(t.sequence_gaps for t in items)),
        "backward_timestamps": int(sum(t.backward_timestamps for t in items)),
        "duplicate_sequences": int(sum(t.duplicate_sequences for t in items)),
        "crossed_book_detections": int(sum(t.crossed_book_detections for t in items)),
        "needs_resnapshot_rejections": int(sum(t.needs_resnapshot_rejections for t in items)),
        "bid_depth_median": float(np.median([t.bid_depth_median for t in items])) if items else 0.0,
        "ask_depth_median": float(np.median([t.ask_depth_median for t in items])) if items else 0.0,
        "total_replay_wall_seconds": total_wall_s,
        "total_cpp_replay_seconds": total_cpp_s,
        "cpp_events_per_sec": float(total_events / max(total_cpp_s, 1e-9)),
        "cpp_ns_per_event": float(total_cpp_s * 1e9 / max(total_events, 1)),
        "cpp_levels_per_sec": float(total_levels / max(total_cpp_s, 1e-9)),
        "cpp_ns_per_level": float(total_cpp_s * 1e9 / max(total_levels, 1)),
        "all_parity_passed": all(t.parity_passed for t in items),
        "max_parity_abs_diff": float(max((t.parity_max_abs_diff for t in items), default=0.0)),
        "mean_cpp_vs_python_speedup": float(np.mean(speedups)) if speedups else 0.0,
    }


def _cache_paths(
    processed_root: Path,
    *,
    source_id: str,
    symbol: str,
    session_date: str,
    max_events: int | None,
) -> tuple[Path, Path]:
    suffix = "full" if max_events is None else f"max{max_events}"
    stem = f"{source_id}_{symbol}_{session_date}_{suffix}"
    return processed_root / f"{stem}_features.parquet", processed_root / f"{stem}_telemetry.json"


def _cache_signature(
    archive_sha256: str,
    *,
    source_id: str,
    horizons_ms: Sequence[int],
    latency_ms: int,
    grid_ms: int,
    max_quote_age_ms: int,
    norm_window_seconds: int,
    price_scale: int,
    size_scale: int,
    max_sequence_step: int,
    max_events: int | None,
) -> str:
    payload = json.dumps(
        {
            "v": _CACHE_SCHEMA_VERSIONS[source_id],
            "sha256": archive_sha256,
            "horizons_ms": sorted(int(h) for h in horizons_ms),
            "latency_ms": int(latency_ms),
            "grid_ms": int(grid_ms),
            "max_quote_age_ms": int(max_quote_age_ms),
            "norm_window_seconds": int(norm_window_seconds),
            "price_scale": int(price_scale),
            "size_scale": int(size_scale),
            "max_sequence_step": int(max_sequence_step),
            "max_events": max_events,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_real_l2_study(
    config: L2StudyConfig | None = None,
    *,
    raw_root: Path | str = "data/raw",
    processed_root: Path | str | None = "data/processed/l2",
    download_missing: bool = True,
    recompute: bool = False,
    require_cpp: bool = True,
) -> L2MultiLevelStudyResult:
    """Download/verify real L2 archives, replay through C++17 `CppOrderBook`, and run purged OOS evaluation."""
    cfg = config or L2StudyConfig()
    raw_dir = Path(raw_root)
    proc_dir = Path(processed_root) if processed_root is not None else None
    if proc_dir is not None:
        proc_dir.mkdir(parents=True, exist_ok=True)

    by_symbol: dict[str, L2SymbolStudyResult] = {}
    all_telemetry: list[L2ReplayTelemetry] = []

    for symbol in cfg.symbols:
        day_frames: list[pl.DataFrame] = []
        day_telemetry: list[L2ReplayTelemetry] = []

        for session_date in cfg.session_dates:
            if cfg.source_id == "bybit":
                archive_path = bybit_orderbook_archive_path(
                    raw_dir, symbol, session_date, depth=cfg.bybit_depth
                )
                if not archive_path.is_file():
                    if not download_missing:
                        raise FileNotFoundError(f"Missing cached L2 archive: {archive_path}")
                    download_bybit_orderbook_archive(
                        symbol,
                        session_date,
                        raw_root=raw_dir,
                        market=cfg.bybit_market,
                        depth=cfg.bybit_depth,
                    )
                archive_key = archive_path.relative_to(raw_dir).as_posix()
            elif cfg.source_id == "tardis":
                archive_path = tardis_incremental_book_path(
                    raw_dir, cfg.tardis_exchange, symbol, session_date
                )
                if not archive_path.is_file():
                    if not download_missing:
                        raise FileNotFoundError(f"Missing cached L2 archive: {archive_path}")
                    download_tardis_incremental_book_archive(
                        cfg.tardis_exchange,
                        symbol,
                        session_date,
                        raw_root=raw_dir,
                    )
                archive_key = archive_path.relative_to(raw_dir).as_posix()
            else:
                raise ValueError(f"Unsupported source_id {cfg.source_id!r}; expected 'bybit' or 'tardis'")

            archive_sha = sha256_file(archive_path)
            sig = _cache_signature(
                archive_sha,
                source_id=cfg.source_id,
                horizons_ms=cfg.horizons_ms,
                latency_ms=cfg.latency_ms,
                grid_ms=cfg.grid_ms,
                max_quote_age_ms=cfg.max_quote_age_ms,
                norm_window_seconds=cfg.norm_window_seconds,
                price_scale=cfg.price_scale,
                size_scale=cfg.size_scale,
                max_sequence_step=cfg.max_sequence_step,
                max_events=cfg.max_events_per_archive,
            )

            loaded_from_cache = False
            if proc_dir is not None and not recompute:
                feat_path, meta_path = _cache_paths(
                    proc_dir,
                    source_id=cfg.source_id,
                    symbol=symbol,
                    session_date=session_date,
                    max_events=cfg.max_events_per_archive,
                )
                if feat_path.is_file() and meta_path.is_file():
                    cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if cached_meta.get("cache_signature") == sig:
                        frame = pl.read_parquet(feat_path)
                        tele = L2ReplayTelemetry(**cached_meta["telemetry"])
                        day_frames.append(frame)
                        day_telemetry.append(tele)
                        all_telemetry.append(tele)
                        loaded_from_cache = True

            if not loaded_from_cache:
                replay_out = replay_l2_archive(
                    archive_path,
                    source_id=cfg.source_id,
                    symbol=symbol,
                    session_date=session_date,
                    archive_key=archive_key,
                    horizons_ms=cfg.horizons_ms,
                    latency_ms=cfg.latency_ms,
                    grid_ms=cfg.grid_ms,
                    max_quote_age_ms=cfg.max_quote_age_ms,
                    norm_window_seconds=cfg.norm_window_seconds,
                    price_scale=cfg.price_scale,
                    size_scale=cfg.size_scale,
                    max_sequence_step=cfg.max_sequence_step,
                    parity_sample_events=cfg.parity_sample_events,
                    chunk_events=cfg.chunk_events,
                    max_events=cfg.max_events_per_archive,
                    require_cpp=require_cpp,
                )
                day_frames.append(replay_out.features_df)
                day_telemetry.append(replay_out.telemetry)
                all_telemetry.append(replay_out.telemetry)

                if proc_dir is not None:
                    feat_path, meta_path = _cache_paths(
                        proc_dir,
                        source_id=cfg.source_id,
                        symbol=symbol,
                        session_date=session_date,
                        max_events=cfg.max_events_per_archive,
                    )
                    replay_out.features_df.write_parquet(feat_path)
                    meta_payload = _sanitize_json(
                        {
                            "cache_signature": sig,
                            "telemetry": asdict(replay_out.telemetry),
                        }
                    )
                    meta_path.write_text(json.dumps(meta_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        panel = pl.concat(day_frames, how="vertical")
        eval_results, coefs_1000ms, split_desc = evaluate_l2_feature_panel(
            panel,
            horizons_ms=cfg.horizons_ms,
            latency_ms=cfg.latency_ms,
            grid_ms=cfg.grid_ms,
            ridge_alphas=cfg.ridge_alphas,
            include_hgb=cfg.include_hgb,
            train_fraction=cfg.train_fraction,
            purge_ms=cfg.purge_ms,
            embargo_ms=cfg.embargo_ms,
            random_seed=cfg.random_seed,
        )

        by_symbol[symbol] = L2SymbolStudyResult(
            symbol=symbol,
            source_id=cfg.source_id,
            session_dates=tuple(cfg.session_dates),
            split_description=split_desc,
            telemetry_by_day=tuple(day_telemetry),
            aggregate_telemetry=_aggregate_telemetry(day_telemetry),
            grid_rows_total=int(panel.height),
            grid_rows_valid=int(panel["valid"].sum()),
            horizon_results=tuple(eval_results),
            feature_coefficients_1000ms=coefs_1000ms,
        )

    # Pooled summary across all symbols and horizons.
    pooled_by_horizon: dict[str, dict[str, Any]] = {}
    for horizon_ms in sorted({int(h) for h in cfg.horizons_ms}):
        band_summary: dict[str, dict[str, float]] = {}
        for band_name in _DEPTH_BAND_ORDER:
            matched = [
                r
                for sym_res in by_symbol.values()
                for r in sym_res.horizon_results
                if r.model_name == "ridge" and r.horizon_ms == horizon_ms and r.band_name == band_name
            ]
            if matched:
                band_summary[band_name] = {
                    "mean_oos_r2_bps": float(np.mean([r.oos_r2_bps for r in matched])),
                    "mean_oos_spearman_ic": float(np.mean([r.oos_spearman_ic for r in matched])),
                    "mean_delta_r2_vs_l1_bps": float(np.mean([r.delta_r2_vs_l1_bps for r in matched])),
                    "mean_delta_ic_vs_l1": float(np.mean([r.delta_ic_vs_l1 for r in matched])),
                    "mean_hac_t_stat": float(np.mean([r.hac_t_stat for r in matched])),
                }
        pooled_by_horizon[str(horizon_ms)] = band_summary

    archive_manifest = [
        {
            "archive_key": t.archive_key,
            "symbol": t.symbol,
            "session_date": t.session_date,
            "bytes": t.archive_bytes,
            "sha256": t.archive_sha256,
        }
        for t in sorted(all_telemetry, key=lambda item: item.archive_key)
    ]
    manifest_sha = hashlib.sha256(
        json.dumps(archive_manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()

    pooled_summary: dict[str, Any] = {
        "archive_count": len(all_telemetry),
        "archive_manifest_sha256": manifest_sha,
        "archives": archive_manifest,
        "telemetry": _aggregate_telemetry(all_telemetry),
        "ridge_by_horizon_ms": pooled_by_horizon,
    }

    study_result = L2MultiLevelStudyResult(
        source_id=cfg.source_id,
        symbols=tuple(cfg.symbols),
        session_dates=tuple(cfg.session_dates),
        horizons_ms=tuple(sorted({int(h) for h in cfg.horizons_ms})),
        latency_ms=int(cfg.latency_ms),
        grid_ms=int(cfg.grid_ms),
        by_symbol=by_symbol,
        pooled_summary=pooled_summary,
    )

    if proc_dir is not None:
        summary_path = proc_dir / "l2_study_summary.json"
        summary_path.write_text(
            json.dumps(study_result.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return study_result
