from __future__ import annotations

import csv
import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lob_forge.cpp_book import (
    EVENT_HEADER_DTYPE,
    EVENT_METRICS_DTYPE,
    LEVEL_TICKS_DTYPE,
    CppOrderBook,
    benchmark_l2_replay,
    find_library_path,
    generate_synthetic_l2_stream,
    is_cpp_available,
)
from lob_forge.data_sources import NormalizedL2Row
from lob_forge.l2_replay import (
    INT64_MAX,
    AtomicOrderBookReplayer,
    L2ErrorCode,
    L2EventType,
    L2Side,
    iter_l2_events,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_CSV = REPO_ROOT / "examples" / "fixtures" / "l2_replay_fixture.csv"


def _make_book(
    backend: str,
    *,
    price_scale: int = 100_000_000,
    size_scale: int = 100_000_000,
    max_sequence_step: int = 1,
    ofi_levels: int = 5,
) -> CppOrderBook:
    if backend == "cpp":
        book = CppOrderBook(
            price_scale=price_scale,
            size_scale=size_scale,
            max_sequence_step=max_sequence_step,
            ofi_levels=ofi_levels,
            allow_fallback=False,
        )
        assert book.backend == "cpp"
        return book
    book = CppOrderBook(
        price_scale=price_scale,
        size_scale=size_scale,
        max_sequence_step=max_sequence_step,
        ofi_levels=ofi_levels,
        library_path=REPO_ROOT / "cpp" / "nonexistent_library_for_fallback_test.so",
        allow_fallback=True,
    )
    assert book.backend == "python"
    return book


def test_cpp_shared_library_is_built_and_loadable() -> None:
    assert is_cpp_available(), "Run `bash scripts/build_cpp_l2_replay.sh` before running tests."
    lib_path = find_library_path()
    assert lib_path is not None and lib_path.is_file()
    with CppOrderBook(allow_fallback=False) as book:
        assert book.backend == "cpp"
        assert book.library_path == lib_path


def test_fallback_behavior_when_library_missing() -> None:
    missing = REPO_ROOT / "cpp" / "does_not_exist.dylib"
    with CppOrderBook(library_path=missing, allow_fallback=True) as book:
        assert book.backend == "python"
        m = book.apply_event_doubles(
            event_type=L2EventType.SNAPSHOT,
            exchange_timestamp=1000,
            sequence=1,
            levels=[(L2Side.BID, 100.0, 1.0), (L2Side.ASK, 100.5, 2.0)],
        )
        assert m.ok
        assert m.mid == pytest.approx(100.25)

    with pytest.raises(RuntimeError, match="not found"):
        CppOrderBook(library_path=missing, allow_fallback=False)


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValueError, match="config|price_scale"):
        CppOrderBook(price_scale=0, allow_fallback=False)
    with pytest.raises(ValueError, match="config|size_scale"):
        CppOrderBook(size_scale=-1, allow_fallback=False)
    with pytest.raises(ValueError, match="config|max_sequence_step"):
        CppOrderBook(max_sequence_step=0, allow_fallback=False)
    with pytest.raises(ValueError, match="config|ofi_levels"):
        CppOrderBook(ofi_levels=0, allow_fallback=False)


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_integer_tick_precision_no_float_truncation_or_drift(backend: str) -> None:
    with _make_book(backend, price_scale=100_000_000, size_scale=100_000_000) as book:
        # Sub-pip levels beyond 6 decimal places MUST stay distinct (old std::to_string truncated at 6 decimals!).
        m0 = book.apply_event_doubles(
            event_type=L2EventType.SNAPSHOT,
            exchange_timestamp=1000,
            sequence=1,
            levels=[
                (L2Side.BID, 100.00000001, 1.25),
                (L2Side.BID, 100.00000002, 2.50),
                (L2Side.ASK, 100.00000005, 3.00),
            ],
        )
        assert m0.ok
        assert m0.bid_levels == 2
        assert m0.best_bid_ticks == 10_000_000_002
        assert m0.best_ask_ticks == 10_000_000_005
        assert m0.spread_ticks == 3

        # Duplicate sub-pip price within one event MUST be caught even at 8th decimal place.
        m_dup = book.apply_event_doubles(
            event_type=L2EventType.DELTA,
            exchange_timestamp=1010,
            sequence=2,
            levels=[
                (L2Side.BID, 100.00000002, 4.0),
                (L2Side.BID, 100.00000002, 5.0),
            ],
        )
        assert m_dup.error_code == L2ErrorCode.DUPLICATE_LEVEL_IN_EVENT
        assert m_dup.needs_resnapshot
        assert not m_dup.initialized
        # Committed book state untouched!
        assert m_dup.best_bid_size == pytest.approx(2.50)


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_staged_event_api_commit_abort_and_error_fail_closed(backend: str) -> None:
    with _make_book(backend, price_scale=100, size_scale=1000, ofi_levels=3) as book:
        assert book.begin_event(event_type=L2EventType.SNAPSHOT, exchange_timestamp=1000, sequence=1) == L2ErrorCode.OK
        assert book.add_level(L2Side.BID, 100.00, 1.5) == L2ErrorCode.OK
        assert book.add_level(L2Side.ASK, 100.50, 2.5) == L2ErrorCode.OK
        m0 = book.commit_event()
        assert m0.ok
        assert m0.mid == pytest.approx(100.25)

        # Aborted event leaves book untouched and still initialized.
        book.begin_event(event_type=L2EventType.DELTA, exchange_timestamp=1010, sequence=2)
        book.add_level(L2Side.BID, 100.25, 10.0)
        book.abort_event()
        assert book.metrics().best_bid == pytest.approx(100.00)
        assert book.metrics().initialized

        # Invalid level during staging fails closed on commit without mutating committed book.
        book.begin_event(event_type=L2EventType.DELTA, exchange_timestamp=1010, sequence=2)
        assert book.add_level(L2Side.BID, 100.10, 2.0) == L2ErrorCode.OK
        assert book.add_level(L2Side.BID, -5.0, 1.0) == L2ErrorCode.INVALID_PRICE
        m_err = book.commit_event()
        assert m_err.error_code == L2ErrorCode.INVALID_PRICE
        assert m_err.needs_resnapshot
        assert not m_err.initialized
        assert m_err.best_bid == pytest.approx(100.00)


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_fail_closed_sequence_gap_duplicate_crossed_and_recovery(backend: str) -> None:
    with _make_book(backend, price_scale=100, size_scale=100, ofi_levels=5) as book:
        # 1. Delta before initial snapshot fails closed.
        m_pre = book.apply_event_doubles(
            event_type=L2EventType.DELTA,
            exchange_timestamp=1000,
            sequence=1,
            levels=[(L2Side.BID, 100.0, 1.0)],
        )
        assert m_pre.error_code == L2ErrorCode.NEEDS_RESNAPSHOT
        assert m_pre.bid_levels == 0

        # 2. Initial valid snapshot.
        m0 = book.apply_event_doubles(
            event_type=L2EventType.SNAPSHOT,
            exchange_timestamp=1000,
            local_timestamp=1001,
            sequence=10,
            update_id=10,
            levels=[
                (L2Side.BID, 100.00, 2.0),
                (L2Side.BID, 99.50, 4.0),
                (L2Side.ASK, 100.50, 3.0),
                (L2Side.ASK, 101.00, 5.0),
            ],
        )
        assert m0.ok and m0.segment == 0

        # 3. Sequence gap (10 -> 15): MUST NOT mutate committed book or advance sequence!
        m_gap = book.apply_event_doubles(
            event_type=L2EventType.DELTA,
            exchange_timestamp=1010,
            local_timestamp=1011,
            sequence=15,
            update_id=15,
            levels=[(L2Side.BID, 100.25, 9.0)],
        )
        assert m_gap.error_code == L2ErrorCode.SEQUENCE_GAP
        assert m_gap.needs_resnapshot
        assert not m_gap.initialized
        assert m_gap.best_bid == pytest.approx(100.00)
        assert m_gap.bid_levels == 2

        # 4. Subsequent delta with sequence 11 MUST ALSO be rejected until resnapshot!
        m_post = book.apply_event_doubles(
            event_type=L2EventType.DELTA,
            exchange_timestamp=1015,
            local_timestamp=1016,
            sequence=11,
            update_id=11,
            levels=[(L2Side.BID, 100.10, 1.0)],
        )
        assert m_post.error_code == L2ErrorCode.NEEDS_RESNAPSHOT
        assert m_post.best_bid == pytest.approx(100.00)

        # 5. Fresh snapshot recovers book & increments segment.
        m_rec = book.apply_event_doubles(
            event_type=L2EventType.SNAPSHOT,
            exchange_timestamp=1020,
            local_timestamp=1021,
            sequence=20,
            update_id=20,
            levels=[
                (L2Side.BID, 101.00, 1.0),
                (L2Side.ASK, 101.50, 2.0),
            ],
        )
        assert m_rec.ok and m_rec.segment == 1 and not m_rec.needs_resnapshot
        assert m_rec.multi_level_ofi == pytest.approx(0.0)

        # 6. Duplicate sequence (20) rejected without mutating book.
        m_dup_seq = book.apply_event_doubles(
            event_type=L2EventType.DELTA,
            exchange_timestamp=1025,
            local_timestamp=1026,
            sequence=20,
            update_id=20,
            levels=[(L2Side.BID, 101.20, 3.0)],
        )
        assert m_dup_seq.error_code == L2ErrorCode.DUPLICATE_SEQUENCE
        assert m_dup_seq.best_bid == pytest.approx(101.00)

        # 7. Resnapshot, then multi-level crossed delta must roll back completely!
        assert book.apply_event_doubles(
            event_type=L2EventType.SNAPSHOT,
            exchange_timestamp=1030,
            local_timestamp=1031,
            sequence=30,
            update_id=30,
            levels=[(L2Side.BID, 101.00, 1.0), (L2Side.ASK, 101.50, 2.0)],
        ).ok

        m_cross = book.apply_event_doubles(
            event_type=L2EventType.DELTA,
            exchange_timestamp=1035,
            local_timestamp=1036,
            sequence=31,
            update_id=31,
            levels=[
                (L2Side.BID, 100.00, 7.0),  # valid level
                (L2Side.ASK, 102.00, 8.0),  # valid level
                (L2Side.BID, 101.50, 1.0),  # crosses ask 101.50!
            ],
        )
        assert m_cross.error_code == L2ErrorCode.CROSSED_BOOK
        assert m_cross.bid_levels == 1
        assert m_cross.ask_levels == 1
        assert m_cross.best_bid == pytest.approx(101.00)
        assert m_cross.best_ask == pytest.approx(101.50)

        # 8. A crossed snapshot is rejected and leaves the previous book in place.
        m_cross_snap = book.apply_event_doubles(
            event_type=L2EventType.SNAPSHOT,
            exchange_timestamp=1040,
            sequence=40,
            update_id=40,
            levels=[(L2Side.BID, 101.00, 1.0), (L2Side.ASK, 100.00, 1.0)],
        )
        assert m_cross_snap.error_code == L2ErrorCode.CROSSED_BOOK
        assert m_cross_snap.best_ask == pytest.approx(101.50)


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_validation_rejects_bad_timestamps_sizes_and_large_duplicates(backend: str) -> None:
    with _make_book(backend, price_scale=100, size_scale=100) as book:
        assert book.apply_event_doubles(
            event_type=L2EventType.SNAPSHOT,
            exchange_timestamp=2000,
            local_timestamp=2005,
            sequence=1,
            levels=[(L2Side.BID, 50.0, 1.0), (L2Side.ASK, 51.0, 1.0)],
        ).ok

        # Backward exchange_timestamp.
        assert (
            book.apply_event_doubles(
                event_type=L2EventType.SNAPSHOT,
                exchange_timestamp=1999,
                local_timestamp=2006,
                sequence=2,
                levels=[(L2Side.BID, 50.0, 1.0)],
            ).error_code
            == L2ErrorCode.BACKWARD_TIMESTAMP
        )

        # Backward local_timestamp.
        assert (
            book.apply_event_doubles(
                event_type=L2EventType.SNAPSHOT,
                exchange_timestamp=2001,
                local_timestamp=2004,
                sequence=2,
                levels=[(L2Side.BID, 50.0, 1.0)],
            ).error_code
            == L2ErrorCode.BACKWARD_LOCAL_TIMESTAMP
        )

        # Positive size that underflows to 0 ticks at size_scale=100 must be rejected (not silently deleted).
        assert (
            book.apply_event_doubles(
                event_type=L2EventType.SNAPSHOT,
                exchange_timestamp=2002,
                local_timestamp=2006,
                sequence=2,
                levels=[(L2Side.BID, 50.0, 1e-6)],
            ).error_code
            == L2ErrorCode.INVALID_SIZE
        )

        # NaN / negative prices & sizes.
        assert (
            book.apply_event_doubles(
                event_type=L2EventType.SNAPSHOT,
                exchange_timestamp=2002,
                local_timestamp=2006,
                sequence=2,
                levels=[(L2Side.BID, math.nan, 1.0)],
            ).error_code
            == L2ErrorCode.INVALID_PRICE
        )
        assert (
            book.apply_event_doubles(
                event_type=L2EventType.SNAPSHOT,
                exchange_timestamp=2002,
                local_timestamp=2006,
                sequence=2,
                levels=[(L2Side.BID, 50.0, -0.1)],
            ).error_code
            == L2ErrorCode.INVALID_SIZE
        )

        # Large snapshot (>16 levels) with duplicate (side, price) triggers sort-based duplicate detection.
        large_levels = [(L2Side.BID, 50.0 - i * 0.1, 1.0) for i in range(20)]
        large_levels.append((L2Side.BID, 49.5, 2.0))  # duplicate of i=5!
        assert (
            book.apply_event_doubles(
                event_type=L2EventType.SNAPSHOT,
                exchange_timestamp=2003,
                local_timestamp=2007,
                sequence=3,
                levels=large_levels,
            ).error_code
            == L2ErrorCode.DUPLICATE_LEVEL_IN_EVENT
        )


def test_fixture_csv_parity_across_python_cpp_library_and_cli() -> None:
    rows: list[NormalizedL2Row] = []
    with FIXTURE_CSV.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                NormalizedL2Row(
                    event_type=raw["event_type"],
                    exchange_timestamp=int(raw["exchange_timestamp"]),
                    local_timestamp=int(raw["local_timestamp"]) if raw["local_timestamp"] else None,
                    side=raw["side"],
                    price=float(raw["price"]),
                    size=float(raw["size"]),
                    sequence=int(raw["sequence"]) if raw["sequence"] else None,
                    update_id=int(raw["update_id"]) if raw["update_id"] else None,
                    venue=raw["venue"],
                    symbol=raw["symbol"],
                )
            )

    py_book = AtomicOrderBookReplayer()
    with CppOrderBook(allow_fallback=False) as cpp_book:
        for idx, event in enumerate(iter_l2_events(rows), start=1):
            if idx < 5:
                py_snap, py_m = py_book.apply_event_with_metrics(event)
                cpp_snap, cpp_m = cpp_book.apply_event(event)
                assert py_snap == cpp_snap
                assert py_m.error_code == cpp_m.error_code == L2ErrorCode.OK
                assert py_m.spread_ticks == cpp_m.spread_ticks
                assert py_m.multi_level_ofi == pytest.approx(cpp_m.multi_level_ofi, abs=1e-12)
                if math.isnan(py_m.mid):
                    assert math.isnan(cpp_m.mid)
                else:
                    assert py_m.mid == pytest.approx(cpp_m.mid, abs=1e-12)
                    assert py_m.microprice == pytest.approx(cpp_m.microprice, abs=1e-12)
            else:
                # Event 5 has sequence gap (4 -> 7): both engines MUST reject and keep book intact.
                with pytest.raises(ValueError, match="sequence gap"):
                    py_book.apply_event(event)
                with pytest.raises(ValueError, match="sequence gap"):
                    cpp_book.apply_event(event)
                assert py_book.snapshot() == cpp_book.snapshot()
                assert py_book.last_sequence == 4
                assert cpp_book.metrics().best_bid == pytest.approx(100.1)
                assert cpp_book.metrics().best_ask == pytest.approx(100.6)
                assert cpp_book.metrics().needs_resnapshot

    # Verify CLI binary matches exact fail-closed behavior on fixture CSV + --benchmark mode.
    cli_bin = REPO_ROOT / "build" / "l2_replay"
    if not cli_bin.is_file():
        subprocess.run(["bash", str(REPO_ROOT / "scripts" / "build_cpp_l2_replay.sh")], check=True)
    proc = subprocess.run([str(cli_bin), str(FIXTURE_CSV)], capture_output=True, text=True, check=True)
    lines = [line for line in proc.stdout.strip().splitlines() if line]
    assert len(lines) == 6  # header + 5 atomic events
    last_cols = lines[-1].split(",")
    assert last_cols[3] == str(int(L2ErrorCode.SEQUENCE_GAP))
    assert last_cols[6] == "1"  # needs_resnapshot
    assert float(last_cols[9]) == pytest.approx(100.1)
    assert float(last_cols[10]) == pytest.approx(100.6)

    bench_proc = subprocess.run([str(cli_bin), "--benchmark", "5000"], capture_output=True, text=True, check=True)
    bench_json = json.loads(bench_proc.stdout)
    assert bench_json["num_events"] == 5000
    assert bench_json["events_applied"] == 5000
    assert bench_json["events_rejected"] == 0
    assert bench_json["events_per_sec"] > 100_000


def test_stream_stop_on_error_and_benchmark_exact_parity() -> None:
    stream = generate_synthetic_l2_stream(num_events=1_000, depth=10, seed=7, inject_faults=True)
    with CppOrderBook(
        price_scale=stream.price_scale,
        size_scale=stream.size_scale,
        allow_fallback=False,
    ) as book:
        processed, out = book.apply_stream_ticks_array(
            stream.headers,
            stream.offsets,
            stream.levels,
            stop_on_error=True,
        )
        # First injected gap is at 25% = index 250 -> processed 251 events and stopped!
        assert processed == 251
        assert int(out[250]["error_code"]) == int(L2ErrorCode.SEQUENCE_GAP)
        assert int(out[250]["needs_resnapshot"]) == 1

    res = benchmark_l2_replay(num_events=10_000, depth=20, seed=42, inject_faults=True, include_depth_scaling=False)
    assert res.cpp_available
    assert res.parity_verified
    assert res.mismatches == 0
    assert res.max_abs_diff == 0.0
    assert res.events_rejected == 7
    assert res.events_applied == 9_993
    assert res.speedup_batch_vs_python is not None and res.speedup_batch_vs_python > 5.0
    # Ensure portable JSON serialization contains zero workstation paths.
    serialized = json.dumps(res.to_dict())
    assert "/Users/" not in serialized
    assert "/home/" not in serialized


@pytest.mark.parametrize("bad_level, expected", [((7, 100, 1), "INVALID_SIDE"), ((0, 0, 1), "INVALID_PRICE"), ((1, 105, -1), "INVALID_SIZE")])
@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_invalid_level_outranks_duplicate_level_on_both_engines(
    backend: str, bad_level: tuple[int, int, int], expected: str
) -> None:
    """One message with a duplicate level and, later, an invalid level must report the same code everywhere."""
    with _make_book(backend, price_scale=100, size_scale=100) as book:
        metrics = book.apply_event_ticks(
            event_type=L2EventType.SNAPSHOT,
            exchange_timestamp=1,
            sequence=1,
            levels=[(0, 100, 1), (0, 100, 2), bad_level],
        )
    assert L2ErrorCode(metrics.error_code).name == expected


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_staged_ticks_reject_values_beyond_tick_range_immediately(backend: str) -> None:
    from lob_forge.l2_replay import MAX_TICK_VALUE

    with _make_book(backend) as book:
        book.begin_event(event_type=L2EventType.SNAPSHOT, exchange_timestamp=1, sequence=1)
        assert book.add_level_ticks(L2Side.BID, MAX_TICK_VALUE, 1) == L2ErrorCode.INVALID_PRICE
        assert book.add_level_ticks(L2Side.BID, 100, MAX_TICK_VALUE) == L2ErrorCode.INVALID_SIZE


def test_cpp_cli_rejects_mixed_instruments(tmp_path: Path) -> None:
    path = tmp_path / "mixed.csv"
    path.write_text(
        "event_type,exchange_timestamp,local_timestamp,side,price,size,sequence,update_id,venue,symbol\n"
        "snapshot,1,2,bid,100,1,1,1,bybit,BTCUSDT\n"
        "snapshot,1,2,ask,101,1,1,1,bybit,BTCUSDT\n"
        "delta,2,3,bid,50,9,2,2,bybit,ETHUSDT\n"
    )
    proc = subprocess.run([str(REPO_ROOT / "build" / "l2_replay"), str(path)], capture_output=True, text=True)
    assert proc.returncode != 0
    assert "mixed venue/symbol" in proc.stderr


def test_cpp_cli_prints_prices_without_merging_adjacent_ticks(tmp_path: Path) -> None:
    path = tmp_path / "fine_ticks.csv"
    path.write_text(
        "event_type,exchange_timestamp,local_timestamp,side,price,size,sequence,update_id,venue,symbol\n"
        "snapshot,1,2,bid,65432.12345678,1,1,1,bybit,BTCUSDT\n"
        "snapshot,1,2,ask,65432.12345679,1,1,1,bybit,BTCUSDT\n"
    )
    proc = subprocess.run([str(REPO_ROOT / "build" / "l2_replay"), str(path)], capture_output=True, text=True)
    cells = proc.stdout.strip().splitlines()[-1].split(",")
    assert cells[9:11] == ["65432.12345678", "65432.12345679"]


def _csr(
    events: list[tuple[int, int, list[tuple[int, int, int]]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR arrays from `(event_type, sequence, levels)` tuples."""
    headers = np.zeros(len(events), dtype=EVENT_HEADER_DTYPE)
    headers["event_type"] = [event[0] for event in events]
    headers["exchange_timestamp"] = range(len(events))
    headers["local_timestamp"] = -1
    headers["sequence"] = headers["update_id"] = [event[1] for event in events]
    offsets = np.cumsum([0] + [len(event[2]) for event in events]).astype(np.uintp)
    levels = np.zeros(int(offsets[-1]), dtype=LEVEL_TICKS_DTYPE)
    rows = [level for event in events for level in event[2]]
    for column, name in enumerate(("side", "price_ticks", "size_ticks")):
        levels[name] = [row[column] for row in rows]
    return headers, offsets, levels


@pytest.mark.parametrize("best_first", [True, False])
def test_random_multi_level_events_match_python_bit_for_bit(best_first: bool) -> None:
    """Events around the 16-level limit, on shallow and deep books, with deletes, crosses, duplicates and gaps."""
    rng = random.Random(20240325)
    seen_errors: set[int] = set()
    for width in (40, 400, 2000):
        events: list[tuple[int, int, list[tuple[int, int, int]]]] = []
        sequence = INT64_MAX - 400
        for index in range(150):
            snapshot = index % 10 == 0
            count = width if snapshot else rng.choice([1, 16, 17, 40])
            nearest = -3 if not snapshot and rng.random() < 0.1 else 1
            drawn: dict[tuple[int, int], int] = {}
            for _ in range(count):
                side = rng.randint(0, 1)
                depth = rng.randint(nearest, width)
                size = 0 if rng.random() < 0.3 else rng.randint(1, 10**17)
                drawn[(side, 10_000 - depth if side == 0 else 10_000 + depth)] = size
            levels = [(side, price, size) for (side, price), size in drawn.items()]
            if best_first:
                levels.sort(key=lambda level: (level[0], -level[1] if level[0] == 0 else level[1]))
            if rng.random() < 0.02:
                levels.append(levels[-1])
            sequence += 3 if rng.random() < 0.02 else 1
            events.append((0 if snapshot else 1, sequence, levels))
        headers, offsets, levels_arr = _csr(events)
        with _make_book("cpp", ofi_levels=10) as cpp, _make_book("python", ofi_levels=10) as python:
            _, cpp_metrics = cpp.apply_stream_ticks_array(headers, offsets, levels_arr)
            _, python_metrics = python.apply_stream_ticks_array(headers, offsets, levels_arr)
            for name in EVENT_METRICS_DTYPE.names or ():
                np.testing.assert_array_equal(cpp_metrics[name], python_metrics[name], err_msg=name)
            assert cpp.snapshot(depth=5_000) == python.snapshot(depth=5_000)
        seen_errors.update(int(code) for code in cpp_metrics["error_code"])
    assert {
        int(L2ErrorCode.OK),
        int(L2ErrorCode.CROSSED_BOOK),
        int(L2ErrorCode.DUPLICATE_LEVEL_IN_EVENT),
        int(L2ErrorCode.SEQUENCE_GAP),
    } <= seen_errors


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_malformed_stream_offsets_reject_the_event(backend: str) -> None:
    headers, offsets, levels = _csr([(0, 1, [(0, 100, 5), (1, 101, 5)]), (1, 2, [(0, 99, 5)]), (0, 3, [(1, 102, 5)])])
    offsets[2] = 2**63
    with _make_book(backend) as book:
        processed, metrics = book.apply_stream_ticks_array(headers, offsets, levels)
        assert processed == 3
        assert metrics["error_code"].tolist() == [L2ErrorCode.OK, L2ErrorCode.EMPTY_EVENT, L2ErrorCode.EMPTY_EVENT]
        assert book.metrics().best_bid_ticks == 100

        read_only = np.zeros(3, dtype=EVENT_METRICS_DTYPE)
        read_only.flags.writeable = False
        with pytest.raises(ValueError, match="writeable"):
            book.apply_stream_ticks_array(headers, offsets, levels, out=read_only)


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_integers_beyond_c_field_width_are_rejected_not_wrapped(backend: str) -> None:
    valid = {"event_type": 0, "exchange_timestamp": 1, "sequence": 1, "levels": [(0, 100, 5)]}
    cases = [
        ({"event_type": 256}, L2ErrorCode.INVALID_EVENT_TYPE),
        ({"exchange_timestamp": 2**64 + 1}, L2ErrorCode.INVALID_TIMESTAMP),
        ({"sequence": 2**64 + 1}, L2ErrorCode.MISSING_SEQUENCE),
        ({"levels": [(256, 100, 5)]}, L2ErrorCode.INVALID_SIDE),
        ({"levels": [(0, 2**64 + 100, 5)]}, L2ErrorCode.INVALID_PRICE),
        ({"levels": [(0, 100, 2**64 + 5)]}, L2ErrorCode.INVALID_SIZE),
    ]
    with _make_book(backend) as book:
        assert book.apply_event_ticks(**valid).ok
        for change, expected in cases:
            assert book.apply_event_ticks(**{**valid, **change}).error_code == expected
        book.begin_event(event_type=0, exchange_timestamp=1, sequence=1)
        assert book.add_level_ticks(256, 100, 5) == L2ErrorCode.INVALID_SIDE


@pytest.mark.parametrize(
    "bad_rows, message",
    [
        ([{"symbol": "ETHUSDT"}], "mixed venue/symbol"),
        ([{"venue": None}], "requires venue and symbol"),
        ([{}, {"exchange_timestamp": 9}], "inconsistent message identity"),
        ([{"sequence": -1}], "sequence must be a non-negative integer"),
        ([{"price": 0.0}], "price must be finite and positive"),
        ([{"exchange_timestamp": 0}], "exchange_timestamp moved backward"),
        ([{"sequence": 1, "update_id": 1}], "duplicate update"),
        ([{"side": "ask"}], "crossed book"),
    ],
)
def test_invalid_rows_fail_closed_on_both_engines(bad_rows: list[dict[str, object]], message: str) -> None:
    def row(**changes: object) -> NormalizedL2Row:
        fields: dict[str, object] = {
            "event_type": "delta", "exchange_timestamp": 2, "side": "bid", "price": 99.0, "size": 1.0,
            "sequence": 2, "update_id": 2, "venue": "bybit", "symbol": "BTCUSDT",
        }  # fmt: skip
        return NormalizedL2Row(**{**fields, **changes})  # type: ignore[arg-type]

    snapshot = [row(event_type="snapshot", exchange_timestamp=1, sequence=1, update_id=1)]
    python = AtomicOrderBookReplayer()
    with CppOrderBook(allow_fallback=False) as cpp:
        for book in (python, cpp):
            book.apply_event(snapshot)
            with pytest.raises(ValueError, match=message):
                book.apply_event([row(**changes) for changes in bad_rows])
            # A later valid delta must wait for a new snapshot.
            with pytest.raises(ValueError, match="resnapshot"):
                book.apply_event([row()])
        assert repr(cpp.metrics()) == repr(python.metrics())
        assert cpp.events_rejected == python.events_rejected == 2


def test_library_path_may_be_a_bare_file_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = find_library_path()
    assert source is not None
    shutil.copy(source, tmp_path / "engine_copy.so")
    monkeypatch.chdir(tmp_path)
    with CppOrderBook(library_path="engine_copy.so", allow_fallback=False) as book:
        assert book.backend == "cpp"
