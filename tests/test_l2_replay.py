from __future__ import annotations

import math

import pytest

from lob_forge.data_sources import NormalizedL2Row
from lob_forge.l2_replay import (
    AtomicOrderBookReplayer,
    L2ErrorCode,
    L2EventType,
    L2Side,
    OrderBookReplayer,
    replay_l2_rows,
    validate_l2_replay_contract,
    validate_monotonic_snapshot,
)


def test_replayer_applies_snapshot_group_and_deltas() -> None:
    rows = [
        _row("snapshot", "bid", 99.0, 2.0, sequence=1),
        _row("snapshot", "ask", 100.0, 1.0, sequence=1),
        _row("delta", "bid", 99.5, 3.0, sequence=2),
        _row("delta", "ask", 100.0, 0.0, sequence=3),
        _row("delta", "ask", 100.5, 1.5, sequence=4),
    ]

    replayer, updates, snapshots = replay_l2_rows(rows, depth=2)

    assert updates[0].reset
    assert not updates[1].reset
    best_bid = replayer.snapshot(depth=1).best_bid
    best_ask = replayer.snapshot(depth=1).best_ask
    assert best_bid is not None and best_bid.price == 99.5
    assert best_ask is not None and best_ask.price == 100.5
    assert snapshots[-1].asks[0].size == 1.5


def test_replayer_flags_sequence_gaps_and_crossed_books() -> None:
    replayer = OrderBookReplayer()

    first = replayer.apply(_row("snapshot", "bid", 101.0, 1.0, sequence=10), row_index=1)
    second = replayer.apply(_row("snapshot", "ask", 100.0, 1.0, sequence=10), row_index=2)
    third = replayer.apply(_row("delta", "ask", 102.0, 1.0, sequence=15), row_index=3)

    assert first.reset
    assert second.crossed
    assert third.sequence_gap
    assert third.reset
    assert third.needs_resnapshot
    # Corrupt post-gap delta must NOT be inserted into the reset book.
    assert third.best_bid is None
    assert third.best_ask is None
    assert validate_monotonic_snapshot(replayer.snapshot(depth=2)) == []


def test_top_n_tensor_orders_asks_then_bids_and_pads() -> None:
    replayer = OrderBookReplayer()
    replayer.apply(_row("snapshot", "bid", 99.0, 2.0, sequence=1))
    replayer.apply(_row("snapshot", "bid", 98.0, 3.0, sequence=1))
    replayer.apply(_row("snapshot", "ask", 100.0, 1.0, sequence=1))

    tensor = replayer.top_n_tensor(depth=2)

    assert tensor == [
        [100.0, 1.0, 99.0, 2.0],
        [0.0, 0.0, 98.0, 3.0],
    ]


def test_invalid_rows_are_rejected() -> None:
    replayer = OrderBookReplayer()

    with pytest.raises(ValueError, match="price"):
        replayer.apply(_row("delta", "bid", 0.0, 1.0))


def test_l2_replay_contract_validator_accepts_clean_rows() -> None:
    rows = [
        _row("snapshot", "bid", 99.0, 2.0, sequence=1),
        _row("snapshot", "ask", 100.0, 1.0, sequence=1),
        _row("delta", "bid", 99.5, 3.0, sequence=2),
        _row("delta", "ask", 100.5, 1.5, sequence=3),
    ]

    report = validate_l2_replay_contract(rows)

    assert report.rows_checked == 4
    assert report.passed


def test_bybit_replay_uses_update_id_not_seq_jump_for_continuity() -> None:
    rows = [
        _row("snapshot", "bid", 99.0, 2.0, sequence=100, update_id=1, venue="bybit"),
        _row("snapshot", "ask", 100.0, 1.0, sequence=100, update_id=1, venue="bybit"),
        _row("delta", "bid", 99.5, 3.0, sequence=350, update_id=2, venue="bybit"),
    ]

    _, updates, _ = replay_l2_rows(rows)
    report = validate_l2_replay_contract(rows)

    assert [update.sequence_gap for update in updates] == [False, False, False]
    assert report.passed


def test_l2_replay_contract_validator_reports_bad_rows() -> None:
    rows = [
        _row("snapshot", "bid", 101.0, 1.0, sequence=1, timestamp=1000),
        _row("snapshot", "ask", 100.0, 1.0, sequence=1, timestamp=1000),
        _row("delta", "ask", 102.0, 1.0, sequence=5, timestamp=990),
        _row("delta", "ask", 102.0, 1.0, sequence=5, timestamp=990),
    ]

    report = validate_l2_replay_contract(rows)

    assert not report.passed
    assert any("crossed book" in error for error in report.errors)
    assert any("moved backward" in error for error in report.errors)
    assert any("sequence gap" in error for error in report.errors)
    assert any("duplicate update" in error for error in report.errors)


def test_atomic_replayer_integer_ticks_eliminate_float_key_drift() -> None:
    replayer = AtomicOrderBookReplayer(price_scale=100, size_scale=1000)
    replayer.apply_event(
        [
            _row("snapshot", "bid", 0.1 + 0.2, 1.0, sequence=1, timestamp=100),
            _row("snapshot", "ask", 0.5, 2.0, sequence=1, timestamp=100),
        ]
    )
    # 0.3 vs (0.1 + 0.2) must resolve to the exact same integer tick (30).
    snap, metrics = replayer.apply_event_with_metrics([_row("delta", "bid", 0.3, 4.0, sequence=2, timestamp=110)])
    assert len(snap.bids) == 1
    assert snap.bids[0].price == pytest.approx(0.3)
    assert snap.bids[0].size == pytest.approx(4.0)
    assert metrics.best_bid_ticks == 30
    assert metrics.ofi_l1 == pytest.approx(3.0)


def test_atomic_replayer_fail_closed_preserves_state_and_requires_resnapshot() -> None:
    replayer = AtomicOrderBookReplayer(price_scale=100, size_scale=100)
    replayer.apply_event(
        [
            _row("snapshot", "bid", 100.0, 2.0, sequence=1, timestamp=1000),
            _row("snapshot", "ask", 100.5, 3.0, sequence=1, timestamp=1000),
        ]
    )
    # Sequence gap must fail closed without mutating book or advancing last_sequence.
    with pytest.raises(ValueError, match="sequence gap"):
        replayer.apply_event([_row("delta", "bid", 100.2, 5.0, sequence=5, timestamp=1010)])

    assert not replayer.initialized
    assert replayer.needs_resnapshot
    assert replayer.last_sequence == 1
    assert replayer.snapshot().best_bid is not None
    assert replayer.snapshot().best_bid.price == pytest.approx(100.0)
    assert replayer.snapshot().best_bid.size == pytest.approx(2.0)

    # Even a delta with sequence=2 must be rejected until a fresh snapshot arrives.
    with pytest.raises(ValueError, match="resnapshot"):
        replayer.apply_event([_row("delta", "bid", 100.1, 1.0, sequence=2, timestamp=1020)])

    # Fresh snapshot recovers and increments segment.
    snap, metrics = replayer.apply_event_with_metrics(
        [
            _row("snapshot", "bid", 101.0, 1.5, sequence=10, timestamp=1030),
            _row("snapshot", "ask", 101.5, 2.5, sequence=10, timestamp=1030),
        ]
    )
    assert replayer.initialized
    assert not replayer.needs_resnapshot
    assert replayer.segment == 1
    assert metrics.multi_level_ofi == pytest.approx(0.0)
    assert snap.best_bid is not None and snap.best_bid.price == pytest.approx(101.0)


def test_atomic_replayer_rolls_back_partial_crossed_delta() -> None:
    replayer = AtomicOrderBookReplayer(price_scale=100, size_scale=100)
    replayer.apply_event(
        [
            _row("snapshot", "bid", 100.0, 2.0, sequence=1, timestamp=1000),
            _row("snapshot", "ask", 100.5, 3.0, sequence=1, timestamp=1000),
        ]
    )
    # Multi-level delta: first level modifies 99.5, second crosses the ask at 100.5.
    m = replayer.apply_raw_doubles(
        int(L2EventType.DELTA),
        1010,
        -1,
        2,
        -1,
        [
            (int(L2Side.BID), 99.5, 10.0),
            (int(L2Side.BID), 100.5, 1.0),
        ],
    )
    assert m.error_code == L2ErrorCode.CROSSED_BOOK
    assert not replayer.initialized
    assert replayer.needs_resnapshot
    # 99.5 must have been rolled back!
    assert replayer.snapshot().bids == [replayer.snapshot().bids[0]]
    assert replayer.snapshot().bids[0].price == pytest.approx(100.0)


def test_atomic_replayer_microstructure_features_and_one_sided_book() -> None:
    replayer = AtomicOrderBookReplayer(price_scale=100, size_scale=100, ofi_levels=2)
    _, m0 = replayer.apply_event_with_metrics(
        [
            _row("snapshot", "bid", 100.0, 1.0, sequence=1, timestamp=1000),
            _row("snapshot", "ask", 100.5, 3.0, sequence=1, timestamp=1000),
        ]
    )
    assert m0.spread_ticks == 50
    assert m0.mid == pytest.approx(100.25)
    assert m0.microprice == pytest.approx((100.0 * 3.0 + 100.5 * 1.0) / 4.0)
    assert m0.top_imbalance == pytest.approx((1.0 - 3.0) / 4.0)
    assert m0.depth_imbalance_k == pytest.approx(-0.5)
    assert m0.ofi_l1 == pytest.approx(0.0)
    assert m0.multi_level_ofi == pytest.approx(0.0)

    # Improve top bid to 100.1 (sz 2.0): L0 bid improved (+2.0), L1 bid appeared at 100.0 (+1.0).
    _, m1 = replayer.apply_event_with_metrics([_row("delta", "bid", 100.1, 2.0, sequence=2, timestamp=1010)])
    assert m1.ofi_l1 == pytest.approx(2.0)
    assert m1.multi_level_ofi == pytest.approx(3.0)
    assert m1.depth_imbalance_k == pytest.approx((3.0 - 3.0) / 6.0)

    # Delete only ask level -> one-sided book: two-sided metrics are NaN, OFI reflects ask removal (+3.0).
    _, m2 = replayer.apply_event_with_metrics([_row("delta", "ask", 100.5, 0.0, sequence=3, timestamp=1020)])
    assert m2.spread_ticks == -1
    assert math.isnan(m2.mid)
    assert math.isnan(m2.microprice)
    assert math.isnan(m2.top_imbalance)
    assert math.isnan(m2.depth_imbalance_k)
    assert m2.ofi_l1 == pytest.approx(3.0)
    assert m2.multi_level_ofi == pytest.approx(3.0)


def _row(
    event_type: str,
    side: str,
    price: float,
    size: float,
    *,
    sequence: int | None = None,
    update_id: int | None = None,
    timestamp: int = 1,
    venue: str = "test",
) -> NormalizedL2Row:
    return NormalizedL2Row(
        event_type=event_type,
        exchange_timestamp=timestamp,
        side=side,
        price=price,
        size=size,
        sequence=sequence,
        update_id=update_id,
        venue=venue,
        symbol="BTC-USDT",
    )
