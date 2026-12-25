from __future__ import annotations

import math

import pytest

from lob_forge.data_sources import NormalizedL2Row
from lob_forge.l2_replay import AtomicOrderBookReplayer, iter_l2_events


def test_bybit_replay_uses_update_id_not_seq_jump_for_continuity() -> None:
    rows = [
        _row("snapshot", "bid", 99.0, 2.0, sequence=100, update_id=1, venue="bybit"),
        _row("snapshot", "ask", 100.0, 1.0, sequence=100, update_id=1, venue="bybit"),
        _row("delta", "bid", 99.5, 3.0, sequence=350, update_id=2, venue="bybit"),
    ]

    replayer = AtomicOrderBookReplayer()
    for event in iter_l2_events(rows):
        replayer.apply_event(event)

    assert replayer.events_applied == 2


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
