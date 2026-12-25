"""Tick streams written as rows, for the market-making tests."""

from __future__ import annotations

import numpy as np

from lob_forge.market_maker import RawTickStream


def make_stream(
    quotes: list[tuple[int, float, float, float, float]],
    trades: list[tuple[int, float, float, bool]] | None = None,
) -> RawTickStream:
    """Quotes are (time, bid, ask, bid size, ask size) and trades are (time, price, size, is sell)."""
    q_ts, bid, ask, bid_qty, ask_qty = zip(*quotes, strict=True)
    t_ts, price, qty, is_sell = zip(*trades, strict=True) if trades else ((), (), (), ())
    return RawTickStream(
        quote_ts_ms=np.array(q_ts, dtype=np.int64),
        bid=np.array(bid, dtype=np.float64),
        ask=np.array(ask, dtype=np.float64),
        bid_qty=np.array(bid_qty, dtype=np.float64),
        ask_qty=np.array(ask_qty, dtype=np.float64),
        trade_ts_ms=np.array(t_ts, dtype=np.int64),
        trade_price=np.array(price, dtype=np.float64),
        trade_qty=np.array(qty, dtype=np.float64),
        trade_is_sell=np.array(is_sell, dtype=np.bool_),
    )
