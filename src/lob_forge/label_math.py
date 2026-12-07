"""Strict price-movement labels in exact decimal quote arithmetic.

Quotes are interpreted as their shortest decimal representations. Comparing
twice the mid-price change avoids division and prevents binary subtraction from
turning a threshold-equal move into a directional outcome. No tolerance, tick
rounding, or assumption that the minimum tick is the observed price grid is used.
"""

from __future__ import annotations

from fractions import Fraction
from math import gcd
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray

NumberLike = float | int | str
VALID_THRESHOLD_MODES = frozenset({"half_spread", "one_tick", "zero"})


def _decimal_fraction(value: NumberLike) -> Fraction:
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("Prices and minimum tick must have finite decimal values") from error


def _validate_mode_tick(mode: str, min_tick: NumberLike) -> Fraction:
    if mode not in VALID_THRESHOLD_MODES:
        raise ValueError("threshold must be one of: half_spread, one_tick, zero")
    tick = _decimal_fraction(min_tick)
    if tick < 0:
        raise ValueError("Minimum tick must be nonnegative")
    return tick


def price_movement_label(
    entry_bid: NumberLike,
    entry_ask: NumberLike,
    future_bid: NumberLike,
    future_ask: NumberLike,
    *,
    min_tick: NumberLike,
    mode: str = "half_spread",
) -> int:
    tick = _validate_mode_tick(mode, min_tick)
    eb, ea, fb, fa = map(_decimal_fraction, (entry_bid, entry_ask, future_bid, future_ask))
    if min(eb, ea, fb, fa) <= 0 or ea < eb or fa < fb:
        raise ValueError("Positive, non-crossed entry and future quotes required")
    delta2 = fb + fa - eb - ea
    if mode == "half_spread":
        threshold2 = max(ea - eb, 2 * tick)
    elif mode == "one_tick":
        threshold2 = 2 * tick
    else:
        threshold2 = Fraction(0)
    return 1 if delta2 > threshold2 else -1 if delta2 < -threshold2 else 0


def exact_label_array(
    entry_bid: ArrayLike,
    entry_ask: ArrayLike,
    future_bid: ArrayLike,
    future_ask: ArrayLike,
    *,
    min_tick: NumberLike,
    mode: str = "half_spread",
) -> NDArray[np.int8]:
    """Vectorized equivalent for aligned one-dimensional float quote arrays.

    Converts each distinct decimal quote once to a common exact integer scale,
    falling back to arbitrary-precision Python integers when int64 intermediates
    could overflow.
    """
    import numpy as np

    tick = _validate_mode_tick(mode, min_tick)
    arrays = [np.asarray(value, dtype=float) for value in (entry_bid, entry_ask, future_bid, future_ask)]
    if any(arr.ndim != 1 or arr.shape != arrays[0].shape for arr in arrays):
        raise ValueError("Aligned one-dimensional quote arrays required")
    if any(not np.isfinite(arr).all() or (arr <= 0).any() for arr in arrays):
        raise ValueError("Finite positive quote arrays required")
    if (arrays[1] < arrays[0]).any() or (arrays[3] < arrays[2]).any():
        raise ValueError("Non-crossed entry and future quotes required")
    if len(arrays[0]) == 0:
        return np.empty(0, dtype=np.int8)

    values, inverse = np.unique(np.concatenate(arrays), return_inverse=True)
    fractions = [*(_decimal_fraction(float(val)) for val in values), tick]
    scale = 1
    for fraction in fractions:
        scale = scale // gcd(scale, fraction.denominator) * fraction.denominator
    units = [fraction.numerator * (scale // fraction.denominator) for fraction in fractions]
    dtype: Any = np.int64 if max(units) <= np.iinfo(np.int64).max // 4 else object
    eb, ea, fb, fa = np.asarray(units[:-1], dtype=dtype)[inverse].reshape(4, -1)
    delta2 = fb + fa - eb - ea
    if mode == "half_spread":
        threshold2: Any = np.maximum(ea - eb, 2 * units[-1])
    elif mode == "one_tick":
        threshold2 = 2 * units[-1]
    else:
        threshold2 = 0
    labels = np.where(delta2 > threshold2, 1, np.where(delta2 < -threshold2, -1, 0))
    return np.asarray(labels, dtype=np.int8)
