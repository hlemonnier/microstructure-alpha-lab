from __future__ import annotations

from dataclasses import dataclass

VALID_SELECTION_METRICS = {
    "validation_macro_f1",
    "validation_balanced_accuracy",
    "validation_net_pnl",
    "validation_gross_pnl",
    "validation_sharpe",
    "validation_ic",
    "validation_r2",
    "validation_log_loss",
    "validation_realized_spread",
}


@dataclass(frozen=True)
class PurgedSplit:
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    train_purged: int
    validation_purged: int


def assert_valid_selection_metric(metric: str) -> None:
    if metric.startswith("test_"):
        raise ValueError(f"{metric!r} is not a valid model-selection metric; choose on training/validation only")
    if metric not in VALID_SELECTION_METRICS:
        allowed = ", ".join(sorted(VALID_SELECTION_METRICS))
        raise ValueError(f"selection metric must be one of: {allowed}")


def purged_walk_forward_indices(
    row_count: int,
    *,
    train_size: int,
    validation_size: int,
    test_size: int,
    step_size: int | None = None,
    prediction_horizon: int = 1,
    latency_buffer: int = 0,
    embargo: int = 0,
) -> list[PurgedSplit]:
    if min(row_count, train_size, validation_size, test_size, prediction_horizon) <= 0:
        raise ValueError("row_count and split sizes must be positive")
    if latency_buffer < 0 or embargo < 0:
        raise ValueError("latency_buffer and embargo must be non-negative")
    purge = prediction_horizon + latency_buffer
    step = test_size if step_size is None else step_size
    if step < test_size:
        raise ValueError("step_size must be at least test_size to avoid repeated OOS observations")
    total = train_size + validation_size + test_size
    splits: list[PurgedSplit] = []
    start = 0
    while start + total <= row_count:
        train_end = start + train_size
        validation_start = train_end
        validation_end = validation_start + validation_size
        test_start = validation_end
        test_end = test_start + test_size

        train_keep_end = max(start, validation_start - purge - embargo)
        validation_keep_end = max(validation_start, test_start - purge - embargo)
        train = tuple(range(start, train_keep_end))
        validation = tuple(range(validation_start, validation_keep_end))
        test = tuple(range(test_start, test_end))
        splits.append(
            PurgedSplit(
                train_indices=train,
                validation_indices=validation,
                test_indices=test,
                train_purged=train_size - len(train),
                validation_purged=validation_size - len(validation),
            )
        )
        start += step
    return splits
