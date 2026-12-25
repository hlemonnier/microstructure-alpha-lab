import pytest

from lob_forge.protocol import (
    assert_valid_selection_metric,
    purged_walk_forward_indices,
)


def test_purged_walk_forward_indices_apply_embargo_and_are_disjoint() -> None:
    splits = purged_walk_forward_indices(
        40,
        train_size=12,
        validation_size=8,
        test_size=6,
        prediction_horizon=6,
        latency_buffer=2,
        embargo=1,
    )

    assert [s.train_indices for s in splits] == [(0, 1, 2), (6, 7, 8), (12, 13, 14)]
    assert [s.validation_indices for s in splits] == [(), (), ()]
    assert [s.test_indices for s in splits] == [tuple(range(start, start + 6)) for start in (20, 26, 32)]
    assert [(s.train_purged, s.validation_purged) for s in splits] == [(9, 8)] * 3


def test_selection_metric_accepts_validation_and_rejects_test_fields() -> None:
    for valid_metric in (
        "validation_net_pnl",
        "validation_gross_pnl",
        "validation_sharpe",
        "validation_ic",
        "validation_r2",
        "validation_log_loss",
    ):
        assert_valid_selection_metric(valid_metric)

    with pytest.raises(ValueError, match="training/validation only"):
        assert_valid_selection_metric("test_net_pnl")

    with pytest.raises(ValueError, match="selection metric must be one of"):
        assert_valid_selection_metric("unknown_metric")
