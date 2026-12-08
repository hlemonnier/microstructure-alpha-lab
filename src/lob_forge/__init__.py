"""Causal crypto microstructure research, passive market-making, and L2 replay toolkit."""

from __future__ import annotations

from lob_forge.dislocation_strategy import DislocationConfig
from lob_forge.econometrics import autocorrelation
from lob_forge.holdout import HoldoutManifest
from lob_forge.label_math import exact_label_array, price_movement_label
from lob_forge.protocol import VALID_SELECTION_METRICS, assert_valid_selection_metric

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DislocationConfig",
    "HoldoutManifest",
    "VALID_SELECTION_METRICS",
    "assert_valid_selection_metric",
    "autocorrelation",
    "exact_label_array",
    "price_movement_label",
]
