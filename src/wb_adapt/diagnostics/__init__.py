"""Diagnostics package (DFR, s-DFR, representation drift)."""

from .dfr import DFRClassifier, SDFRClassifier
from .drift import (
    compute_representation_drift,
    predict_with_serialized_dfr,
    serialize_dfr_head,
)

__all__ = [
    "DFRClassifier",
    "SDFRClassifier",
    "compute_representation_drift",
    "predict_with_serialized_dfr",
    "serialize_dfr_head",
]
