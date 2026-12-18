"""Representation drift and DFR head serialization helpers (Phase 3 Section 7 & 8)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .common import GROUP_ORDER
from .dfr import DFRClassifier


def compute_representation_drift(
    frozen_features: np.ndarray,
    adapted_features: np.ndarray,
    groups: list[str],
) -> dict[str, Any]:
    """Mean cosine distance (1 - cos_sim) on DFR-half embeddings (exploratory only)."""
    f0 = np.asarray(frozen_features, dtype=np.float64)
    f1 = np.asarray(adapted_features, dtype=np.float64)
    if f0.shape != f1.shape or f0.ndim != 2:
        raise ValueError(f"feature shape mismatch: {f0.shape} vs {f1.shape}")
    if len(groups) != f0.shape[0]:
        raise ValueError(f"group length {len(groups)} != feature rows {f0.shape[0]}")

    n0 = np.linalg.norm(f0, axis=1, keepdims=True)
    n1 = np.linalg.norm(f1, axis=1, keepdims=True)
    u0 = f0 / np.clip(n0, 1e-12, None)
    u1 = f1 / np.clip(n1, 1e-12, None)
    cos_sim = np.sum(u0 * u1, axis=1)
    cos_dist = 1.0 - np.clip(cos_sim, -1.0, 1.0)

    per_group: dict[str, float | None] = {}
    grp_arr = np.asarray(groups)
    for g in GROUP_ORDER:
        mask = grp_arr == g
        per_group[g] = float(cos_dist[mask].mean()) if mask.any() else None

    return {
        "exploratory": True,
        "metric": "mean_cosine_distance_1_minus_cos_sim",
        "overall": float(cos_dist.mean()),
        "per_group": per_group,
        "count": int(f0.shape[0]),
    }


def serialize_dfr_head(clf: DFRClassifier) -> dict[str, Any]:
    """Serialize a fitted DFR/s-DFR classifier and scaler for post-freeze evaluation."""
    if clf.coef_ is None or clf.intercept_ is None or clf.scaler_ is None:
        raise ValueError("cannot serialize unfitted DFRClassifier")
    return {
        "target": clf.target,
        "selected_c": float(clf.selected_c),
        "fit_seeds": [int(s) for s in clf.fit_seeds],
        "scaler_mean": clf.scaler_.mean_.tolist(),
        "scaler_scale": clf.scaler_.scale_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
        "report": clf.report(),
        "cv_log": clf.cv_log,
    }


def predict_with_serialized_dfr(head: dict[str, Any], features: np.ndarray) -> np.ndarray:
    """Predict binary labels (0/1) using a serialized Stage 7 DFR/s-DFR head."""
    X = np.asarray(features, dtype=np.float64)
    mean = np.asarray(head["scaler_mean"], dtype=np.float64)
    scale = np.asarray(head["scaler_scale"], dtype=np.float64)
    safe_scale = np.where(scale == 0.0, 1.0, scale)
    Xs = (X - mean) / safe_scale
    coef = np.asarray(head["coef"], dtype=np.float64)
    intercept = np.asarray(head["intercept"], dtype=np.float64)
    scores = Xs @ coef + intercept
    return (scores.ravel() >= 0.0).astype(int)
