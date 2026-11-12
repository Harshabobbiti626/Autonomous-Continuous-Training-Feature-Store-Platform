"""Shared ML inference and schema casting helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from mlops_common.schemas import CATEGORICAL_FEATURES, FEATURE_COLUMNS


def cast_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cast numerical features to float64 and categoricals to string for MLflow schema stability."""
    out = df[list(FEATURE_COLUMNS)].copy()
    for col in FEATURE_COLUMNS:
        if col in CATEGORICAL_FEATURES:
            out[col] = out[col].astype(str)
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def predict_positive_probability(model: Any, features_df: pd.DataFrame) -> np.ndarray:
    """Predict P(is_default=1) uniformly across sklearn pipelines and MLflow pyfunc models."""
    cast_df = cast_model_features(features_df)
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(cast_df), dtype=float)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        return proba.ravel()

    preds = np.asarray(model.predict(cast_df), dtype=float)
    if preds.ndim == 2 and preds.shape[1] >= 2:
        return preds[:, 1]
    return preds.ravel()

