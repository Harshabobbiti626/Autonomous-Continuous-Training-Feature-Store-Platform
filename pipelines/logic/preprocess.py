"""Data validation and strict chronological train/val/test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mlops_common.schemas import (
    CATEGORICAL_FEATURES,
    ENTITY_KEY,
    EVENT_TIMESTAMP_COL,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)


@dataclass(frozen=True)
class SplitResult:
    """Outputs of data validation and chronological splitting."""

    train_path: Path
    val_path: Path
    test_path: Path
    reference_path: Path
    null_rates: dict[str, float]
    train_rows: int
    val_rows: int
    test_rows: int


def validate_and_chronological_split(
    *,
    snapshot_path: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> SplitResult:
    """Validate schema, inspect null rates, and split strictly chronologically before fitting."""
    if not (0.5 <= train_ratio < 0.9) or not (0.05 <= val_ratio < 0.4):
        raise ValueError("Invalid split ratios; train + val must leave test samples.")
    if train_ratio + val_ratio >= 0.98:
        raise ValueError("train_ratio + val_ratio leaves insufficient holdout test data.")

    df = pd.read_parquet(snapshot_path)
    required_cols = {ENTITY_KEY, EVENT_TIMESTAMP_COL, *FEATURE_COLUMNS, TARGET_COLUMN}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Snapshot missing required columns: {sorted(missing)}")

    # Drop only rows without timestamp or target; preserve feature nulls for pipeline imputer
    df = df.dropna(subset=[EVENT_TIMESTAMP_COL, TARGET_COLUMN]).copy()
    df[EVENT_TIMESTAMP_COL] = pd.to_datetime(df[EVENT_TIMESTAMP_COL], utc=True)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    for col in NUMERICAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("string")

    null_rates = {col: round(float(df[col].isna().mean()), 6) for col in FEATURE_COLUMNS}

    # Strict chronological ordering to avoid temporal leakage
    df = df.sort_values([EVENT_TIMESTAMP_COL, ENTITY_KEY]).reset_index(drop=True)
    n_total = len(df)
    if n_total < 50:
        raise ValueError(f"Insufficient rows ({n_total}) for reliable train/val/test split.")

    train_end = int(n_total * train_ratio)
    val_end = int(n_total * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.parquet"
    val_path = output_dir / "val.parquet"
    test_path = output_dir / "test.parquet"
    reference_path = output_dir / "reference_features.parquet"

    train_df.to_parquet(train_path, index=False, engine="pyarrow")
    val_df.to_parquet(val_path, index=False, engine="pyarrow")
    test_df.to_parquet(test_path, index=False, engine="pyarrow")

    # Export exact feature reference distribution from train slice for Evidently KS monitoring
    train_df[list(FEATURE_COLUMNS)].to_parquet(reference_path, index=False, engine="pyarrow")

    return SplitResult(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        reference_path=reference_path,
        null_rates=null_rates,
        train_rows=len(train_df),
        val_rows=len(val_df),
        test_rows=len(test_df),
    )

