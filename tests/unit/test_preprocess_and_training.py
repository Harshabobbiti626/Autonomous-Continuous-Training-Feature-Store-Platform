"""Unit tests for chronological splitting, MLflow tracking, and @champion promotion gate."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_sim.generate_historical import generate_credit_risk_dataset
from mlops_common.config import PlatformSettings
from pipelines.logic.evaluate import evaluate_and_promote_champion
from pipelines.logic.preprocess import validate_and_chronological_split
from pipelines.logic.snapshot import extract_and_version_snapshot
from pipelines.logic.train import train_and_log_model


def test_chronological_split_and_champion_promotion(tmp_path: Path) -> None:
    df = generate_credit_risk_dataset(num_customers=120, snapshots_per_customer=4, seed=7)
    raw_parquet = tmp_path / "offline.parquet"
    df.to_parquet(raw_parquet, index=False)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    settings = PlatformSettings(
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment_name="unit-test-exp",
        mlflow_model_name="unit_test_scorer",
    )

    snap = extract_and_version_snapshot(
        settings=settings,
        output_dir=tmp_path / "snap",
        source_parquet_path=raw_parquet,
        local_feast_dir=tmp_path / "feast_meta",
        upload_to_s3=False,
    )
    assert snap.row_count == len(df)

    split = validate_and_chronological_split(
        snapshot_path=snap.snapshot_path,
        output_dir=tmp_path / "splits",
    )
    train_df = pd.read_parquet(split.train_path)
    val_df = pd.read_parquet(split.val_path)
    test_df = pd.read_parquet(split.test_path)

    assert train_df["event_timestamp"].max() <= val_df["event_timestamp"].min()
    assert val_df["event_timestamp"].max() <= test_df["event_timestamp"].min()

    train_res = train_and_log_model(
        settings=settings,
        train_path=split.train_path,
        val_path=split.val_path,
        test_path=split.test_path,
        reference_path=split.reference_path,
        artifact_dir=tmp_path / "artifacts",
        dvc_data_hash=snap.dvc_data_hash,
        dvc_uri=snap.dvc_uri,
        window_start=snap.window_start,
        window_end=snap.window_end,
        null_rates=split.null_rates,
        kfp_run_id="unit-run-1",
        trigger_reason="bootstrap",
    )

    # First model bootstraps @champion
    decision_1 = evaluate_and_promote_champion(
        settings=settings,
        test_path=split.test_path,
        reference_path=split.reference_path,
        challenger_version=train_res.model_version,
        min_pr_auc=0.10,
        sync_baseline_to_s3=False,
    )
    assert decision_1.promoted is True
    assert decision_1.reason == "PROMOTED_BOOTSTRAP"

    # Impossible min_pr_auc blocks promotion cleanly
    train_res_2 = train_and_log_model(
        settings=settings,
        train_path=split.train_path,
        val_path=split.val_path,
        test_path=split.test_path,
        reference_path=split.reference_path,
        artifact_dir=tmp_path / "artifacts_2",
        dvc_data_hash=snap.dvc_data_hash,
        dvc_uri=snap.dvc_uri,
        window_start=snap.window_start,
        window_end=snap.window_end,
        null_rates=split.null_rates,
        kfp_run_id="unit-run-2",
        trigger_reason="test_gate",
    )
    decision_2 = evaluate_and_promote_champion(
        settings=settings,
        test_path=split.test_path,
        reference_path=split.reference_path,
        challenger_version=train_res_2.model_version,
        min_pr_auc=0.9999,
        sync_baseline_to_s3=False,
    )
    assert decision_2.promoted is False
    assert decision_2.reason == "REJECTED_BELOW_MIN_THRESHOLD"

