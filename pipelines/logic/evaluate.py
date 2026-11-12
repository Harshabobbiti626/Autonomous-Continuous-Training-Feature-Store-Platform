"""Champion vs. Challenger evaluation gate and atomic MLflow alias promotion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from mlops_common.config import PlatformSettings
from mlops_common.logging import get_logger
from mlops_common.ml_utils import cast_model_features, predict_positive_probability
from mlops_common.schemas import TARGET_COLUMN
from mlops_common.storage import S3StorageClient

logger = get_logger(__name__)


@dataclass(frozen=True)
class PromotionDecision:
    """Result of evaluating @challenger against @champion."""

    promoted: bool
    model_name: str
    challenger_version: str
    previous_champion_version: str | None
    challenger_pr_auc: float
    champion_pr_auc: float | None
    reason: str


def _extract_input_schema_names(model_uri: str) -> list[str]:
    info = mlflow.models.get_model_info(model_uri)
    if info.signature is None or info.signature.inputs is None:
        return []
    return [col.name for col in info.signature.inputs.inputs if col.name is not None]


def _score_model(model_uri: str, x_test: pd.DataFrame, y_test: np.ndarray) -> dict[str, float]:
    model = mlflow.pyfunc.load_model(model_uri)
    preds = predict_positive_probability(model, x_test)
    y_pred = (preds >= 0.5).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_test, preds)),
        "roc_auc": float(roc_auc_score(y_test, preds)) if len(np.unique(y_test)) > 1 else 0.5,
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_test, preds)),
    }


def evaluate_and_promote_champion(
    *,
    settings: PlatformSettings,
    test_path: Path,
    reference_path: Path,
    challenger_version: str,
    min_pr_auc: float = 0.50,
    regression_tolerance: float = 0.0,
    sync_baseline_to_s3: bool = True,
) -> PromotionDecision:
    """Validate signature parity & holdout metrics before shifting @champion alias."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    test_df = pd.read_parquet(test_path)
    x_test = cast_model_features(test_df)
    y_test = test_df[TARGET_COLUMN].to_numpy()

    challenger_uri = f"models:/{settings.mlflow_model_name}/{challenger_version}"
    challenger_scores = _score_model(challenger_uri, x_test, y_test)
    challenger_inputs = _extract_input_schema_names(challenger_uri)

    if not challenger_inputs:
        return PromotionDecision(
            promoted=False,
            model_name=settings.mlflow_model_name,
            challenger_version=challenger_version,
            previous_champion_version=None,
            challenger_pr_auc=challenger_scores["pr_auc"],
            champion_pr_auc=None,
            reason="REJECTED_MISSING_SIGNATURE",
        )

    previous_champion_version: str | None = None
    champion_scores: dict[str, float] | None = None

    try:
        champion_mv = client.get_model_version_by_alias(
            name=settings.mlflow_model_name,
            alias=settings.mlflow_champion_alias,
        )
        previous_champion_version = str(champion_mv.version)
        champion_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
        champion_inputs = _extract_input_schema_names(champion_uri)

        if champion_inputs and challenger_inputs != champion_inputs:
            client.set_model_version_tag(
                settings.mlflow_model_name,
                challenger_version,
                "promotion_status",
                "rejected_schema_mismatch",
            )
            return PromotionDecision(
                promoted=False,
                model_name=settings.mlflow_model_name,
                challenger_version=challenger_version,
                previous_champion_version=previous_champion_version,
                challenger_pr_auc=challenger_scores["pr_auc"],
                champion_pr_auc=None,
                reason="REJECTED_SCHEMA_MISMATCH",
            )

        champion_scores = _score_model(champion_uri, x_test, y_test)
    except MlflowException:
        previous_champion_version = None

    if challenger_scores["pr_auc"] < min_pr_auc:
        client.set_model_version_tag(
            settings.mlflow_model_name,
            challenger_version,
            "promotion_status",
            "rejected_below_min_bar",
        )
        return PromotionDecision(
            promoted=False,
            model_name=settings.mlflow_model_name,
            challenger_version=challenger_version,
            previous_champion_version=previous_champion_version,
            challenger_pr_auc=challenger_scores["pr_auc"],
            champion_pr_auc=champion_scores["pr_auc"] if champion_scores else None,
            reason="REJECTED_BELOW_MIN_THRESHOLD",
        )

    if (
        champion_scores is not None
        and challenger_scores["pr_auc"] < (champion_scores["pr_auc"] - regression_tolerance)
    ):
        client.set_model_version_tag(
            settings.mlflow_model_name,
            challenger_version,
            "promotion_status",
            "rejected_did_not_beat_champion",
        )
        return PromotionDecision(
            promoted=False,
            model_name=settings.mlflow_model_name,
            challenger_version=challenger_version,
            previous_champion_version=previous_champion_version,
            challenger_pr_auc=challenger_scores["pr_auc"],
            champion_pr_auc=champion_scores["pr_auc"],
            reason="REJECTED_WORSE_THAN_CHAMPION",
        )

    # Atomic champion alias shift + rollback tag preservation
    if previous_champion_version is not None:
        client.set_registered_model_tag(
            name=settings.mlflow_model_name,
            key="previous_champion_version",
            value=previous_champion_version,
        )
    client.set_registered_model_alias(
        name=settings.mlflow_model_name,
        alias=settings.mlflow_champion_alias,
        version=challenger_version,
    )
    client.set_model_version_tag(
        settings.mlflow_model_name,
        challenger_version,
        "promotion_status",
        "promoted_to_champion",
    )
    client.set_model_version_tag(
        settings.mlflow_model_name,
        challenger_version,
        "challenger_brier_score",
        f"{challenger_scores['brier_score']:.6f}",
    )

    if sync_baseline_to_s3:
        s3 = S3StorageClient(settings)
        baseline_key = f"baselines/{settings.mlflow_model_name}/champion_reference.parquet"
        s3.upload_file(reference_path, settings.s3_bucket_drift, baseline_key)
        manifest: dict[str, Any] = {
            "model_name": settings.mlflow_model_name,
            "champion_version": challenger_version,
            "reference_uri": f"s3://{settings.s3_bucket_drift}/{baseline_key}",
            "challenger_pr_auc": challenger_scores["pr_auc"],
        }
        s3.put_json(
            manifest,
            settings.s3_bucket_drift,
            f"baselines/{settings.mlflow_model_name}/baseline_manifest.json",
        )

    logger.info(
        "Promoted %s v%s to @%s (PR-AUC %.4f)",
        settings.mlflow_model_name,
        challenger_version,
        settings.mlflow_champion_alias,
        challenger_scores["pr_auc"],
    )

    return PromotionDecision(
        promoted=True,
        model_name=settings.mlflow_model_name,
        challenger_version=challenger_version,
        previous_champion_version=previous_champion_version,
        challenger_pr_auc=challenger_scores["pr_auc"],
        champion_pr_auc=champion_scores["pr_auc"] if champion_scores else None,
        reason="PROMOTED_BOOTSTRAP" if previous_champion_version is None else "PROMOTED_CHALLENGER",
    )

