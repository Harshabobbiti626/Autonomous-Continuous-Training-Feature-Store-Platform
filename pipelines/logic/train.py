"""Model training, multi-candidate comparison, bootstrap CI, and MLflow logging."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlops_common.config import PlatformSettings
from mlops_common.ml_utils import cast_model_features
from mlops_common.schemas import (
    CATEGORICAL_FEATURES,
    DERIVED_FEATURES,
    NUMERICAL_FEATURES,
    REQUEST_FEATURES,
    TARGET_COLUMN,
)

NUMERIC_MODEL_FEATURES = list(NUMERICAL_FEATURES + REQUEST_FEATURES + DERIVED_FEATURES)
CATEGORICAL_MODEL_FEATURES = list(CATEGORICAL_FEATURES)


@dataclass(frozen=True)
class TrainResult:
    """Metadata produced after training and registering a challenger model."""

    mlflow_run_id: str
    model_name: str
    model_version: str
    best_family: str
    val_pr_auc: float
    test_pr_auc: float
    test_roc_auc: float
    test_f1: float


def _build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_MODEL_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_MODEL_FEATURES),
        ]
    )


def _bootstrap_metric_ci(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% bootstrap confidence interval for PR-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(float(average_precision_score(y_true[idx], y_proba[idx])))
    if not scores:
        base = float(average_precision_score(y_true, y_proba))
        return base, base
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def _evaluate_predictions(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    y_pred = (y_proba >= 0.5).astype(int)
    pr_auc = float(average_precision_score(y_true, y_proba))
    roc_auc = float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else 0.5
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    brier = float(brier_score_loss(y_true, y_proba))
    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1,
        "brier": brier,
    }


def _compute_slice_metrics(test_df: pd.DataFrame, y_proba: np.ndarray) -> dict[str, float]:
    """Evaluate slice-level F1 across account_tier subpopulations."""
    slice_scores: dict[str, float] = {}
    y_pred = (y_proba >= 0.5).astype(int)
    for tier, idx in test_df.groupby("account_tier", observed=True).groups.items():
        y_slice = test_df.loc[idx, TARGET_COLUMN].to_numpy()
        p_slice = y_pred[list(idx)]
        slice_scores[f"slice_f1_tier_{tier}"] = float(f1_score(y_slice, p_slice, zero_division=0))
    return slice_scores


def train_and_log_model(
    *,
    settings: PlatformSettings,
    train_path: Path,
    val_path: Path,
    test_path: Path,
    reference_path: Path,
    artifact_dir: Path,
    dvc_data_hash: str,
    dvc_uri: str,
    window_start: str,
    window_end: str,
    null_rates: dict[str, float],
    kfp_run_id: str = "local",
    trigger_reason: str = "manual",
) -> TrainResult:
    """Train candidate baselines, pick best on validation, and register @challenger in MLflow."""
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)

    x_train = cast_model_features(train_df)
    y_train = train_df[TARGET_COLUMN].to_numpy()
    x_val = cast_model_features(val_df)
    y_val = val_df[TARGET_COLUMN].to_numpy()
    x_test = cast_model_features(test_df)
    y_test = test_df[TARGET_COLUMN].to_numpy()

    candidates: dict[str, Any] = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=5,
            learning_rate=0.06,
            max_iter=200,
            random_state=42,
        ),
    }

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    artifact_dir.mkdir(parents=True, exist_ok=True)

    best_family = ""
    best_pipeline: Pipeline | None = None
    best_val_metrics: dict[str, float] = {}
    best_val_pr = -1.0

    with mlflow.start_run(run_name=f"retrain-{trigger_reason}") as run:
        mlflow.log_params(
            {
                "dvc_data_hash": dvc_data_hash,
                "dvc_uri": dvc_uri,
                "feast_feature_service": settings.feast_feature_service,
                "training_window_start": window_start,
                "training_window_end": window_end,
                "kfp_run_id": kfp_run_id,
                "trigger_reason": trigger_reason,
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "test_rows": len(test_df),
            }
        )
        mlflow.set_tags(
            {
                "dvc.data_hash": dvc_data_hash,
                "feast.feature_service": settings.feast_feature_service,
                "kfp.run_id": kfp_run_id,
                "trigger.reason": trigger_reason,
            }
        )

        for name, estimator in candidates.items():
            pipe = Pipeline(
                steps=[
                    ("preprocessor", _build_preprocessor()),
                    ("classifier", estimator),
                ]
            )
            pipe.fit(x_train, y_train)
            val_proba = pipe.predict_proba(x_val)[:, 1]
            val_metrics = _evaluate_predictions(y_val, val_proba)
            mlflow.log_metrics({f"candidate_{name}_val_{k}": v for k, v in val_metrics.items()})

            if val_metrics["pr_auc"] > best_val_pr:
                best_val_pr = val_metrics["pr_auc"]
                best_family = name
                best_pipeline = pipe
                best_val_metrics = val_metrics

        assert best_pipeline is not None
        test_proba = best_pipeline.predict_proba(x_test)[:, 1]
        test_metrics = _evaluate_predictions(y_test, test_proba)
        ci_low, ci_high = _bootstrap_metric_ci(y_test, test_proba)
        slice_metrics = _compute_slice_metrics(test_df, test_proba)

        mlflow.log_param("best_model_family", best_family)
        mlflow.log_metrics(
            {
                "val_pr_auc": best_val_metrics["pr_auc"],
                "val_roc_auc": best_val_metrics["roc_auc"],
                "test_pr_auc": test_metrics["pr_auc"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_f1": test_metrics["f1"],
                "test_brier": test_metrics["brier"],
                "test_pr_auc_ci_low": ci_low,
                "test_pr_auc_ci_high": ci_high,
                **slice_metrics,
            }
        )

        cm = confusion_matrix(y_test, (test_proba >= 0.5).astype(int)).tolist()
        eval_report = {
            "best_family": best_family,
            "val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "pr_auc_ci_95": [ci_low, ci_high],
            "slice_metrics": slice_metrics,
            "confusion_matrix": cm,
            "null_rates": null_rates,
        }
        eval_report_path = artifact_dir / "evaluation_report.json"
        eval_report_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

        mlflow.log_artifact(str(eval_report_path), artifact_path="diagnostics")
        mlflow.log_artifact(str(reference_path), artifact_path="baseline")

        signature = infer_signature(x_train, best_pipeline.predict_proba(x_train)[:, 1])
        model_info = mlflow.sklearn.log_model(
            sk_model=best_pipeline,
            name="model",
            signature=signature,
            input_example=x_train.head(5),
            registered_model_name=settings.mlflow_model_name,
            pyfunc_predict_fn="predict_proba",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
            ],
        )

        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        versions = client.search_model_versions(f"run_id='{run.info.run_id}'")
        if versions:
            version_str = str(max(int(v.version) for v in versions))
        else:
            version_str = str(model_info.registered_model_version)

        client.set_registered_model_alias(
            name=settings.mlflow_model_name,
            alias=settings.mlflow_challenger_alias,
            version=version_str,
        )

    return TrainResult(
        mlflow_run_id=run.info.run_id,
        model_name=settings.mlflow_model_name,
        model_version=version_str,
        best_family=best_family,
        val_pr_auc=best_val_metrics["pr_auc"],
        test_pr_auc=test_metrics["pr_auc"],
        test_roc_auc=test_metrics["roc_auc"],
        test_f1=test_metrics["f1"],
    )

