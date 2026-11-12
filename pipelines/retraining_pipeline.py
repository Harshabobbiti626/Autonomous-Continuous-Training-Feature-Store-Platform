"""Kubeflow Pipelines v2 DAG definition and IR YAML compiler for continuous retraining."""

import os
from pathlib import Path
from typing import NamedTuple

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Output

DEFAULT_BASE_IMAGE = os.getenv("KFP_COMPONENT_BASE_IMAGE", "mlops-platform:latest")


@dsl.component(base_image=DEFAULT_BASE_IMAGE)
def extract_snapshot_op(
    trigger_reason: str,
    kfp_run_id: str,
    snapshot_dataset: Output[Dataset],
) -> NamedTuple(  # type: ignore[valid-type]
    "SnapshotOutputs",
    [
        ("dvc_data_hash", str),
        ("dvc_uri", str),
        ("window_start", str),
        ("window_end", str),
        ("row_count", int),
    ],
):
    """Extract point-in-time historical features from Feast and version snapshot via DVC/S3."""
    from pathlib import Path
    from typing import NamedTuple

    from mlops_common.config import get_settings
    from pipelines.logic.snapshot import extract_and_version_snapshot

    settings = get_settings()
    out_dir = Path(snapshot_dataset.path).parent
    result = extract_and_version_snapshot(
        settings=settings,
        output_dir=out_dir,
        upload_to_s3=True,
    )
    Path(snapshot_dataset.path).parent.mkdir(parents=True, exist_ok=True)
    Path(result.snapshot_path).replace(snapshot_dataset.path)
    snapshot_dataset.metadata["dvc_data_hash"] = result.dvc_data_hash
    snapshot_dataset.metadata["trigger_reason"] = trigger_reason
    snapshot_dataset.metadata["kfp_run_id"] = kfp_run_id

    class Outputs(NamedTuple):
        dvc_data_hash: str
        dvc_uri: str
        window_start: str
        window_end: str
        row_count: int
    return Outputs(
        dvc_data_hash=result.dvc_data_hash,
        dvc_uri=result.dvc_uri,
        window_start=result.window_start,
        window_end=result.window_end,
        row_count=result.row_count,
    )


@dsl.component(base_image=DEFAULT_BASE_IMAGE)
def validate_and_split_op(
    snapshot_dataset: Input[Dataset],
    train_dataset: Output[Dataset],
    val_dataset: Output[Dataset],
    test_dataset: Output[Dataset],
    reference_dataset: Output[Dataset],
) -> NamedTuple(  # type: ignore[valid-type]
    "SplitOutputs",
    [
        ("null_rates_json", str),
        ("train_rows", int),
        ("val_rows", int),
        ("test_rows", int),
    ],
):
    """Validate snapshot schema and split chronologically before fitting preprocessors."""
    import json
    from pathlib import Path
    from typing import NamedTuple

    from pipelines.logic.preprocess import validate_and_chronological_split

    work_dir = Path(train_dataset.path).parent / "splits"
    result = validate_and_chronological_split(
        snapshot_path=Path(snapshot_dataset.path),
        output_dir=work_dir,
    )
    for dest in (train_dataset.path, val_dataset.path, test_dataset.path, reference_dataset.path):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(result.train_path).replace(train_dataset.path)
    Path(result.val_path).replace(val_dataset.path)
    Path(result.test_path).replace(test_dataset.path)
    Path(result.reference_path).replace(reference_dataset.path)

    class Outputs(NamedTuple):
        null_rates_json: str
        train_rows: int
        val_rows: int
        test_rows: int
    return Outputs(
        null_rates_json=json.dumps(result.null_rates),
        train_rows=result.train_rows,
        val_rows=result.val_rows,
        test_rows=result.test_rows,
    )


@dsl.component(base_image=DEFAULT_BASE_IMAGE)
def train_model_op(
    train_dataset: Input[Dataset],
    val_dataset: Input[Dataset],
    test_dataset: Input[Dataset],
    reference_dataset: Input[Dataset],
    dvc_data_hash: str,
    dvc_uri: str,
    window_start: str,
    window_end: str,
    null_rates_json: str,
    kfp_run_id: str,
    trigger_reason: str,
    metrics: Output[Metrics],
) -> NamedTuple(  # type: ignore[valid-type]
    "TrainOutputs",
    [
        ("mlflow_run_id", str),
        ("model_version", str),
        ("test_pr_auc", float),
    ],
):
    """Train candidate baselines, log lineage & signature to MLflow, and tag @challenger."""
    import json
    from pathlib import Path
    from typing import NamedTuple

    from mlops_common.config import get_settings
    from pipelines.logic.train import train_and_log_model

    settings = get_settings()
    artifact_dir = Path(train_dataset.path).parent / "train_artifacts"
    result = train_and_log_model(
        settings=settings,
        train_path=Path(train_dataset.path),
        val_path=Path(val_dataset.path),
        test_path=Path(test_dataset.path),
        reference_path=Path(reference_dataset.path),
        artifact_dir=artifact_dir,
        dvc_data_hash=dvc_data_hash,
        dvc_uri=dvc_uri,
        window_start=window_start,
        window_end=window_end,
        null_rates=json.loads(null_rates_json),
        kfp_run_id=kfp_run_id,
        trigger_reason=trigger_reason,
    )
    metrics.log_metric("val_pr_auc", result.val_pr_auc)
    metrics.log_metric("test_pr_auc", result.test_pr_auc)
    metrics.log_metric("test_roc_auc", result.test_roc_auc)
    metrics.log_metric("test_f1", result.test_f1)

    class Outputs(NamedTuple):
        mlflow_run_id: str
        model_version: str
        test_pr_auc: float
    return Outputs(
        mlflow_run_id=result.mlflow_run_id,
        model_version=result.model_version,
        test_pr_auc=result.test_pr_auc,
    )


@dsl.component(base_image=DEFAULT_BASE_IMAGE)
def evaluate_and_promote_op(
    test_dataset: Input[Dataset],
    reference_dataset: Input[Dataset],
    challenger_version: str,
    min_pr_auc: float = 0.50,
    regression_tolerance: float = 0.0,
) -> NamedTuple(  # type: ignore[valid-type]
    "EvalOutputs",
    [
        ("promoted", bool),
        ("reason", str),
        ("challenger_version", str),
    ],
):
    """Compare @challenger vs @champion on holdout and atomically shift @champion alias."""
    from pathlib import Path
    from typing import NamedTuple

    from mlops_common.config import get_settings
    from pipelines.logic.evaluate import evaluate_and_promote_champion

    settings = get_settings()
    decision = evaluate_and_promote_champion(
        settings=settings,
        test_path=Path(test_dataset.path),
        reference_path=Path(reference_dataset.path),
        challenger_version=challenger_version,
        min_pr_auc=min_pr_auc,
        regression_tolerance=regression_tolerance,
        sync_baseline_to_s3=True,
    )

    class Outputs(NamedTuple):
        promoted: bool
        reason: str
        challenger_version: str
    return Outputs(
        promoted=decision.promoted,
        reason=decision.reason,
        challenger_version=decision.challenger_version,
    )


@dsl.pipeline(
    name="credit-risk-continuous-retraining",
    description="Feast + DVC + MLflow closed-loop continuous training pipeline.",
)
def retraining_pipeline(
    trigger_reason: str = "manual",
    kfp_run_id: str = "local-run",
    min_pr_auc: float = 0.50,
    regression_tolerance: float = 0.0,
) -> None:
    """End-to-end training DAG executed by KFP cluster or kfp.local."""
    snap_task = extract_snapshot_op(
        trigger_reason=trigger_reason,
        kfp_run_id=kfp_run_id,
    )
    split_task = validate_and_split_op(
        snapshot_dataset=snap_task.outputs["snapshot_dataset"],
    )
    train_task = train_model_op(
        train_dataset=split_task.outputs["train_dataset"],
        val_dataset=split_task.outputs["val_dataset"],
        test_dataset=split_task.outputs["test_dataset"],
        reference_dataset=split_task.outputs["reference_dataset"],
        dvc_data_hash=snap_task.outputs["dvc_data_hash"],
        dvc_uri=snap_task.outputs["dvc_uri"],
        window_start=snap_task.outputs["window_start"],
        window_end=snap_task.outputs["window_end"],
        null_rates_json=split_task.outputs["null_rates_json"],
        kfp_run_id=kfp_run_id,
        trigger_reason=trigger_reason,
    )
    evaluate_and_promote_op(
        test_dataset=split_task.outputs["test_dataset"],
        reference_dataset=split_task.outputs["reference_dataset"],
        challenger_version=train_task.outputs["model_version"],
        min_pr_auc=min_pr_auc,
        regression_tolerance=regression_tolerance,
    )


def compile_retraining_pipeline(
    output_path: Path = Path("pipelines/retraining_pipeline.yaml"),
) -> Path:
    """Compile the KFP v2 pipeline into portable IR YAML."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(
        pipeline_func=retraining_pipeline,
        package_path=str(output_path),
    )
    return output_path


if __name__ == "__main__":
    compiled = compile_retraining_pipeline()
    print(f"Compiled KFP v2 pipeline -> {compiled}")

