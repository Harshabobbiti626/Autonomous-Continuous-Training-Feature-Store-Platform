"""Dual-mode KFP v2 pipeline runner (kfp.Client for K8s vs local execution)."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from kfp import local
from kfp.client import Client

from mlops_common.config import PlatformSettings, get_settings
from mlops_common.logging import get_logger
from pipelines.logic.evaluate import evaluate_and_promote_champion
from pipelines.logic.preprocess import validate_and_chronological_split
from pipelines.logic.snapshot import extract_and_version_snapshot
from pipelines.logic.train import train_and_log_model
from pipelines.retraining_pipeline import compile_retraining_pipeline, retraining_pipeline

logger = get_logger(__name__)


@dataclass(frozen=True)
class PipelineExecutionResult:
    """Result handle returned by either KFP cluster or local pipeline runner."""

    run_id: str
    mode: str
    status: str
    pipeline_package: str


def _run_inprocess_dag(
    *,
    settings: PlatformSettings,
    run_id: str,
    trigger_reason: str,
    min_pr_auc: float,
    regression_tolerance: float,
) -> None:
    """Execute the 4 KFP v2 component stages directly in-process (Windows safe)."""
    run_root = Path("local_outputs/kfp") / run_id
    snap = extract_and_version_snapshot(
        settings=settings,
        output_dir=run_root / "snapshot",
        upload_to_s3=True,
    )
    split = validate_and_chronological_split(
        snapshot_path=snap.snapshot_path,
        output_dir=run_root / "splits",
    )
    train_res = train_and_log_model(
        settings=settings,
        train_path=split.train_path,
        val_path=split.val_path,
        test_path=split.test_path,
        reference_path=split.reference_path,
        artifact_dir=run_root / "artifacts",
        dvc_data_hash=snap.dvc_data_hash,
        dvc_uri=snap.dvc_uri,
        window_start=snap.window_start,
        window_end=snap.window_end,
        null_rates=split.null_rates,
        kfp_run_id=run_id,
        trigger_reason=trigger_reason,
    )
    decision = evaluate_and_promote_champion(
        settings=settings,
        test_path=split.test_path,
        reference_path=split.reference_path,
        challenger_version=train_res.model_version,
        min_pr_auc=min_pr_auc,
        regression_tolerance=regression_tolerance,
        sync_baseline_to_s3=True,
    )
    logger.info(
        "In-process KFP DAG run %s completed: promoted=%s reason=%s version=%s",
        run_id,
        decision.promoted,
        decision.reason,
        decision.challenger_version,
    )


def run_retraining_pipeline(
    *,
    settings: PlatformSettings,
    trigger_reason: str = "manual",
    min_pr_auc: float = 0.50,
    regression_tolerance: float = 0.0,
    use_docker_runner: bool = False,
) -> PipelineExecutionResult:
    """Compile and execute the KFP v2 retraining workflow in the active profile."""
    package_path = compile_retraining_pipeline(Path(settings.kfp_pipeline_package))
    run_id = f"kfp-{uuid4().hex[:12]}"

    if settings.execution_profile == "kfp_cluster":
        client = Client(host=settings.kfp_api_host)
        kfp_run = client.create_run_from_pipeline_package(
            pipeline_file=str(package_path),
            arguments={
                "trigger_reason": trigger_reason,
                "kfp_run_id": run_id,
                "min_pr_auc": min_pr_auc,
                "regression_tolerance": regression_tolerance,
            },
            experiment_name=settings.mlflow_experiment_name,
            run_name=f"retrain-{trigger_reason}-{run_id}",
        )
        logger.info("Submitted KFP cluster run %s", kfp_run.run_id)
        return PipelineExecutionResult(
            run_id=str(kfp_run.run_id),
            mode="kfp_cluster",
            status="SUBMITTED",
            pipeline_package=str(package_path),
        )

    # KFP's SubprocessRunner invokes POSIX `sh -c`, so Windows native uses the typed in-process DAG
    if not use_docker_runner and os.name == "nt":
        _run_inprocess_dag(
            settings=settings,
            run_id=run_id,
            trigger_reason=trigger_reason,
            min_pr_auc=min_pr_auc,
            regression_tolerance=regression_tolerance,
        )
        return PipelineExecutionResult(
            run_id=run_id,
            mode="local_inprocess",
            status="SUCCEEDED",
            pipeline_package=str(package_path),
        )

    runner = local.DockerRunner() if use_docker_runner else local.SubprocessRunner(use_venv=False)
    local.init(
        runner=runner,
        pipeline_root="./local_outputs/kfp",
        raise_on_error=True,
    )
    retraining_pipeline(
        trigger_reason=trigger_reason,
        kfp_run_id=run_id,
        min_pr_auc=min_pr_auc,
        regression_tolerance=regression_tolerance,
    )
    logger.info("Completed local KFP v2 run %s", run_id)
    return PipelineExecutionResult(
        run_id=run_id,
        mode="local_docker" if use_docker_runner else "local_subprocess",
        status="SUCCEEDED",
        pipeline_package=str(package_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile or execute the KFP v2 training pipeline.")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--reason", default="manual")
    parser.add_argument("--docker-runner", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    if args.compile_only:
        path = compile_retraining_pipeline(Path(settings.kfp_pipeline_package))
        print(f"Compiled KFP v2 IR YAML: {path}")
        return

    res = run_retraining_pipeline(
        settings=settings,
        trigger_reason=args.reason,
        use_docker_runner=args.docker_runner,
    )
    print(res)


if __name__ == "__main__":
    main()
