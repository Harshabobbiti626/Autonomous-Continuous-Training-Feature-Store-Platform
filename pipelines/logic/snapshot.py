"""Feature snapshot extraction via Feast point-in-time joins and DVC versioning."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from mlops_common.config import PlatformSettings
from mlops_common.feast_factory import get_feature_store
from mlops_common.logging import get_logger
from mlops_common.schemas import ENTITY_KEY, EVENT_TIMESTAMP_COL, FEATURE_COLUMNS, TARGET_COLUMN
from mlops_common.storage import S3StorageClient

logger = get_logger(__name__)


@dataclass(frozen=True)
class SnapshotResult:
    """Output metadata from extracting and versioning a Feast training snapshot."""

    snapshot_path: Path
    dvc_data_hash: str
    dvc_uri: str
    row_count: int
    window_start: str
    window_end: str


def _compute_file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _try_dvc_version(snapshot_path: Path, repo_root: Path) -> str | None:
    """Attempt native DVC add + push if a DVC repo is configured; return MD5/hash if available."""
    if not (repo_root / ".dvc").exists():
        return None
    try:
        subprocess.run(
            ["dvc", "add", str(snapshot_path)],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["dvc", "push", f"{snapshot_path}.dvc"],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        dvc_file = Path(f"{snapshot_path}.dvc")
        return dvc_file.read_text(encoding="utf-8")
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.warning(
            "Native DVC push skipped, falling back to content-addressed S3 upload: %s",
            exc,
        )
        return None


def extract_and_version_snapshot(
    *,
    settings: PlatformSettings,
    output_dir: Path,
    source_parquet_path: Path | None = None,
    local_feast_dir: Path | None = None,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
    upload_to_s3: bool = True,
) -> SnapshotResult:
    """Query Feast offline store with point-in-time joins and version the snapshot via DVC/S3."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if source_parquet_path is not None and source_parquet_path.exists():
        os.environ["FEAST_LOCAL_PARQUET_PATH"] = str(source_parquet_path.resolve())
        entity_source_df = pd.read_parquet(source_parquet_path)
    else:
        s3 = S3StorageClient(settings)
        entity_source_df = s3.read_parquet(
            settings.s3_bucket_feast,
            "features/customer_risk_features.parquet",
        )

    entity_source_df[EVENT_TIMESTAMP_COL] = pd.to_datetime(
        entity_source_df[EVENT_TIMESTAMP_COL], utc=True
    )
    if window_start is not None:
        entity_source_df = entity_source_df[
            entity_source_df[EVENT_TIMESTAMP_COL] >= pd.Timestamp(window_start)
        ]
    if window_end is not None:
        entity_source_df = entity_source_df[
            entity_source_df[EVENT_TIMESTAMP_COL] <= pd.Timestamp(window_end)
        ]

    if entity_source_df.empty:
        raise ValueError("No records found in offline store for requested training window.")

    entity_df = entity_source_df[
        [ENTITY_KEY, EVENT_TIMESTAMP_COL, "requested_loan_amount", TARGET_COLUMN]
    ].copy()

    store = get_feature_store(settings=settings, local_test_dir=local_feast_dir)
    if local_feast_dir is not None:
        from feature_repo.feature_views import build_feature_definitions

        feast_objects = build_feature_definitions(
            parquet_path=str(source_parquet_path.resolve()) if source_parquet_path else None,
            s3_endpoint_override=None if source_parquet_path else settings.feast_s3_endpoint_url,
        )
        store.apply(list(feast_objects))

    feature_service = store.get_feature_service(settings.feast_feature_service)
    training_df = store.get_historical_features(
        entity_df=entity_df,
        features=feature_service,
    ).to_df()

    expected_cols = [ENTITY_KEY, EVENT_TIMESTAMP_COL, *FEATURE_COLUMNS, TARGET_COLUMN]
    training_df = training_df[expected_cols].sort_values(EVENT_TIMESTAMP_COL).reset_index(drop=True)

    snapshot_path = output_dir / "training_snapshot.parquet"
    training_df.to_parquet(snapshot_path, index=False, engine="pyarrow")

    sha256 = _compute_file_sha256(snapshot_path)
    dvc_pointer = _try_dvc_version(snapshot_path=snapshot_path, repo_root=Path.cwd())

    dvc_uri = f"local://{snapshot_path}"
    if upload_to_s3:
        s3_client = S3StorageClient(settings)
        dvc_uri = s3_client.upload_file(
            snapshot_path,
            settings.s3_bucket_dvc,
            f"snapshots/{sha256}/training_snapshot.parquet",
        )
        manifest = {
            "sha256": sha256,
            "row_count": len(training_df),
            "dvc_pointer": dvc_pointer,
            "window_start": str(training_df[EVENT_TIMESTAMP_COL].min()),
            "window_end": str(training_df[EVENT_TIMESTAMP_COL].max()),
        }
        s3_client.put_text(
            json.dumps(manifest, indent=2),
            settings.s3_bucket_dvc,
            f"snapshots/{sha256}/manifest.json",
            content_type="application/json",
        )

    return SnapshotResult(
        snapshot_path=snapshot_path,
        dvc_data_hash=sha256,
        dvc_uri=dvc_uri,
        row_count=len(training_df),
        window_start=training_df[EVENT_TIMESTAMP_COL].min().isoformat(),
        window_end=training_df[EVENT_TIMESTAMP_COL].max().isoformat(),
    )

