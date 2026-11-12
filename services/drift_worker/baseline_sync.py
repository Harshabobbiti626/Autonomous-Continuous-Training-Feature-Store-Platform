"""Synchronizes the reference baseline Parquet linked to the active @champion model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mlops_common.config import PlatformSettings
from mlops_common.logging import get_logger
from mlops_common.storage import S3StorageClient

logger = get_logger(__name__)


@dataclass
class CachedBaseline:
    """In-memory reference dataset paired with its champion version."""

    champion_version: str
    reference_df: pd.DataFrame


class BaselineSyncer:
    """Loads and caches the @champion reference feature baseline from MinIO S3."""

    def __init__(self, settings: PlatformSettings, cache_dir: Path | None = None) -> None:
        self.settings = settings
        self.s3 = S3StorageClient(settings)
        self.cache_dir = cache_dir or Path("local_outputs/baseline_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cached: CachedBaseline | None = None

    def get_reference(self, expected_version: str | None = None) -> CachedBaseline | None:
        """Return cached reference DataFrame, refreshing from S3 if champion version changed."""
        if (
            self._cached is not None
            and expected_version is not None
            and self._cached.champion_version == expected_version
        ):
            return self._cached

        manifest_key = f"baselines/{self.settings.mlflow_model_name}/baseline_manifest.json"
        ref_key = f"baselines/{self.settings.mlflow_model_name}/champion_reference.parquet"
        try:
            manifest_path = self.s3.download_file(
                self.settings.s3_bucket_drift,
                manifest_key,
                self.cache_dir / "baseline_manifest.json",
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            remote_version = str(manifest.get("champion_version", "unknown"))

            if self._cached is not None and self._cached.champion_version == remote_version:
                return self._cached

            ref_df = self.s3.read_parquet(self.settings.s3_bucket_drift, ref_key)
            self._cached = CachedBaseline(
                champion_version=remote_version,
                reference_df=ref_df,
            )
            logger.info(
                "Synced reference baseline for %s champion v%s (%d rows)",
                self.settings.mlflow_model_name,
                remote_version,
                len(ref_df),
            )
            return self._cached
        except Exception as exc:
            logger.warning("Baseline manifest/parquet not yet available in S3: %s", exc)
            return self._cached

