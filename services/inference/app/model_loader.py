"""Thread-safe atomic MLflow @champion model loader and probability scorer."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from mlops_common.config import PlatformSettings
from mlops_common.logging import get_logger
from mlops_common.resilience import retry_with_backoff
from services.inference.app.metrics import ACTIVE_MODEL_VERSION

logger = get_logger(__name__)


@dataclass(frozen=True)
class LoadedChampion:
    """Immutable snapshot of the loaded champion model and metadata."""

    model: Any
    version: str
    alias: str


class AtomicModelHolder:
    """Manages hot-reloading of MLflow @champion without interrupting in-flight requests."""

    def __init__(self, settings: PlatformSettings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._current: LoadedChampion | None = None
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        self._client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    @property
    def current(self) -> LoadedChampion | None:
        with self._lock:
            return self._current

    def set_model_for_test(self, model: Any, version: str = "test-1") -> None:
        """Inject an in-memory model for isolated unit/API tests."""
        with self._lock:
            self._current = LoadedChampion(
                model=model,
                version=version,
                alias=self.settings.mlflow_champion_alias,
            )

    def refresh_if_needed(self, force: bool = False) -> bool:
        """Check MLflow @champion alias version and atomically swap if updated."""
        try:
            mv = self._client.get_model_version_by_alias(
                name=self.settings.mlflow_model_name,
                alias=self.settings.mlflow_champion_alias,
            )
        except MlflowException as exc:
            logger.warning("Champion alias lookup unavailable: %s", exc)
            return False

        target_version = str(mv.version)
        with self._lock:
            if not force and self._current is not None and self._current.version == target_version:
                return False

        try:
            loaded_model = retry_with_backoff(
                lambda: mlflow.sklearn.load_model(self.settings.champion_model_uri),
                max_attempts=self.settings.http_retry_max_attempts,
                retry_on=(MlflowException, OSError),
                operation_name=f"mlflow.load_model({self.settings.champion_model_uri})",
            )
        except (MlflowException, OSError) as exc:
            logger.error(
                "Failed loading champion model %s (keeping existing active version): %s",
                self.settings.champion_model_uri,
                exc,
            )
            return False

        with self._lock:
            previous_version = self._current.version if self._current else None
            if previous_version:
                ACTIVE_MODEL_VERSION.labels(
                    model_name=self.settings.mlflow_model_name,
                    alias=self.settings.mlflow_champion_alias,
                    version=previous_version,
                ).set(0)

            self._current = LoadedChampion(
                model=loaded_model,
                version=target_version,
                alias=self.settings.mlflow_champion_alias,
            )
            ACTIVE_MODEL_VERSION.labels(
                model_name=self.settings.mlflow_model_name,
                alias=self.settings.mlflow_champion_alias,
                version=target_version,
            ).set(1)

        logger.info(
            "Loaded champion model %s@%s (v%s -> v%s)",
            self.settings.mlflow_model_name,
            self.settings.mlflow_champion_alias,
            previous_version or "none",
            target_version,
        )
        return True

