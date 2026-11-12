"""KFP v2 pipeline dispatcher and inference service hot-reload notifier."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pandas as pd

from mlops_common.config import PlatformSettings
from mlops_common.logging import get_logger
from mlops_common.resilience import retry_with_backoff
from mlops_common.schemas import EVENT_TIMESTAMP_COL, TARGET_COLUMN
from mlops_common.storage import S3StorageClient
from pipelines.runner import PipelineExecutionResult, run_retraining_pipeline

logger = get_logger(__name__)


def count_new_labeled_rows(
    settings: PlatformSettings,
    since_cutoff: datetime | None,
) -> tuple[int, datetime | None]:
    """Check MinIO Feast offline Parquet for fresh labeled records since last training cutoff."""
    try:
        s3 = S3StorageClient(settings)
        df = s3.read_parquet(settings.s3_bucket_feast, "features/customer_risk_features.parquet")
    except Exception as exc:
        logger.warning("Failed reading offline store for label-freshness check: %s", exc)
        return 0, None

    if df.empty or TARGET_COLUMN not in df.columns:
        return 0, None

    labeled = df.dropna(subset=[TARGET_COLUMN]).copy()
    labeled[EVENT_TIMESTAMP_COL] = pd.to_datetime(labeled[EVENT_TIMESTAMP_COL], utc=True)
    max_ts = labeled[EVENT_TIMESTAMP_COL].max().to_pydatetime().astimezone(UTC)

    if since_cutoff is None:
        return len(labeled), max_ts

    fresh = labeled[labeled[EVENT_TIMESTAMP_COL] > pd.Timestamp(since_cutoff)]
    return len(fresh), max_ts


def notify_inference_reload(
    *,
    settings: PlatformSettings,
    inference_reload_url: str,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Response:
    """Notify inference API /admin/reload with Bearer auth and bounded backoff retries."""
    headers: dict[str, str] = {}
    if settings.api_admin_token:
        headers["Authorization"] = f"Bearer {settings.api_admin_token}"

    def _send_reload() -> httpx.Response:
        with httpx.Client(timeout=5.0, transport=transport) as client:
            resp = client.post(inference_reload_url, headers=headers)
            if resp.status_code >= 500:
                resp.raise_for_status()
            return resp

    return retry_with_backoff(
        _send_reload,
        max_attempts=settings.http_retry_max_attempts,
        retry_on=(httpx.HTTPError,),
        operation_name=f"POST {inference_reload_url}",
    )


def dispatch_retraining_and_notify(
    *,
    settings: PlatformSettings,
    trigger_reason: str,
    inference_reload_url: str | None = None,
) -> PipelineExecutionResult:
    """Execute the KFP v2 retraining pipeline and notify inference server to hot-reload."""
    result = run_retraining_pipeline(
        settings=settings,
        trigger_reason=trigger_reason,
        regression_tolerance=0.02,
    )

    if inference_reload_url:
        try:
            resp = notify_inference_reload(
                settings=settings,
                inference_reload_url=inference_reload_url,
            )
            logger.info("Inference reload response (%s): %s", resp.status_code, resp.text)
        except Exception as exc:
            logger.warning("Failed notifying inference reload endpoint after retries: %s", exc)

    return result

