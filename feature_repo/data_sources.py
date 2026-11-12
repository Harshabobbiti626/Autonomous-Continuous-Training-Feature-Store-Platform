"""Feast offline & request data sources supporting MinIO Parquet and local paths."""

from __future__ import annotations

import os

from feast import Field, FileSource, RequestSource
from feast.types import Float64


def resolve_offline_parquet_path() -> str:
    """Resolve Parquet source path from env (local path for unit tests or MinIO s3:// URI)."""
    local_override = os.getenv("FEAST_LOCAL_PARQUET_PATH")
    if local_override:
        return local_override
    return os.getenv(
        "FEAST_OFFLINE_PARQUET_URI",
        "s3://feast-offline/features/customer_risk_features.parquet",
    )


def resolve_s3_endpoint() -> str | None:
    """Return custom S3 endpoint override when reading from s3:// MinIO storage."""
    if os.getenv("FEAST_LOCAL_PARQUET_PATH"):
        return None
    return os.getenv("FEAST_S3_ENDPOINT_URL", "http://localhost:9000")


customer_risk_source = FileSource(
    name="customer_risk_parquet_source",
    path=resolve_offline_parquet_path(),
    s3_endpoint_override=resolve_s3_endpoint(),
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    description="Partitioned historical customer credit & transaction features.",
)

loan_request_source = RequestSource(
    name="loan_request_source",
    schema=[
        Field(name="requested_loan_amount", dtype=Float64),
    ],
)
