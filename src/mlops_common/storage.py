"""MinIO / S3 storage client shared across data seeding, KFP components, and Evidently."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import boto3
import pandas as pd
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import ClientError

from mlops_common.config import PlatformSettings


class S3StorageClient:
    """Thin, safe wrapper around boto3 S3 for MinIO and AWS S3 compatibility."""

    def __init__(self, settings: PlatformSettings) -> None:
        self.settings = settings
        self.client: BaseClient = boto3.client(
            "s3",
            endpoint_url=settings.minio_endpoint_url,
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            region_name=settings.aws_default_region,
            config=Config(
                connect_timeout=3,
                read_timeout=15,
                retries={"mode": "standard", "max_attempts": 4},
            ),
        )

    def ensure_buckets(self, buckets: list[str]) -> None:
        """Create any missing buckets idempotently."""
        for bucket in buckets:
            try:
                self.client.head_bucket(Bucket=bucket)
            except ClientError:
                self.client.create_bucket(Bucket=bucket)

    def upload_file(self, local_path: str | Path, bucket: str, key: str) -> str:
        """Upload a local file to S3 and return its s3:// URI."""
        self.client.upload_file(str(local_path), bucket, key)
        return f"s3://{bucket}/{key}"

    def download_file(self, bucket: str, key: str, local_path: str | Path) -> Path:
        """Download an S3 object to a local file path."""
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(bucket, key, str(target))
        return target

    def put_parquet(self, df: pd.DataFrame, bucket: str, key: str) -> str:
        """Serialize a DataFrame to Parquet in memory and upload to S3."""
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False, engine="pyarrow")
        buffer.seek(0)
        self.client.put_object(Bucket=bucket, Key=key, Body=buffer.getvalue())
        return f"s3://{bucket}/{key}"

    def read_parquet(self, bucket: str, key: str) -> pd.DataFrame:
        """Download and deserialize a Parquet file from S3 into a DataFrame."""
        response = self.client.get_object(Bucket=bucket, Key=key)
        raw = response["Body"].read()
        return pd.read_parquet(io.BytesIO(raw), engine="pyarrow")

    def put_text(
        self, content: str, bucket: str, key: str, content_type: str = "text/html"
    ) -> str:
        """Upload UTF-8 text (e.g., Evidently HTML or JSON report) to S3."""
        self.client.put_object(
            Bucket=bucket,
            Key=key,
            Body=content.encode("utf-8"),
            ContentType=content_type,
        )
        return f"s3://{bucket}/{key}"

    def put_json(self, payload: dict[str, Any], bucket: str, key: str) -> str:
        """Upload JSON dictionary to S3."""
        return self.put_text(
            json.dumps(payload, indent=2, default=str),
            bucket=bucket,
            key=key,
            content_type="application/json",
        )
