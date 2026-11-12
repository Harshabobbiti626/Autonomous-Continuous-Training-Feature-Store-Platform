"""Centralized typed configuration loaded from environment variables and .env."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PlatformSettings(BaseSettings):
    """Unified settings shared across Feast, KFP, MLflow, Inference, Drift, and Retrain services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime
    app_env: Literal["local", "staging", "production"] = "local"
    log_level: str = "INFO"
    execution_profile: Literal["local_runner", "kfp_cluster"] = "local_runner"

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "mlops"
    postgres_password: str = "mlops_dev_password"
    postgres_feast_db: str = "feast_registry"
    postgres_mlflow_db: str = "mlflow"
    postgres_state_db: str = "mlops_state"
    postgres_warehouse_db: str = "offline_warehouse"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str = ""

    # MinIO / S3
    minio_endpoint_url: str = "http://localhost:9000"
    aws_access_key_id: str = "minioadmin"
    aws_secret_access_key: str = "minioadmin_dev"
    aws_default_region: str = "us-east-1"
    feast_s3_endpoint_url: str = "http://localhost:9000"

    # Buckets
    s3_bucket_feast: str = "feast-offline"
    s3_bucket_dvc: str = "dvc-storage"
    s3_bucket_mlflow: str = "mlflow-artifacts"
    s3_bucket_drift: str = "drift-reports"

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "credit-risk-continuous-training"
    mlflow_model_name: str = "credit_risk_scorer"
    mlflow_champion_alias: str = "champion"
    mlflow_challenger_alias: str = "challenger"

    # Kafka
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_inference: str = "ml.inference.events"
    kafka_topic_inference_dlq: str = "ml.inference.events.dlq"
    kafka_topic_drift_alerts: str = "ml.drift.alerts"
    kafka_topic_retrain_events: str = "ml.retraining.events"
    kafka_consumer_group_drift: str = "evidently-drift-worker"
    kafka_consumer_group_retrain: str = "retraining-controller"

    # Schema Registry (Event Contracts)
    schema_registry_url: str = "http://localhost:8081"
    schema_registry_enabled: bool = True
    schema_registry_strict: bool = True
    schema_registry_compatibility: Literal[
        "BACKWARD",
        "BACKWARD_TRANSITIVE",
        "FORWARD",
        "FORWARD_TRANSITIVE",
        "FULL",
        "FULL_TRANSITIVE",
        "NONE",
    ] = "BACKWARD"
    schema_registry_timeout_seconds: float = Field(default=5.0, gt=0.0)

    # Feast
    feast_repo_path: str = "feature_repo"
    feast_project: str = "credit_risk_platform"
    feast_feature_service: str = "credit_risk_v1"

    # Inference Service
    inference_host: str = "0.0.0.0"
    inference_port: int = 8000
    model_reload_interval_seconds: int = Field(default=30, ge=5)
    kafka_producer_queue_maxsize: int = Field(default=2000, ge=100)
    api_admin_token: str = ""
    api_inference_token: str = ""
    redis_circuit_breaker_threshold: int = Field(default=5, ge=1)
    redis_circuit_breaker_cooldown_seconds: float = Field(default=30.0, gt=0.0)
    http_retry_max_attempts: int = Field(default=3, ge=1)

    # Evidently Drift Worker
    drift_worker_metrics_port: int = 8001
    drift_window_size: int = Field(default=300, ge=50)
    drift_min_samples: int = Field(default=200, ge=30)
    drift_max_ks_samples: int = Field(default=1000, ge=100)
    drift_ks_pvalue_threshold: float = Field(default=0.05, gt=0.0, lt=1.0)
    drift_effect_size_threshold: float = Field(default=0.10, gt=0.0, lt=1.0)
    drift_feature_share_threshold: float = Field(default=0.30, gt=0.0, le=1.0)

    # Retraining Policy Guard
    retrain_controller_port: int = 8002
    retrain_consecutive_windows: int = Field(default=2, ge=1)
    retrain_cooldown_seconds: int = Field(default=300, ge=0)
    retrain_lock_ttl_seconds: int = Field(default=1800, ge=60)
    retrain_min_new_labeled_rows: int = Field(default=200, ge=1)
    kfp_api_host: str = "http://localhost:8080"
    kfp_pipeline_package: str = "pipelines/retraining_pipeline.yaml"

    def postgres_uri(self, database: str) -> str:
        """Build a psycopg3 SQLAlchemy connection URI for the requested database."""
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{database}"
        )

    @property
    def feast_registry_uri(self) -> str:
        """PostgreSQL URI for the Feast SQL feature registry."""
        return self.postgres_uri(self.postgres_feast_db)

    @property
    def state_db_uri(self) -> str:
        """PostgreSQL URI for the retraining policy guard state store."""
        return self.postgres_uri(self.postgres_state_db)

    @property
    def warehouse_db_uri(self) -> str:
        """PostgreSQL URI for the offline warehouse mirror."""
        return self.postgres_uri(self.postgres_warehouse_db)

    @property
    def redis_connection_string(self) -> str:
        """Feast-compatible Redis connection string."""
        base = f"{self.redis_host}:{self.redis_port}"
        if self.redis_password:
            return f"{base},password={self.redis_password}"
        return base

    @property
    def champion_model_uri(self) -> str:
        """MLflow alias URI for the active champion model."""
        return f"models:/{self.mlflow_model_name}@{self.mlflow_champion_alias}"

    @property
    def challenger_model_uri(self) -> str:
        """MLflow alias URI for the active challenger model."""
        return f"models:/{self.mlflow_model_name}@{self.mlflow_challenger_alias}"


@lru_cache(maxsize=1)
def get_settings() -> PlatformSettings:
    """Return a cached settings instance."""
    return PlatformSettings()

