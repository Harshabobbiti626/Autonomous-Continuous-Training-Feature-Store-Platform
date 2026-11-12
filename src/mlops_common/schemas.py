"""Canonical domain feature definitions and Pydantic v2 Kafka/API contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

ENTITY_KEY = "customer_id"
EVENT_TIMESTAMP_COL = "event_timestamp"
TARGET_COLUMN = "is_default"

# Numerical features materialized in Feast and monitored via KS tests in Evidently
NUMERICAL_FEATURES: tuple[str, ...] = (
    "tx_count_7d",
    "tx_amount_sum_30d",
    "avg_tx_amount_30d",
    "credit_utilization_ratio",
    "days_since_last_delinquency",
    "debt_to_income_ratio",
)

# Categorical features monitored via PSI / Chi-Square in Evidently
CATEGORICAL_FEATURES: tuple[str, ...] = ("account_tier",)

# Request-time context features computed/passed alongside Feast online features
REQUEST_FEATURES: tuple[str, ...] = ("requested_loan_amount",)

# On-demand features computed identically by Feast during training and online serving
DERIVED_FEATURES: tuple[str, ...] = ("loan_to_avg_tx_ratio",)

FEATURE_COLUMNS: tuple[str, ...] = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES + REQUEST_FEATURES + DERIVED_FEATURES
)

DEFAULT_FEATURE_FALLBACKS: dict[str, float | int | str] = {
    "tx_count_7d": 5,
    "tx_amount_sum_30d": 1200.0,
    "avg_tx_amount_30d": 240.0,
    "credit_utilization_ratio": 0.35,
    "days_since_last_delinquency": 365,
    "debt_to_income_ratio": 0.30,
    "account_tier": "standard",
}


class PredictionRequest(BaseModel):
    """Online credit-risk scoring request payload."""

    customer_id: str = Field(min_length=1, max_length=64)
    requested_loan_amount: float = Field(gt=0.0, le=1_000_000.0)
    request_id: str = Field(default_factory=lambda: str(uuid4()))


class PredictionResponse(BaseModel):
    """Online credit-risk scoring response payload."""

    request_id: str
    customer_id: str
    prediction: int = Field(ge=0, le=1)
    risk_probability: float = Field(ge=0.0, le=1.0)
    model_name: str
    model_version: str
    model_alias: str
    used_fallback_features: bool = False
    latency_ms: float = Field(ge=0.0)


class InferenceEvent(BaseModel):
    """Event emitted asynchronously to Kafka topic ml.inference.events."""

    schema_version: str = "1.0.0"
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    request_id: str
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    model_name: str
    model_version: str
    model_alias: str
    customer_id: str
    features: dict[str, Any]
    prediction: int = Field(ge=0, le=1)
    risk_probability: float = Field(ge=0.0, le=1.0)
    used_fallback_features: bool = False
    latency_ms: float = Field(ge=0.0)


class DriftAlertEvent(BaseModel):
    """Event emitted to ml.drift.alerts when KS + effect-size thresholds breach."""

    schema_version: str = "1.0.0"
    alert_id: str = Field(default_factory=lambda: str(uuid4()))
    detected_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    model_name: str
    champion_version: str
    window_size: int = Field(ge=1)
    drifted_features_count: int = Field(ge=0)
    total_features_count: int = Field(ge=1)
    drift_share: float = Field(ge=0.0, le=1.0)
    drifted_columns: list[str]
    ks_pvalues: dict[str, float]
    effect_sizes: dict[str, float]
    report_uri: str | None = None


class RetrainingAuditEvent(BaseModel):
    """Audit event published to ml.retraining.events by the controller."""

    schema_version: str = "1.0.0"
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    model_name: str
    alert_id: str
    decision: Literal[
        "TRIGGERED",
        "SUPPRESSED_COOLDOWN",
        "SUPPRESSED_IN_FLIGHT",
        "SUPPRESSED_PERSISTENCE",
        "ABORTED_LABEL_STARVATION",
        "COMPLETED_PROMOTED",
        "COMPLETED_REJECTED",
        "FAILED",
    ]
    run_id: str | None = None
    reason: str
