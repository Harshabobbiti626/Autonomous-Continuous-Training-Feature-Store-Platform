"""Feast FeatureViews, OnDemandFeatureViews, and FeatureService definitions."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pandas as pd
from feast import FeatureService, FeatureView, Field, FileSource
from feast.on_demand_feature_view import on_demand_feature_view
from feast.types import Float64, Int64, String

from feature_repo.data_sources import (
    customer_risk_source,
    loan_request_source,
    resolve_offline_parquet_path,
    resolve_s3_endpoint,
)
from feature_repo.entities import customer


def build_feature_definitions(
    parquet_path: str | None = None,
    s3_endpoint_override: str | None = None,
) -> tuple[Any, ...]:
    """Construct Feast FeatureView, OnDemandFeatureView, and FeatureService for any path."""
    if parquet_path is None:
        source = customer_risk_source
    else:
        source = FileSource(
            name="customer_risk_parquet_source",
            path=parquet_path,
            s3_endpoint_override=s3_endpoint_override,
            timestamp_field="event_timestamp",
            created_timestamp_column="created_timestamp",
            description="Partitioned historical customer credit & transaction features.",
        )

    stats_fv = FeatureView(
        name="customer_risk_stats",
        entities=[customer],
        ttl=timedelta(days=30),
        schema=[
            Field(name="tx_count_7d", dtype=Int64),
            Field(name="tx_amount_sum_30d", dtype=Float64),
            Field(name="avg_tx_amount_30d", dtype=Float64),
            Field(name="credit_utilization_ratio", dtype=Float64),
            Field(name="days_since_last_delinquency", dtype=Int64),
            Field(name="debt_to_income_ratio", dtype=Float64),
            Field(name="account_tier", dtype=String),
        ],
        online=True,
        source=source,
        tags={"domain": "credit_risk", "owner": "mlops-platform"},
    )

    @on_demand_feature_view(
        sources=[stats_fv, loan_request_source],
        schema=[
            Field(name="loan_to_avg_tx_ratio", dtype=Float64),
        ],
    )
    def loan_ratio_odfv(inputs: pd.DataFrame) -> pd.DataFrame:
        """Compute request-time loan-to-average-transaction ratio identically offline & online."""
        avg_tx = (
            pd.to_numeric(inputs["avg_tx_amount_30d"], errors="coerce")
            .fillna(1.0)
            .clip(lower=1.0)
        )
        loan_amt = pd.to_numeric(inputs["requested_loan_amount"], errors="coerce").fillna(0.0)
        return pd.DataFrame({"loan_to_avg_tx_ratio": loan_amt / avg_tx})

    feature_service = FeatureService(
        name="credit_risk_v1",
        features=[
            stats_fv,
            loan_ratio_odfv,
        ],
        description=(
            "Canonical credit risk scoring feature contract shared by training and serving."
        ),
    )
    return (
        customer,
        source,
        loan_request_source,
        stats_fv,
        loan_ratio_odfv,
        feature_service,
    )


(
    _,
    _,
    _,
    customer_risk_stats_fv,
    customer_loan_ratio_odfv,
    credit_risk_v1,
) = build_feature_definitions(
    parquet_path=resolve_offline_parquet_path(),
    s3_endpoint_override=resolve_s3_endpoint(),
)
