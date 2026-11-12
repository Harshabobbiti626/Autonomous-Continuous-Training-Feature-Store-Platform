"""Unit tests proving Feast point-in-time join anti-leakage and online/offline parity."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from feature_repo.feature_views import build_feature_definitions
from mlops_common.config import PlatformSettings
from mlops_common.feast_factory import get_feature_store


def test_feast_point_in_time_no_leakage_and_online_parity(tmp_path: Path) -> None:
    t0 = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    t1 = t0 + timedelta(days=5)

    parquet_path = tmp_path / "features.parquet"
    df = pd.DataFrame(
        [
            {
                "customer_id": "cust_001",
                "event_timestamp": pd.Timestamp(t0),
                "created_timestamp": pd.Timestamp(t0 + timedelta(minutes=5)),
                "tx_count_7d": 4,
                "tx_amount_sum_30d": 400.0,
                "avg_tx_amount_30d": 100.0,
                "credit_utilization_ratio": 0.25,
                "days_since_last_delinquency": 300,
                "debt_to_income_ratio": 0.22,
                "account_tier": "gold",
            },
            {
                "customer_id": "cust_001",
                "event_timestamp": pd.Timestamp(t1),
                "created_timestamp": pd.Timestamp(t1 + timedelta(minutes=5)),
                "tx_count_7d": 18,
                "tx_amount_sum_30d": 3600.0,
                "avg_tx_amount_30d": 200.0,
                "credit_utilization_ratio": 0.85,
                "days_since_last_delinquency": 15,
                "debt_to_income_ratio": 0.55,
                "account_tier": "gold",
            },
        ]
    )
    df.to_parquet(parquet_path, index=False)

    settings = PlatformSettings()
    store = get_feature_store(settings, local_test_dir=tmp_path / "feast_meta")
    feast_objects = build_feature_definitions(
        parquet_path=str(parquet_path),
        s3_endpoint_override=None,
    )
    store.apply(list(feast_objects))

    # Query at t0 + 1 day: MUST receive t0 features (avg_tx=100), NOT t1 future leakage (avg_tx=200)
    entity_df = pd.DataFrame(
        [
            {
                "customer_id": "cust_001",
                "event_timestamp": pd.Timestamp(t0 + timedelta(days=1)),
                "requested_loan_amount": 1000.0,
            }
        ]
    )
    hist_df = store.get_historical_features(
        entity_df=entity_df,
        features=store.get_feature_service("credit_risk_v1"),
    ).to_df()

    assert len(hist_df) == 1
    assert float(hist_df.iloc[0]["avg_tx_amount_30d"]) == 100.0
    assert float(hist_df.iloc[0]["loan_to_avg_tx_ratio"]) == 10.0

    # Materialize up to t1 + 1h and assert online serving matches latest t1 offline values
    store.materialize(start_date=t0 - timedelta(hours=1), end_date=t1 + timedelta(hours=1))
    online = store.get_online_features(
        features=store.get_feature_service("credit_risk_v1"),
        entity_rows=[{"customer_id": "cust_001", "requested_loan_amount": 1000.0}],
    ).to_dict()

    assert online["avg_tx_amount_30d"][0] == 200.0
    assert online["credit_utilization_ratio"][0] == 0.85
    assert online["loan_to_avg_tx_ratio"][0] == 5.0

