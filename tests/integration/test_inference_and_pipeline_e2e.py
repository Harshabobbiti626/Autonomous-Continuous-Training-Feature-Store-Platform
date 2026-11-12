"""Integration tests for FastAPI inference service, cold-start fallback, and KFP v2 YAML."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from feature_repo.feature_views import build_feature_definitions
from mlops_common.config import PlatformSettings
from mlops_common.feast_factory import get_feature_store
from mlops_common.schemas import InferenceEvent
from pipelines.retraining_pipeline import compile_retraining_pipeline
from services.inference.app.feast_client import OnlineFeatureClient
from services.inference.app.main import create_app


class _StubTelemetryProducer:
    def __init__(self) -> None:
        self.events: list[InferenceEvent] = []

    def enqueue(self, event: InferenceEvent) -> bool:
        self.events.append(event)
        return True


def test_kfp_v2_pipeline_compiles_valid_ir_yaml(tmp_path: Path) -> None:
    out_yaml = compile_retraining_pipeline(tmp_path / "retraining_pipeline.yaml")
    assert out_yaml.exists()
    parsed = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert "pipelineInfo" in parsed
    assert parsed["pipelineInfo"]["name"] == "credit-risk-continuous-retraining"
    assert "deploymentSpec" in parsed


def test_fastapi_inference_with_feast_and_cold_start_fallback(tmp_path: Path) -> None:
    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    parquet_path = tmp_path / "features.parquet"
    pd.DataFrame(
        [
            {
                "customer_id": "cust_known",
                "event_timestamp": pd.Timestamp(t0),
                "created_timestamp": pd.Timestamp(t0),
                "tx_count_7d": 12,
                "tx_amount_sum_30d": 2400.0,
                "avg_tx_amount_30d": 200.0,
                "credit_utilization_ratio": 0.40,
                "days_since_last_delinquency": 180,
                "debt_to_income_ratio": 0.30,
                "account_tier": "gold",
            }
        ]
    ).to_parquet(parquet_path, index=False)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    settings = PlatformSettings(mlflow_tracking_uri=tracking_uri)
    feast_meta_dir = tmp_path / "feast_meta"
    store = get_feature_store(settings, local_test_dir=feast_meta_dir)
    feast_objects = build_feature_definitions(
        parquet_path=str(parquet_path),
        s3_endpoint_override=None,
    )
    store.apply(list(feast_objects))
    store.materialize(start_date=t0, end_date=datetime.now(UTC))
    feast_client = OnlineFeatureClient(settings, local_test_dir=feast_meta_dir)

    dummy_model = DummyClassifier(strategy="constant", constant=1)
    dummy_model.fit([[0.0], [1.0]], [0, 1])

    telemetry = _StubTelemetryProducer()
    app = create_app(
        settings=settings,
        enable_background_tasks=False,
        feature_client=feast_client,
        telemetry_producer=telemetry,
    )
    with TestClient(app) as client:
        app.state.model_holder.set_model_for_test(dummy_model, version="1")

        resp_known = client.post(
            "/predict",
            json={"customer_id": "cust_known", "requested_loan_amount": 4000.0},
        )
        assert resp_known.status_code == 200
        body_known = resp_known.json()
        assert body_known["used_fallback_features"] is False
        assert body_known["model_version"] == "1"

        resp_unknown = client.post(
            "/predict",
            json={"customer_id": "cust_cold_start", "requested_loan_amount": 2000.0},
        )
        assert resp_unknown.status_code == 200
        body_unknown = resp_unknown.json()
        assert body_unknown["used_fallback_features"] is True
        assert len(telemetry.events) == 2

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "inference_requests_total" in metrics_resp.text

